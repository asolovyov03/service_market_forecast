"""Локальные процессы подготовки прогноза и план-факта рынка услуг."""

import csv
import json
import os
import subprocess
from datetime import datetime, timezone
from io import StringIO
from pathlib import Path

from airflow.exceptions import AirflowSkipException
from airflow.providers.standard.operators.hitl import HITLOperator
from airflow.sdk import Param, dag, get_current_context, task

STOP = "Завершить без выпуска"
START = datetime(2024, 1, 1, tzinfo=timezone.utc)


def project_root():
    return Path(os.environ.get("SERVICES_FORECAST_ROOT", Path(__file__).resolve().parents[1])).resolve()


def command(module, *arguments):
    """Выполнить CLI в окружении проекта, передать ID запуска в MLflow."""
    root = project_root()
    env = dict(os.environ, PYTHONPATH=str(root / "src"), SERVICES_DAG_RUN=get_current_context()["run_id"])
    result = subprocess.run(
        [str(root / ".venv/bin/python"), "-m", f"services_forecast.{module}", *arguments],
        cwd=root,
        env=env,
        check=True,
        stdout=subprocess.PIPE,
        text=True,
    )
    return result.stdout.strip()


def driver_args(options, *, release=False):
    fields = ["history_drivers", "scenario"]
    if release:
        fields.append("published_drivers")
    args = []
    for key in fields:
        if options.get(key):
            args.extend([f"--{key.replace('_', '-')}", options[key]])
    return args


def complete_rows(path):
    with path.open(encoding="utf-8", newline="") as stream:
        rows = [row for row in csv.DictReader(stream) if row["complete"] == "True"]
    if not rows:
        raise ValueError(f"{path}: нет полных месяцев")
    return sorted(rows, key=lambda row: (row["month"], row["territory"]))


@dag(
    dag_id="services_forecast",
    schedule=None,
    start_date=START,
    catchup=False,
    params={
        "monthly": Param(None, type=["null", "string"], description="Готовый monthly.csv"),
        "snapshot": Param(None, type=["null", "string"], description="Каталог выгрузки ЕМИСС"),
        "previous_monthly": Param(None, type=["null", "string"], description="Предыдущий обработанный CSV"),
        "candidates": Param(
            [],
            type="array",
            description="Кандидаты без базовой модели. Пустой список запускает только подготовку данных.",
            items={
                "type": "object",
                "required": ["name"],
                "properties": {
                    "name": {"type": "string", "minLength": 1},
                    "history_drivers": {"type": "string"},
                    "scenario": {"type": "string"},
                    "release": {
                        "type": "object",
                        "properties": {
                            "history_drivers": {"type": "string"},
                            "scenario": {"type": "string"},
                            "published_drivers": {"type": "string"},
                        },
                        "additionalProperties": False,
                    },
                },
                "additionalProperties": False,
            },
        ),
        "release_date": Param(None, type=["null", "string"], format="date"),
    },
)
def forecast_workflow():
    @task
    def prepare():
        params = get_current_context()["params"]
        if params["monthly"] and params["snapshot"]:
            raise ValueError("Укажите один источник данных: monthly или snapshot")
        root = project_root()
        if params["monthly"]:
            path = root / params["monthly"]
        else:
            snapshot = params["snapshot"] or command("fedstat")
            path = root / command("target", snapshot).splitlines()[-1]
        rows = complete_rows(path)
        latest = rows[-1]["month"]
        print(f"Срез {path}, последний полный месяц {latest}")
        if params["previous_monthly"]:
            previous = complete_rows(root / params["previous_monthly"])
            if rows == previous:
                raise AirflowSkipException("Полные месяцы и суммы совпадают с предыдущей версией")
            if latest < previous[-1]["month"]:
                raise ValueError("Новый срез заканчивается раньше предыдущего")
            print("Новый полный месяц" if latest > previous[-1]["month"] else "Пересмотр истории")
        return str(path)

    @task
    def candidates():
        items = get_current_context()["params"]["candidates"]
        if not items:
            raise AirflowSkipException("Подготовка данных завершена, кандидаты не указаны")
        names = [item["name"] for item in items]
        if len(set(names)) != len(names):
            raise ValueError("Укажите каждый модуль модели один раз")
        return items

    @task
    def baseline(monthly):
        policy = json.loads((project_root() / "eval/policy.json").read_text())
        return command("forecast", "eval", policy["baseline"], monthly)

    @task
    def evaluate(monthly, baseline_id, candidate):
        return command(
            "forecast",
            "eval",
            candidate["name"],
            monthly,
            "--baseline-id",
            baseline_id,
            *driver_args(candidate),
        )

    @task
    def compare(baseline_id, evaluations):
        # Один запрос на выбор из всех оценок. У бенчмарка отдельная роль в проверке качества.
        ids = [evaluations[i] for i in range(len(evaluations))]
        table = command("forecast", "compare", baseline_id, *ids)
        print(table)
        rows = list(csv.DictReader(StringIO(table)))
        options = [STOP]
        for row in rows:
            if row["eval_id"] in ids:
                options.append(f"{row['candidate']} · {row['eval_id']}")
        body = [
            f"Окно {rows[0]['first_month']} — {rows[0]['last_month']}. MAE 12 в млрд ₽.",
            "",
        ]
        for row in rows:
            role = " (бенчмарк)" if row["eval_id"] == baseline_id else ""
            body.append(f"- {row['candidate']}{role} — {float(row['mae_12_billion_rub']):.4f}")
        return [{"options": options, "body": "\n".join(body)}]

    @task
    def validate(monthly, decisions, choices):
        (selected,) = decisions[0]["chosen_options"]
        if selected == STOP:
            raise AirflowSkipException("Аналитик завершил сравнение без выпуска")
        if selected not in choices[0]["options"]:
            raise ValueError("Выбор не относится к текущему сравнению")
        name, eval_id = selected.split(" · ")
        gate = json.loads(command("forecast", "validate", eval_id, monthly))
        if gate["status"] != "passed" or gate["eval_id"] != eval_id:
            raise ValueError("Оценка не прошла проверку качества")
        print(gate)
        return {"name": name, "eval_id": eval_id}

    @task
    def refit(monthly, selected):
        params = get_current_context()["params"]
        candidate = next(item for item in params["candidates"] if item["name"] == selected["name"])
        date_args = ["--date", params["release_date"]] if params["release_date"] else []
        return command(
            "forecast",
            "refit",
            selected["eval_id"],
            monthly,
            *date_args,
            *driver_args(candidate.get("release", {}), release=True),
        )

    @task
    def publish(monthly, refit_id):
        return command("forecast", "publish", refit_id, monthly)

    @task
    def verify(release_id):
        command("forecast", "verify", release_id)
        return release_id

    monthly = prepare()
    items = candidates()
    monthly >> items
    baseline_id = baseline(monthly)
    items >> baseline_id
    evaluations = evaluate.partial(monthly=monthly, baseline_id=baseline_id).expand(candidate=items)
    choices = compare(baseline_id, evaluations)
    decisions = HITLOperator.partial(
        task_id="manual_selection", subject="Выберите модель для выпуска прогноза рынка услуг"
    ).expand_kwargs(choices)
    selected = validate(monthly, decisions.output, choices)
    verify(publish(monthly, refit(monthly, selected)))


@dag(
    dag_id="services_plan_fact",
    schedule=None,
    start_date=START,
    catchup=False,
    params={
        "release_id": Param(type="string", pattern="^[a-f0-9]{32}$"),
        "month": Param(type="string", pattern="^[0-9]{4}-(0[1-9]|1[0-2])$"),
        "monthly": Param(type="string", minLength=1, description="CSV с фактом отчётного месяца"),
        "driver_actuals": Param(None, type=["null", "string"]),
    },
)
def plan_fact_workflow():
    @task
    def report():
        params = get_current_context()["params"]
        args = ["--driver-actuals", params["driver_actuals"]] if params["driver_actuals"] else []
        output = command(
            "forecast", "plan-fact", params["release_id"], params["month"], params["monthly"], *args
        )
        print(output)
        return json.loads(output)["report_id"]

    report()


forecast_workflow()
plan_fact_workflow()
