"""План-факт по сохранённому выпуску и траекториям внешних показателей."""

import math
import random
from functools import cache
from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory

import mlflow
import pandas as pd

from .candidate import check_numbers, month_period, predict, read_drivers
from .release import RELEASES, verify_bundle
from .report import write_report
from .target import FORM_ROWS
from .tracking import artifact, digest, lineage, log_context


def shapley(names, value):
    """Стоимость коалиции — прогноз при подстановке фактов по всей траектории факторов."""
    count = len(names)
    amounts = dict.fromkeys(names, 0.0)
    if count <= 6:
        for name in names:
            others = [other for other in names if other != name]
            for size in range(count):
                weight = 1 / (count * math.comb(count - 1, size))
                for group in combinations(others, size):
                    before = frozenset(group)
                    amounts[name] += weight * (value(before | {name}) - value(before))
        return amounts, {"method": "exact"}

    rng = random.Random(0)
    samples = 64
    for _ in range(samples):
        before = frozenset()
        for name in rng.sample(names, count):
            after = before | {name}
            amounts[name] += (value(after) - value(before)) / samples
            before = after
    return amounts, {"method": "permutations", "samples": samples, "seed": 0}


def decompose(model, scenario, actuals, drivers, plan_rub, actual_rub):
    """Меняем только значения от первого месяца выпуска до отчётного включительно."""
    position = len(actuals) - 1
    factors = []
    for driver in drivers:
        name = driver["name"]
        planned = float(scenario[name].iloc[position])
        observed = actuals[name].iloc[position]
        actual = None if pd.isna(observed) else float(observed)
        factors.append(
            {
                "name": name,
                "unit": driver["unit"],
                "plan": planned,
                "actual": actual,
                "difference": None if actual is None else actual - planned,
                "contribution_rub": None,
                "missing_months": actuals.loc[actuals[name].isna(), "month"].tolist(),
            }
        )

    report = {
        "month": scenario["month"].iloc[position],
        "plan_rub": plan_rub,
        "actual_rub": actual_rub,
        "difference_rub": actual_rub - plan_rub,
        "factors": factors,
        "actual_scenario_forecast_rub": None,
        "residual_rub": None,
    }
    if any(row["missing_months"] for row in factors):
        return dict(report, status="incomplete")

    @cache
    def value(changed):
        if not changed:
            return plan_rub
        mixed = scenario.copy()
        for name in changed:
            mixed[name] = mixed[name].astype(float)
            mixed.loc[actuals.index, name] = actuals[name]
        return float(predict(model, mixed)["forecast_rub"].iloc[position])

    names = [driver["name"] for driver in drivers]
    amounts, method = shapley(names, value)
    recalculated = value(frozenset(names))
    residual = actual_rub - recalculated
    for row in factors:
        row["contribution_rub"] = amounts[row["name"]]
    if not math.isclose(
        math.fsum(amounts.values()) + residual, report["difference_rub"], abs_tol=0.01, rel_tol=0
    ):
        raise ValueError("Сумма вкладов и остатка расходится с фактом минус план")
    return dict(
        report,
        status="complete",
        attribution=method,
        actual_scenario_forecast_rub=recalculated,
        residual_rub=residual,
    )


def actual_turnover(path, month, territory):
    frame = pd.read_csv(path, float_precision="round_trip")
    selected = frame.loc[(frame["month"] == month) & (frame["territory"] == territory)]
    if len(selected) != 1 or not selected["complete"].eq(True).all():
        raise ValueError(f"{month}: нужен один полный факт по территории выпуска {territory}")
    columns = [f"rub_{code}" for code in FORM_ROWS]
    check_numbers(selected, ["total_rub", *columns])
    total = float(selected["total_rub"].iloc[0])
    if not math.isclose(math.fsum(selected[columns].iloc[0]), total, rel_tol=0, abs_tol=0.01):
        raise ValueError(f"{month}: total_rub расходится с суммой категорий")
    return total


def plan_fact(release_id, month, monthly, driver_actuals=None):
    month_period(month)
    bundle = RELEASES / release_id
    meta, model, scenario = verify_bundle(bundle, release_id)
    months = scenario["month"].tolist()
    if month not in months:
        raise ValueError(f"{month}: вне горизонта выпуска {release_id}")
    months = months[: months.index(month) + 1]
    published = pd.read_csv(bundle / "forecast.csv", float_precision="round_trip")
    plan_rub = float(published["forecast_rub"].iloc[len(months) - 1])
    history_path = artifact(release_id, "monthly.csv")
    if digest(history_path) != meta["data_sha256"]:
        raise ValueError("Повреждён срез истории выпуска")
    history = pd.read_csv(history_path)
    cutoff = history.loc[(history["month"] == meta["cutoff"]) & history["complete"].eq(True)]
    territory = cutoff["territory"].item()
    drivers = meta["drivers"]
    names = [item["name"] for item in drivers]
    if list(scenario.columns) != ["month", *names]:
        raise ValueError("Столбцы сценария расходятся с драйверами выпуска")
    with TemporaryDirectory() as workspace:
        files = Path(workspace)
        snapshot = files / "monthly.csv"
        snapshot.write_bytes(monthly.read_bytes())
        actual_rub = actual_turnover(snapshot, month, territory)
        actuals = read_drivers(driver_actuals, months, names, partial=True)
        report = decompose(model, scenario, actuals, drivers, plan_rub, actual_rub)
        tags = {
            **lineage(),
            "stage": "plan_fact",
            "release_id": release_id,
            "month": month,
            "report_status": report["status"],
            "data_sha256": digest(snapshot),
        }
        with mlflow.start_run(run_name=f"plan-fact-{month}", tags=tags) as run:
            log_context()
            report.update(report_id=run.info.run_id, release_id=release_id, territory=territory)
            actuals.to_csv(files / "driver_actuals.csv", index=False)
            mlflow.log_artifacts(str(files))
            root = Path("outputs/plan_fact")
            root.mkdir(parents=True, exist_ok=True)
            with TemporaryDirectory(dir=root) as tmp:
                export = Path(tmp) / "report"
                write_report(report, export)
                mlflow.log_artifacts(str(export))
                export.rename(root / run.info.run_id)
            return report
