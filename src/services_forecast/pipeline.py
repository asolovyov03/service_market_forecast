"""Общая подготовка данных, оценка и переобучение выбранной конфигурации."""

import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import mlflow
import pandas as pd

from .candidate import (
    candidate,
    check_length,
    check_numbers,
    complete_history,
    month_period,
    predict,
    read_drivers,
    train_model,
)
from .quality import METRIC, cases, validate, verified_score
from .replay import annual_totals, verify_replay
from .tracking import digest, finished_run, lineage, log_context, policy


def release_months(cutoff, release_date):
    if month_period(cutoff) > pd.Period(release_date, freq="M"):
        raise ValueError(f"Факт {cutoff} позже даты выпуска {release_date}")
    return (
        pd.period_range(month_period(cutoff) + 1, f"{release_date.year + 1}-12", freq="M")
        .astype(str)
        .tolist()
    )


def published_values(months, drivers, published, release_date):
    if published is not None and not drivers:
        raise ValueError("У модели нет драйверов для подстановки факта")
    facts = read_drivers(published, months, drivers, partial=True)
    future = facts["month"] > release_date.strftime("%Y-%m")
    if facts.loc[future, drivers].notna().any().any():
        raise ValueError("Фактические значения драйверов относятся к месяцу после даты выпуска")
    return facts


def assumption_inputs(name, monthly, release_date, history_drivers, published_drivers):
    """Зафиксировать значения для формы и последующего переобучения одним срезом."""
    _, card = candidate(name)
    drivers = [item["name"] for item in card["drivers"]]
    inputs = {"drivers": card["drivers"], "date": release_date.isoformat()}
    if drivers:
        history = complete_history(monthly)
        months = release_months(history.month.iloc[-1], release_date)
        training = read_drivers(history_drivers, history.month.tolist(), drivers)
        facts = published_values(months, drivers, published_drivers, release_date)
        inputs["history"] = training.to_dict("records")
        inputs["published"] = facts.astype(object).where(facts.notna(), None).to_dict("records")
    return inputs


def release_scenario(months, drivers, assumptions, published, release_date):
    """Свести месячные предпосылки и уже доступные на дату выпуска факты."""
    if published is None:
        return read_drivers(assumptions, months, drivers)
    plan = read_drivers(assumptions, months, drivers, partial=True)
    facts = published_values(months, drivers, published, release_date)
    plan[drivers] = facts[drivers].fillna(plan[drivers])
    check_numbers(plan, drivers)
    return plan


def calculate(
    name,
    monthly,
    *,
    history_drivers=None,
    scenario_csv=None,
    published_drivers=None,
    release_date=None,
    eval_id=None,
    baseline_id=None,
):
    model_class, card = candidate(name)
    drivers = [item["name"] for item in card["drivers"]]
    stage = "refit" if eval_id else "eval"
    with TemporaryDirectory() as workspace:
        files = Path(workspace)
        snapshot = files / "monthly.csv"
        shutil.copyfile(monthly, snapshot)
        full = complete_history(snapshot)
        check_length(full, card["min_history_months"] + 12)
        history = full if eval_id else full.iloc[:-12]
        cutoff = history["month"].iloc[-1]
        context = lineage()
        tags = {
            **context,
            "stage": stage,
            "candidate": name,
            "candidate_version": card["version"],
            "features_version": card["features_version"],
            "dataset": monthly.parent.name,
            "data_sha256": digest(snapshot),
        }
        if eval_id:
            gate = validate(eval_id, snapshot)
            if finished_run(eval_id, "eval").data.tags["candidate"] != name:
                raise ValueError("Выбран другой кандидат")
            months = release_months(cutoff, release_date)
            tags.update(
                eval_id=eval_id,
                release_date=release_date.isoformat(),
                baseline_id=gate["baseline_id"],
                eval_sha256=finished_run(eval_id, "eval").data.tags["eval_sha256"],
            )
        else:
            if baseline_id:
                verified_score(baseline_id, snapshot, context)
                if finished_run(baseline_id, "eval").data.tags["candidate"] != policy()["baseline"]:
                    raise ValueError("Укажите ID сезонного baseline")
                tags["baseline_id"] = baseline_id
            months = full["month"].tail(12).tolist()
            cases(full).to_csv(files / "cases.csv", index=False)
            tags["eval_sha256"] = digest(files / "cases.csv")
        training = history[["month", *card["history_columns"]]].copy()
        check_numbers(training, card["history_columns"])
        training = training.merge(
            read_drivers(history_drivers, training.month.tolist(), drivers), on="month", validate="one_to_one"
        )
        if scenario_csv:
            shutil.copyfile(scenario_csv, files / "scenario_input.csv")
            scenario_csv = files / "scenario_input.csv"
        if eval_id:
            if published_drivers:
                shutil.copyfile(published_drivers, files / "published_drivers.csv")
                published_drivers = files / "published_drivers.csv"
            scenario = release_scenario(months, drivers, scenario_csv, published_drivers, release_date)
        else:
            scenario = read_drivers(scenario_csv, months, drivers)
        with mlflow.start_run(run_name=f"{stage}-{name}-{cutoff}", tags=tags) as run:
            log_context()
            mlflow.log_params(
                {
                    "cutoff": cutoff,
                    "first_month": months[0],
                    "last_month": months[-1],
                    "drivers": json.dumps(drivers),
                    "model_params": json.dumps(card["params"], sort_keys=True),
                }
            )
            mlflow.log_dict(card, "candidate/candidate.json")
            training.to_csv(files / "training.csv", index=False)
            scenario.to_csv(files / "scenario.csv", index=False)
            model = train_model(model_class, training, card["params"], scenario, files / "model")
            result = predict(model, scenario)
            if eval_id:
                annual_totals(full, result, release_date.year).to_csv(files / "annual.csv", index=False)
                mlflow.log_dict(gate, "gate.json")
            else:
                result = result.merge(
                    full.tail(12)[["month", "total_rub"]], on="month", validate="one_to_one"
                )
                result["absolute_error_rub"] = (result["forecast_rub"] - result["total_rub"]).abs()
                mlflow.log_metric(METRIC, result["absolute_error_rub"].mean() / 1e9)
            result.to_csv(files / "forecast.csv", index=False)
            for key in ("training", "scenario", "forecast", "annual"):
                path = files / f"{key}.csv"
                if path.exists():
                    mlflow.set_tag(f"{key}_sha256", digest(path))
            mlflow.log_artifacts(str(files))
            if eval_id:
                verify_replay(run.info.run_id)
            return run.info.run_id


def evaluate(name, monthly, *, baseline_id=None, **inputs):
    if name != policy()["baseline"] and not baseline_id:
        baseline_id = calculate(policy()["baseline"], monthly)
    return calculate(name, monthly, baseline_id=baseline_id, **inputs)


def refit(eval_id, monthly, release_date, **inputs):
    name = finished_run(eval_id, "eval").data.tags["candidate"]
    return calculate(name, monthly, eval_id=eval_id, release_date=release_date, **inputs)
