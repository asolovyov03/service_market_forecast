"""Оценка конфигурации и сохранение результатов в MLflow."""

import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import mlflow

from .candidate import (
    candidate,
    check_length,
    check_numbers,
    complete_history,
    predict,
    read_drivers,
    train_model,
)
from .quality import METRIC, cases
from .tracking import digest, finished_run, lineage, log_context, policy


def calculate(
    name,
    monthly,
    *,
    history_drivers=None,
    scenario_csv=None,
    baseline_id=None,
):
    model_class, card = candidate(name)
    drivers = [item["name"] for item in card["drivers"]]
    stage = "eval"
    with TemporaryDirectory() as workspace:
        files = Path(workspace)
        snapshot = files / "monthly.csv"
        shutil.copyfile(monthly, snapshot)
        full = complete_history(snapshot)
        check_length(full, card["min_history_months"] + 12)
        history = full.iloc[:-12]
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
        if baseline_id:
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
            for key in ("training", "scenario"):
                mlflow.set_tag(key + "_sha256", digest(files / (key + ".csv")))
            if scenario_csv:
                shutil.copyfile(scenario_csv, files / "scenario_input.csv")
            model = train_model(model_class, training, card["params"], scenario, files / "model")
            result = predict(model, scenario)
            result = result.merge(
                full.tail(12)[["month", "total_rub"]], on="month", validate="one_to_one"
            )
            result["absolute_error_rub"] = (result["forecast_rub"] - result["total_rub"]).abs()
            mlflow.log_metric(METRIC, result["absolute_error_rub"].mean() / 1e9)
            result.to_csv(files / "forecast.csv", index=False)
            mlflow.log_artifacts(str(files))
            return run.info.run_id


def evaluate(name, monthly, *, baseline_id=None, **inputs):
    if name != policy()["baseline"] and not baseline_id:
        baseline_id = calculate(policy()["baseline"], monthly)
    return calculate(name, monthly, baseline_id=baseline_id, **inputs)
