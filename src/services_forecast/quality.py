"""Единый критерий допуска для CLI, Airflow и CI."""

import json
import math

import mlflow
import pandas as pd

from .candidate import candidate, check_length, check_numbers, complete_history
from .tracking import artifact, checked_csv, digest, finished_run, lineage, policy

METRIC = "mae_12_billion_rub"


def cases(full):
    frame = full.tail(12)[["month", "total_rub"]].copy()
    check_numbers(frame, ["total_rub"])
    frame.insert(0, "id", "market-" + frame.month)
    frame["category"] = "monthly"
    frame["cutoff"] = full.month.iloc[-13]
    frame["step"] = range(1, 13)
    return frame.reset_index(drop=True)


def compare_evaluations(eval_ids):
    if len(set(eval_ids)) < 2 or len(set(eval_ids)) != len(eval_ids):
        raise ValueError("Нужны минимум два различных ID оценки без повторов")
    rows = []
    reference = None
    for eval_id in eval_ids:
        run = finished_run(eval_id, "eval")
        params, tags = run.data.params, run.data.tags
        window = (
            tags["data_sha256"],
            params["cutoff"],
            params["first_month"],
            params["last_month"],
            tags.get("protocol"),
            tags.get("eval_sha256"),
            tags.get("policy_sha256"),
        )
        if reference is not None and window != reference:
            raise ValueError(f"{eval_id}: другой срез данных или окно оценки или протокол")
        reference = window
        rows.append(
            {
                "candidate": tags["candidate"],
                "version": tags["candidate_version"],
                "eval_id": eval_id,
                "cutoff": params["cutoff"],
                "first_month": params["first_month"],
                "last_month": params["last_month"],
                METRIC: run.data.metrics[METRIC],
            }
        )
    return pd.DataFrame(rows).sort_values(METRIC, kind="stable")


def passes_gate(score, baseline, improvement):
    return (
        math.isfinite(score)
        and math.isfinite(baseline)
        and 0 <= improvement <= 1
        and 0 <= score <= baseline * (1 - improvement)
    )


def verified_score(run_id, monthly, context):
    run = finished_run(run_id, "eval")
    tags = run.data.tags
    if tags["data_sha256"] != digest(monthly):
        raise ValueError("Срез данных изменился, повторите оценку")
    for key in ("protocol", "backend_sha256", "lock_sha256", "policy_sha256", "libraries", "python"):
        if tags.get(key) != context[key]:
            raise ValueError(f"Изменилось поле {key}, повторите оценку")
    _, card = candidate(tags["candidate"])
    if json.loads(artifact(run_id, "candidate/candidate.json").read_text()) != card:
        raise ValueError("Конфигурация изменилась")
    full = complete_history(monthly)
    check_length(full, card["min_history_months"] + 12)
    expected = cases(full)
    if tags["eval_sha256"] != digest(artifact(run_id, "cases.csv")):
        raise ValueError("Контрольная сумма eval не совпадает")
    checked_csv(run, "training")
    checked_csv(run, "scenario")
    result = pd.read_csv(checked_csv(run, "forecast"), float_precision="round_trip")
    check_numbers(result, ["forecast_rub", "total_rub"])
    params = run.data.params
    if (
        result.month.tolist() != expected.month.tolist()
        or result.total_rub.tolist() != expected.total_rub.tolist()
        or params["cutoff"] != expected.cutoff.iloc[0]
        or params["first_month"] != expected.month.iloc[0]
        or params["last_month"] != expected.month.iloc[-1]
    ):
        raise ValueError("Окно или факты eval не совпадают")
    score = (result.forecast_rub - result.total_rub).abs().mean() / 1e9
    if not math.isclose(score, run.data.metrics[METRIC], rel_tol=1e-12):
        raise ValueError("Метрика не воспроизводится")
    return float(score)


def validate(eval_id, monthly):
    context = lineage()
    report = {"eval_id": eval_id, "status": "blocked", "policy": policy()}
    with mlflow.start_run(run_name="quality-gate", tags={**context, "stage": "validate", "eval_id": eval_id}):
        try:
            selected = finished_run(eval_id, "eval")
            baseline_id = selected.data.tags.get("baseline_id")
            if not baseline_id:
                raise ValueError("Нужен кандидат с парным baseline")
            report["baseline_id"] = baseline_id
            if finished_run(baseline_id, "eval").data.tags["candidate"] != policy()["baseline"]:
                raise ValueError("Неверный baseline")
            compare_evaluations([eval_id, baseline_id])
            score = verified_score(eval_id, monthly, context)
            base = verified_score(baseline_id, monthly, context)
            improvement = policy()["min_improvement"]
            report.update(score=score, baseline=base, limit=base * (1 - improvement))
            mlflow.log_metrics({"candidate_mae": score, "baseline_mae": base, "max_mae": report["limit"]})
            if not passes_gate(score, base, improvement):
                raise ValueError(f"MAE 12 {score:.6g} выше порога {report['limit']:.6g}")
            report["status"] = "passed"
        except Exception as exc:
            report["reason"] = str(exc)
            raise
        finally:
            mlflow.log_dict(report, "gate.json")
            mlflow.set_tag("decision", report["status"])
    return report
