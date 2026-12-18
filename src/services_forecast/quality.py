"""Сравнение оценок на одном окне."""


import pandas as pd

from .candidate import check_numbers
from .tracking import finished_run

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
