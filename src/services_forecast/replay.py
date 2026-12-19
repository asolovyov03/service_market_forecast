"""Воспроизведение зарегистрированных и исторических выпусков."""

import mlflow
import pandas as pd

from .candidate import check_numbers, predict
from .tracking import artifact


def annual_totals(full, forecast, year):
    actual = full.set_index("month")["total_rub"]
    projected = forecast.set_index("month")["forecast_rub"]
    months = pd.period_range(f"{year}-01", periods=24, freq="M").astype(str)
    combined = pd.concat([actual, projected]).reindex(months)
    if combined.isna().any():
        raise ValueError(f"Нет оборота для годового итога: {combined[combined.isna()].index[0]}")
    annual = combined.groupby(combined.index.str[:4]).sum().rename_axis("year").reset_index(name="total_rub")
    annual["growth_pct"] = (
        annual["total_rub"].pct_change().mul(100).replace([float("inf"), -float("inf")], float("nan"))
    )
    return annual


def load_verified_release(run_id):
    model = mlflow.pyfunc.load_model(str(artifact(run_id, "model")))
    scenario = pd.read_csv(artifact(run_id, "scenario.csv"), float_precision="round_trip")
    published = pd.read_csv(artifact(run_id, "forecast.csv"), float_precision="round_trip")
    forecast = predict(model, scenario)
    pd.testing.assert_frame_equal(forecast, published, check_dtype=False, check_exact=True)
    return model, scenario, forecast


def verify_replay(run_id, replacement=None):
    model, scenario, forecast = load_verified_release(run_id)
    if replacement is None:
        return forecast
    actual = pd.read_csv(replacement, float_precision="round_trip")
    if list(actual.columns) != list(scenario.columns) or actual.empty:
        raise ValueError(f"Для пересчёта нужны месяцы и столбцы {scenario.columns.tolist()}")
    expected = scenario["month"].iloc[: len(actual)].tolist()
    if actual["month"].tolist() != expected:
        raise ValueError(f"Траектория должна включать месяцы выпуска подряд: {expected}")
    check_numbers(actual, list(actual.columns[1:]))
    return predict(model, actual)
