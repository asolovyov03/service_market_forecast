"""Оборот того же месяца прошлого года."""

import pandas as pd

CONFIG = {
    "name": "seasonal_naive",
    "version": "2.0",
    "features_version": "lag12-v1",
    "history_columns": ["total_rub"],
    "min_history_months": 12,
    "drivers": [],
    "params": {"season_months": 12},
}


class Model:
    def fit(self, history, params):
        self.season = history["total_rub"].tail(params["season_months"]).astype(float).tolist()
        return self

    def predict(self, scenario):
        size = len(self.season)
        values = [self.season[i % size] for i in range(len(scenario))]
        return pd.DataFrame({"month": scenario["month"], "forecast_rub": values})
