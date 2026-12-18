"""Повторяем последний сезон с поправкой на среднее годовое изменение оборота."""

import pandas as pd

CONFIG = {
    "name": "seasonal_drift",
    "version": "2.0",
    "features_version": "lag12-annual-difference-v1",
    "history_columns": ["total_rub"],
    "min_history_months": 13,
    "drivers": [],
    "params": {"season_months": 12},
}


class Model:
    def fit(self, history, params):
        size = params["season_months"]
        totals = history["total_rub"]
        self.season = totals.tail(size).tolist()
        self.drift = float(totals.diff(size).mean())
        return self

    def predict(self, scenario):
        size = len(self.season)
        values = []
        for i in range(len(scenario)):
            base_value = self.season[i % size]
            years_ahead = 1 + i // size
            values.append(base_value + years_ahead * self.drift)
        return pd.DataFrame({"month": scenario["month"], "forecast_rub": values})
