"""Линейный тренд и сглаженная годовая сезонность для короткого месячного ряда."""

import pandas as pd
from prophet import Prophet
from prophet.serialize import model_from_json, model_to_json

CONFIG = {
    "name": "prophet_trend",
    "version": "1.0",
    "features_version": "monthly-fourier-v1",
    "history_columns": ["total_rub"],
    "min_history_months": 18,
    "drivers": [],
    "params": {"yearly_order": 2, "seasonality_prior_scale": 0.05, "seed": 42},
}


class Model:
    def _inputs(self, frame):
        data = frame[self.drivers].copy()
        data["ds"] = pd.to_datetime(frame["month"], format="%Y-%m")
        return data

    def fit(self, history, params):
        self.drivers = params.get("regressors", [])
        model = Prophet(
            n_changepoints=0,
            yearly_seasonality=params["yearly_order"],
            seasonality_prior_scale=params["seasonality_prior_scale"],
            weekly_seasonality=False,
            daily_seasonality=False,
            uncertainty_samples=0,
        )
        for driver in self.drivers:
            model.add_regressor(driver, standardize=True, prior_scale=params["regressor_prior_scale"])
        model.fit(self._inputs(history).assign(y=history["total_rub"]), seed=params["seed"])
        # В PyFunc переносим параметры Prophet без нативного объекта Stan.
        self.state = model_to_json(model)
        return self

    def predict(self, scenario):
        result = model_from_json(self.state).predict(self._inputs(scenario))
        return pd.DataFrame({"month": scenario["month"], "forecast_rub": result["yhat"].to_numpy()})
