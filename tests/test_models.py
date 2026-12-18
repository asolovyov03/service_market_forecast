import unittest

import pandas as pd

from services_forecast.models import seasonal_drift, seasonal_naive


class TestSeasonalModels(unittest.TestCase):
    def setUp(self):
        self.history = pd.DataFrame(
            {
                "month": pd.period_range("2024-01", periods=15, freq="M").astype(str),
                "total_rub": [*range(100, 112), 106, 113, 120],
            }
        )
        self.scenario = pd.DataFrame(
            {
                "month": pd.period_range("2025-04", periods=15, freq="M").astype(str),
            }
        )

    def test_naive_repeats_last_season(self):
        model = seasonal_naive.Model().fit(self.history, seasonal_naive.CONFIG["params"])
        result = model.predict(self.scenario)
        self.assertEqual(result.columns.tolist(), ["month", "forecast_rub"])
        self.assertEqual(result.month.tolist(), self.scenario.month.tolist())
        self.assertEqual(result.forecast_rub.tolist(), [*range(103, 112), 106, 113, 120, 103, 104, 105])

    def test_drift_uses_mean_annual_change_and_own_forecast(self):
        model = seasonal_drift.Model().fit(self.history, seasonal_drift.CONFIG["params"])
        result = model.predict(self.scenario)
        # Годовые прибавки за январь–март равны 6, 12 и 18. Среднее равно 12.
        self.assertEqual(result.forecast_rub.iloc[0], 103 + 12)
        self.assertEqual(result.forecast_rub.iloc[12], 103 + 12 + 12)

    def test_shorter_forecast_matches_first_months_after_long_forecast(self):
        for module in (seasonal_naive, seasonal_drift):
            with self.subTest(model=module.CONFIG["name"]):
                model = module.Model().fit(self.history, module.CONFIG["params"])
                full = model.predict(self.scenario)
                short = model.predict(self.scenario.head(3))
                pd.testing.assert_frame_equal(short, full.head(3))
