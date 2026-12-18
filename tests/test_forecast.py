import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock

import pandas as pd

from services_forecast.candidate import complete_history, predict
from services_forecast.forecast import evaluate
from services_forecast.quality import cases


class TestCandidateContract(unittest.TestCase):
    def test_history_starts_after_last_gap_or_territory_change(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "monthly.csv"
            path.write_text(
                "month,territory,complete,total_rub\n"
                "2024-07,B,False,\n2024-06,B,True,6\n2024-05,B,True,5\n"
                "2024-03,B,True,3\n2024-02,A,True,2\n2024-01,A,True,1\n"
            )
            self.assertEqual(complete_history(path)["month"].tolist(), ["2024-05", "2024-06"])
            frame = pd.read_csv(path)
            frame.loc[frame["month"] == "2024-06", "territory"] = "C"
            frame.to_csv(path, index=False)
            self.assertEqual(complete_history(path)["month"].tolist(), ["2024-06"])

    def test_invalid_trajectory_cannot_be_scored(self):
        months = ["2025-01", "2025-02"]
        scenario = pd.DataFrame({"month": months})
        for returned in [months[:1], months[::-1], [months[0]] * 2, [*months, "2025-03"]]:
            model = Mock()
            model.predict.return_value = pd.DataFrame({"month": returned, "forecast_rub": 1})
            with self.subTest(returned=returned), self.assertRaisesRegex(ValueError, "Месяцы"):
                predict(model, scenario)
        for value in [float("inf"), float("nan")]:
            model.predict.return_value = scenario.assign(forecast_rub=value)
            with self.assertRaisesRegex(ValueError, "2025-01.*forecast_rub"):
                predict(model, scenario)


class TestEvaluation(unittest.TestCase):
    def test_mae_on_fixed_window(self):
        for name, expected in [("seasonal_naive", 30.110708633), ("seasonal_drift", 4.548442544)]:
            with self.subTest(model=name):
                result = evaluate(name, Path("eval/monthly.csv"))
                self.assertEqual(result.month.tolist(), pd.read_csv("eval/cases.csv").month.tolist())
                self.assertAlmostEqual(result.absolute_error_rub.mean() / 1e9, expected)

    def test_holdout_changes_errors_but_not_predictions(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "monthly.csv"
            frame = pd.read_csv("eval/monthly.csv").tail(25).reset_index(drop=True)
            frame.to_csv(path, index=False)
            original = evaluate("seasonal_drift", path)
            frame.loc[13:, "total_rub"] *= 2
            frame.to_csv(path, index=False)
            changed = evaluate("seasonal_drift", path)
            pd.testing.assert_series_equal(original.forecast_rub, changed.forecast_rub)
            self.assertTrue((original.absolute_error_rub != changed.absolute_error_rub).all())

    def test_drift_requires_thirteen_months_before_holdout(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "monthly.csv"
            pd.read_csv("eval/monthly.csv").tail(24).to_csv(path, index=False)
            with self.assertRaisesRegex(ValueError, "Нужны 25"):
                evaluate("seasonal_drift", path)

    def test_fixed_cases_and_snapshot(self):
        from services_forecast.target import build_rows, write_csv

        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "monthly.csv"
            write_csv(build_rows(Path("eval/20261207T003354719670Z")), path)
            self.assertEqual(path.read_bytes(), Path("eval/monthly.csv").read_bytes())
            self.assertEqual(
                cases(complete_history(path)).to_csv(index=False), Path("eval/cases.csv").read_text()
            )
