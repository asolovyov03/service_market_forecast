import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import pandas as pd

from services_forecast.candidate import complete_history, predict, read_drivers
from services_forecast.quality import cases, compare_evaluations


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

    def test_drivers_align_to_requested_months_and_report_missing_fact(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "drivers.csv"
            path.write_text("month,price\n2025-02,102\n2025-01,100\n")
            requested = ["2025-01", "2025-02"]
            self.assertEqual(read_drivers(path, requested, ["price"])["price"].tolist(), [100, 102])
            with self.assertRaisesRegex(ValueError, "2025-03.*price"):
                read_drivers(path, [*requested, "2025-03"], ["price"])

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


class TestForecastCommands(unittest.TestCase):
    def test_compare_requires_same_data_and_window(self):
        tags = {"candidate": "seasonal_naive", "candidate_version": "1.0", "data_sha256": "original"}
        params = {"cutoff": "2024-09", "first_month": "2024-10", "last_month": "2025-09"}
        first = Mock()
        first.data.tags, first.data.params = tags, params
        first.data.metrics = {"mae_12_billion_rub": 1.0}
        for other_tags, other_params in [
            (dict(tags, data_sha256="revised"), params),
            (tags, dict(params, cutoff="2024-08")),
        ]:
            second = Mock()
            second.data.tags, second.data.params = other_tags, other_params
            with patch("services_forecast.quality.finished_run", side_effect=[first, second]):
                with self.assertRaisesRegex(ValueError, "срез данных или окно"):
                    compare_evaluations(["first", "second"])

    def test_fixed_cases_and_snapshot(self):
        from services_forecast.target import build_rows, write_csv

        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "monthly.csv"
            write_csv(build_rows(Path("eval/20261207T003354719670Z")), path)
            self.assertEqual(path.read_bytes(), Path("eval/monthly.csv").read_bytes())
            self.assertEqual(
                cases(complete_history(path)).to_csv(index=False), Path("eval/cases.csv").read_text()
            )
