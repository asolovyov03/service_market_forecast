import csv
import json
import os
import shutil
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import pandas as pd

from services_forecast.candidate import complete_history, predict, read_drivers
from services_forecast.quality import cases, compare_evaluations, passes_gate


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

    def test_gate_is_inclusive_and_handles_zero(self):
        for score, base, accepted in [
            (9, 10, True),
            (9.01, 10, False),
            (0, 0, True),
            (1, 0, False),
            (float("nan"), 1, False),
            (1, float("inf"), False),
        ]:
            with self.subTest(score=score):
                self.assertEqual(passes_gate(score, base, 0.10), accepted)

    def test_fixed_cases_and_snapshot(self):
        from services_forecast.target import build_rows, write_csv

        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "monthly.csv"
            write_csv(build_rows(Path("eval/20261207T003354719670Z")), path)
            self.assertEqual(path.read_bytes(), Path("eval/monthly.csv").read_bytes())
            self.assertEqual(
                cases(complete_history(path)).to_csv(index=False), Path("eval/cases.csv").read_text()
            )

    def test_cli_end_to_end(self):
        work, cli = self.workspace()
        selected = cli("eval", "seasonal_drift")
        gate = json.loads(cli("validate", selected))
        self.assertAlmostEqual(gate["score"], 4.54844254444445)
        self.assertAlmostEqual(gate["baseline"], 30.1107086333333)
        weak = cli("eval", "seasonal_naive", "--baseline-id", gate["baseline_id"])
        self.assertIn("выше порога", cli("release", weak, ok=False))
        self.assertFalse((work / "outputs/releases").exists())
        rows = (work / "eval/monthly.csv").read_bytes().splitlines(keepends=True)
        (work / "august.csv").write_bytes(b"".join(rows[:-1]))
        self.assertIn("Срез данных", cli("release", selected, "august.csv", ok=False))
        rid = cli("release", selected, "--date", "2026-12-08")
        self.assertEqual(cli("publish", rid), rid)
        replay = list(csv.DictReader(cli("replay", rid).splitlines()))
        self.assertEqual(len(replay), 15)
        bundle = work / "outputs/releases" / rid
        self.assertEqual(replay, list(csv.DictReader((bundle / "forecast.csv").read_text().splitlines())))
        self.assertEqual(replay[-1]["month"], "2027-12")
        self.assertEqual(len(pd.read_csv(bundle / "annual.csv")), 2)
        self.assertEqual(cli("verify", rid), rid)
        actual = pd.read_csv(work / "eval/monthly.csv").tail(1).assign(month="2026-10")
        actual.to_csv(work / "actual.csv", index=False)
        report = json.loads(cli("plan-fact", rid, "2026-10", "actual.csv"))
        self.assertEqual(report["release_id"], rid)
        self.assertEqual(report["status"], "complete")
        self.assertEqual(report["factors"], [])
        self.assertEqual(report["plan_rub"], float(replay[0]["forecast_rub"]))
        self.assertEqual(report["residual_rub"], actual.total_rub.item() - report["plan_rub"])
        self.assertIn("вне горизонта", cli("plan-fact", rid, "2026-09", "actual.csv", ok=False))
        (bundle / "forecast.csv").write_text("changed")
        self.assertIn("повреждён", cli("verify", rid, ok=False))
        self.assertIn("повреждён", cli("plan-fact", rid, "2026-10", "actual.csv", ok=False))

    def workspace(self):
        work = Path(self.enterContext(TemporaryDirectory()))
        root = Path(__file__).resolve().parents[1]
        for name in ["requirements.lock", "eval"]:
            (work / name).symlink_to(root / name)
        shutil.copytree(
            root / "src/services_forecast",
            work / "src/services_forecast",
            ignore=shutil.ignore_patterns("__pycache__"),
        )
        env = dict(
            os.environ, PYTHONPATH=str(work / "src"), MLFLOW_TRACKING_URI=f"sqlite:///{work / 'tracking.db'}"
        )
        env.pop("MLFLOW_REGISTRY_URI", None)

        def cli(*args, module="forecast", ok=True):
            result = subprocess.run(
                [sys.executable, "-m", f"services_forecast.{module}", *args],
                cwd=work,
                env=env,
                capture_output=True,
                text=True,
            )
            if ok:
                self.assertEqual(result.returncode, 0, result.stderr)
                return result.stdout.strip()
            self.assertNotEqual(result.returncode, 0)
            return result.stderr

        return work, cli
