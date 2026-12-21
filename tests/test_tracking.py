import json
import unittest
from contextlib import chdir
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import mlflow
import pandas as pd

from services_forecast.pipeline import evaluate, refit
from services_forecast.plan_fact import plan_fact
from services_forecast.quality import METRIC, compare_evaluations
from services_forecast.release import checksums, publish
from services_forecast.tracking import artifact, digest, finished_run


class TestReleaseFiles(unittest.TestCase):
    def test_checksums_skip_root_manifest_and_python_cache(self):
        with TemporaryDirectory() as tmp:
            bundle = Path(tmp)
            model = bundle / "model"
            cache = model / "__pycache__"
            cache.mkdir(parents=True)
            (cache / "model.pyc").write_bytes(b"cache")
            (bundle / "manifest.json").write_text("{}")
            (model / "manifest.json").write_text("{}")
            (bundle / "forecast.csv").write_text("month,forecast_rub")

            expected = {
                "forecast.csv": digest(bundle / "forecast.csv"),
                "model/manifest.json": digest(model / "manifest.json"),
            }
            self.assertEqual(checksums(bundle), expected)


class TestTrackedEvaluation(unittest.TestCase):
    def setUp(self):
        root = Path(__file__).resolve().parents[1]
        work = Path(self.enterContext(TemporaryDirectory()))
        for name in ("eval", "requirements.lock"):
            (work / name).symlink_to(root / name)
        self.enterContext(chdir(work))
        self.addCleanup(mlflow.set_tracking_uri, mlflow.get_tracking_uri())
        mlflow.set_tracking_uri(f"sqlite:///{work / 'test.db'}")
        self.monthly = Path("eval/monthly.csv")

    def test_paired_scores_and_saved_model(self):
        selected = evaluate("seasonal_drift", self.monthly)
        baseline = finished_run(selected, "eval").data.tags["baseline_id"]
        scores = compare_evaluations([baseline, selected]).set_index("candidate")
        self.assertAlmostEqual(scores.loc["seasonal_naive", METRIC], 30.110708633)
        self.assertAlmostEqual(scores.loc["seasonal_drift", METRIC], 4.548442544)

        model = mlflow.pyfunc.load_model(str(artifact(selected, "model")))
        scenario = pd.read_csv(artifact(selected, "scenario.csv"))
        self.assertEqual(scenario.columns.tolist(), ["month"])
        saved = pd.read_csv(artifact(selected, "forecast.csv"), float_precision="round_trip")
        self.assertEqual(saved.month.tolist(), pd.read_csv("eval/cases.csv").month.tolist())
        pd.testing.assert_frame_equal(
            model.predict(scenario), saved[["month", "forecast_rub"]], check_exact=True
        )

    def test_saved_release_uses_published_driver_and_survives_a_late_actual(self):
        from services_forecast.models import seasonal_drift

        class TestDriverModel(seasonal_drift.Model):
            def predict(self, scenario):
                result = super().predict(scenario)
                result["forecast_rub"] += scenario["driver"].cumsum()
                return result

        card = dict(seasonal_drift.CONFIG, drivers=[{"name": "driver", "unit": "руб."}])
        history = pd.read_csv(self.monthly).tail(33)
        drivers = Path("history.csv")
        history[["month"]].assign(driver=0).to_csv(drivers, index=False)
        plan = Path("plan.csv")
        pd.DataFrame({"month": pd.period_range("2026-10", "2027-12", freq="M"), "driver": 3}).to_csv(
            plan, index=False
        )
        published = Path("published.csv")
        published.write_text("month,driver\n2026-10,5\n")
        with patch.multiple(seasonal_drift, CONFIG=card, Model=TestDriverModel):
            selected = evaluate("seasonal_drift", self.monthly, history_drivers=drivers, scenario_csv=drivers)
            rid = refit(
                selected,
                self.monthly,
                date(2026, 12, 8),
                history_drivers=drivers,
                scenario_csv=plan,
                published_drivers=published,
            )
            publish(rid, self.monthly)
        self.assertEqual(artifact(rid, "scenario_input.csv").read_bytes(), plan.read_bytes())
        self.assertEqual(pd.read_csv(artifact(rid, "scenario.csv")).driver.tolist(), [5] + [3] * 14)
        actual = Path("actual.csv")
        history.tail(1).assign(month="2026-11").to_csv(actual, index=False)
        partial = plan_fact(rid, "2026-11", actual, published)
        self.assertEqual(partial["status"], "incomplete")
        published.write_text("month,driver\n2026-10,4\n2026-11,1\n")
        report = plan_fact(rid, "2026-11", actual, published)
        self.assertEqual(report["factors"][0]["contribution_rub"], -3)
        self.assertEqual(report["factors"][0]["difference"], -2)
        self.assertNotEqual(report["report_id"], partial["report_id"])
        self.assertEqual(json.loads(artifact(partial["report_id"], "report.json").read_text()), partial)
        for result in (partial, report):
            folder = Path("outputs/plan_fact") / result["report_id"]
            for name in ("report.csv", "report.md", "report.json"):
                self.assertEqual(
                    (folder / name).read_bytes(), artifact(result["report_id"], name).read_bytes()
                )

    def test_holdout_changes_errors_but_not_predictions(self):
        path = Path("monthly.csv")
        frame = pd.read_csv(self.monthly).tail(25).reset_index(drop=True)
        frame.to_csv(path, index=False)
        first = evaluate("seasonal_drift", path)
        frame.loc[13:, "total_rub"] *= 2
        frame.to_csv(path, index=False)
        second = evaluate("seasonal_drift", path)
        original = pd.read_csv(artifact(first, "forecast.csv"))
        changed = pd.read_csv(artifact(second, "forecast.csv"))
        pd.testing.assert_series_equal(original.forecast_rub, changed.forecast_rub, check_exact=True)
        self.assertTrue((original.absolute_error_rub != changed.absolute_error_rub).all())
        with self.assertRaisesRegex(ValueError, "срез данных"):
            compare_evaluations([first, second])

    def test_drift_requires_thirteen_months_before_holdout(self):
        path = Path("monthly.csv")
        pd.read_csv(self.monthly).tail(24).to_csv(path, index=False)
        with self.assertRaisesRegex(ValueError, "Нужны 25"):
            evaluate("seasonal_drift", path)

    def test_publish_rechecks_eval_and_annual_totals_before_registration(self):
        selected = evaluate("seasonal_drift", self.monthly)
        refit_id = refit(selected, self.monthly, date(2026, 12, 8))
        client = mlflow.MlflowClient()
        with patch("mlflow.register_model") as register:
            for run_id, name in [(selected, "forecast.csv"), (refit_id, "annual.csv")]:
                with self.subTest(name=name):
                    original = artifact(run_id, name)
                    path = Path(name)
                    path.write_text("changed")
                    client.log_artifact(run_id, str(path))
                    with self.assertRaisesRegex(ValueError, name):
                        publish(refit_id, self.monthly)
                    client.log_artifact(run_id, str(original))
            register.assert_not_called()
        self.assertFalse(Path("outputs/releases").exists())
