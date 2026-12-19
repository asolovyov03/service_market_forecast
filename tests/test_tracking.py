import unittest
from contextlib import chdir
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import mlflow
import pandas as pd

from services_forecast.pipeline import evaluate, refit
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
