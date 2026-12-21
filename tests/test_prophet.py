import csv
import json
import unittest
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from services_forecast.candidate import candidate, complete_history, predict, train_model
from services_forecast.inflation import inflation_rows
from services_forecast.pipeline import assumption_inputs, release_scenario
from services_forecast.tracking import digest

SNAPSHOT = Path("eval/inflation_20261221")
FACTS = SNAPSHOT / "inflation.csv"
DRIVER = "services_inflation_yoy"


class TestServicesInflation(unittest.TestCase):
    def test_release_form_covers_only_the_forecast_horizon(self):
        release_date = date(2026, 12, 21)
        inputs = assumption_inputs("prophet_inflation", "eval/monthly.csv", release_date, FACTS, FACTS)
        self.assertEqual(inputs["history"][-1], {"month": "2026-09", DRIVER: 7.97})
        self.assertEqual(inputs["published"][-1]["month"], "2027-12")
        self.assertEqual([row[DRIVER] for row in inputs["published"]], [10.86, 11.07] + [None] * 13)
        json.dumps(inputs, allow_nan=False)
        with self.assertRaisesRegex(ValueError, "после даты выпуска"):
            assumption_inputs("prophet_inflation", "eval/monthly.csv", date(2026, 10, 1), FACTS, FACTS)
        missing = assumption_inputs("prophet_inflation", "eval/monthly.csv", release_date, FACTS, None)
        self.assertTrue(all(row[DRIVER] is None for row in missing["published"]))
        self.assertEqual(
            assumption_inputs("seasonal_drift", "eval/monthly.csv", release_date, None, None),
            {"date": "2026-12-21", "drivers": []},
        )

    def test_snapshot_matches_official_indices(self):
        source = SNAPSHOT / "31074.json"
        meta = json.loads((SNAPSHOT / "manifest.json").read_text())
        self.assertEqual(digest(source), meta["sha256"])
        rows = list(inflation_rows(source.read_bytes(), meta["months"], meta["end"]))
        with FACTS.open() as stream:
            self.assertEqual(list(csv.reader(stream))[1:], [[m, str(v)] for m, v in rows])
        self.assertEqual(len(rows), 35)
        self.assertEqual(str(rows[-1][1]), "11.07")
        with self.assertRaisesRegex(ValueError, "2026-12"):
            list(inflation_rows(source.read_bytes(), meta["months"], "2026-12"))
        with self.assertRaisesRegex(ValueError, "категорию"):
            list(
                inflation_rows(
                    source.read_text().replace("Услуги", "Товары").encode(), meta["months"], meta["end"]
                )
            )

    def test_monthly_forecast_survives_reload_and_driver_change(self):
        history = complete_history("eval/monthly.csv")[["month", "total_rub"]]
        months = pd.period_range("2026-10", "2027-12", freq="M").astype(str).tolist()
        with TemporaryDirectory() as tmp:
            assumptions = Path(tmp) / "scenario.csv"
            pd.DataFrame({"month": months[2:], DRIVER: 9.0}).to_csv(assumptions, index=False)
            for name in ("prophet_trend", "prophet_inflation"):
                with self.subTest(name=name):
                    cls, card = candidate(name)
                    training = history
                    scenario = pd.DataFrame({"month": months})
                    if name == "prophet_inflation":
                        training = history.merge(pd.read_csv(FACTS), on="month", validate="one_to_one")
                        scenario = release_scenario(months, [DRIVER], assumptions, FACTS, date(2026, 12, 21))
                        self.assertEqual(scenario[DRIVER].tolist(), [10.86, 11.07] + [9.0] * 13)
                    model = train_model(cls, training, card["params"], scenario, Path(tmp) / name)
                    forecast = predict(model, scenario)
                    pd.testing.assert_frame_equal(forecast, predict(model, scenario), check_exact=True)
                    pd.testing.assert_frame_equal(forecast.head(3), predict(model, scenario.head(3)))
                    if name == "prophet_inflation":
                        changed = scenario.copy()
                        changed.loc[2, DRIVER] += 1
                        other = predict(model, changed)
                        self.assertNotEqual(forecast.forecast_rub[2], other.forecast_rub[2])
                        pd.testing.assert_frame_equal(forecast.drop(2), other.drop(2))
