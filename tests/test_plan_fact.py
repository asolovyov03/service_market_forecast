import csv
import json
import unittest
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from services_forecast.candidate import read_drivers
from services_forecast.pipeline import release_scenario
from services_forecast.plan_fact import actual_turnover, decompose, shapley
from services_forecast.report import write_report


class Interaction:
    def predict(self, scenario):
        # Прогноз зависит от всей предшествующей траектории и взаимодействия факторов.
        turnover = scenario.x.cumsum() * scenario.y.cumsum()
        return pd.DataFrame({"month": scenario.month, "forecast_rub": turnover})


class TestPlanFact(unittest.TestCase):
    def setUp(self):
        self.work = Path(self.enterContext(TemporaryDirectory()))
        self.months = ["2026-01", "2026-02", "2026-03"]
        self.plan = pd.DataFrame({"month": self.months, "x": [1, 1, 1], "y": [2, 2, 2]})
        self.actuals = self.plan.iloc[:2].assign(x=[2, 1], y=[1, 2])
        self.drivers = [{"name": "x", "unit": "%"}, {"name": "y", "unit": "руб."}]

    def test_interaction_and_lagged_effects(self):
        report = decompose(Interaction(), self.plan, self.actuals, self.drivers, 8, 11)
        # A=8, B=12, C=6, D=9. В самом отчётном месяце драйверы равны плану.
        self.assertEqual([row["difference"] for row in report["factors"]], [0, 0])
        self.assertEqual([row["contribution_rub"] for row in report["factors"]], [3.5, -2.5])
        self.assertEqual(report["residual_rub"], 2)
        self.assertEqual(report["difference_rub"], 3)
        self.assertEqual(report["actual_scenario_forecast_rub"], 9)

    def test_repeatable_exports_include_units_and_balanced_contributions(self):
        report = decompose(Interaction(), self.plan, self.actuals, self.drivers, 8, 11)
        report.update(report_id="r", release_id="p", territory="РФ")
        first, second = self.work / "first", self.work / "second"
        write_report(report, first)
        write_report(report, second)
        for name in ("report.csv", "report.md", "report.json"):
            self.assertEqual((first / name).read_bytes(), (second / name).read_bytes())
        self.assertEqual(json.loads((first / "report.json").read_text()), report)
        with (first / "report.csv").open(encoding="utf-8-sig") as stream:
            rows = list(csv.DictReader(stream, delimiter=";"))
        self.assertEqual(rows[1]["Ед. разницы"], "п. п.")
        self.assertEqual(rows[2]["Ед. разницы"], "руб.")
        self.assertEqual([row["Вклад, ₽"] for row in rows], ["", "3,50", "-2,50", "2,00", "3,00"])
        self.assertIn("37,50%", (first / "report.md").read_text())

    def test_no_drivers_and_zero_plan_do_not_invent_a_percentage(self):
        report = decompose(Interaction(), self.plan, self.actuals, [], 0, 10)
        report.update(report_id="r", release_id="p", territory="РФ")
        write_report(report, self.work / "export")
        summary = (self.work / "export/report.md").read_text()
        self.assertIn("нет внешних драйверов", summary)
        self.assertNotIn("%", summary)
        self.assertIn("10,00", summary)
        self.assertEqual(report["actual_scenario_forecast_rub"], 0)

    def test_missing_prior_month_is_not_imputed(self):
        path = self.work / "drivers.csv"
        path.write_text("month,x,y\n2026-01,2,\n2026-02,1,2\n")
        observed = read_drivers(path, self.months[:2], ["x", "y"], partial=True)
        report = decompose(Interaction(), self.plan, observed, self.drivers, 8, 11)
        self.assertEqual(report["status"], "incomplete")
        self.assertEqual(report["factors"][1]["missing_months"], ["2026-01"])
        self.assertIsNone(report["factors"][0]["contribution_rub"])
        self.assertIsNone(report["residual_rub"])
        report.update(report_id="r", release_id="p", territory="РФ")
        write_report(report, self.work / "partial")
        with (self.work / "partial/report.csv").open(encoding="utf-8-sig") as stream:
            rows = list(csv.DictReader(stream, delimiter=";"))
        self.assertEqual(rows[2]["Нет факта за"], "2026-01")
        self.assertTrue(all(not row["Вклад, ₽"] for row in rows[1:-1]))
        self.assertIn("Неполное", (self.work / "partial/report.md").read_text())

    def test_one_factor_and_reproducible_sampling(self):
        for count in (1, 8):
            names = [f"x{i}" for i in range(count)]
            result = shapley(names, lambda group: len(group) ** 2)
            self.assertEqual(result, shapley(names, lambda group: len(group) ** 2))
            self.assertEqual(sum(result[0].values()), count**2)

    def test_only_one_complete_actual_in_release_territory(self):
        path = self.work / "monthly.csv"
        path.write_text("month,territory,complete,total_rub\n2026-01,RU,False,\n2026-01,OTHER,True,100\n")
        with self.assertRaisesRegex(ValueError, "полный факт"):
            actual_turnover(path, "2026-01", "RU")

    def test_complete_flag_cannot_hide_missing_category_or_wrong_total(self):
        path = self.work / "monthly.csv"
        row = pd.read_csv("eval/monthly.csv").tail(1)
        month, territory = row.month.item(), row.territory.item()
        row.assign(rub_15=float("nan")).to_csv(path, index=False)
        with self.assertRaisesRegex(ValueError, "rub_15"):
            actual_turnover(path, month, territory)
        row.assign(total_rub=0).to_csv(path, index=False)
        with self.assertRaisesRegex(ValueError, "суммой категорий"):
            actual_turnover(path, month, territory)

    def test_release_uses_available_facts_per_driver(self):
        plan = self.work / "plan.csv"
        published = self.work / "published.csv"
        self.plan.to_csv(plan, index=False)
        published.write_text("month,x,y\n2026-01,0,4\n2026-02,3,\n")
        args = (self.months, ["x", "y"], plan, published, date(2026, 2, 28))
        result = release_scenario(*args)
        self.assertEqual(result.x.tolist(), [0, 3, 1])
        self.assertEqual(result.y.tolist(), [4, 2, 2])
        published.write_text("month,x,y\n2026-03,5,3\n")
        with self.assertRaisesRegex(ValueError, "после даты выпуска"):
            release_scenario(*args)
        published.write_text("month,x\n2026-01,5\n")
        self.plan.iloc[1:].to_csv(plan, index=False)
        with self.assertRaisesRegex(ValueError, "2026-01.*y"):
            release_scenario(*args)
