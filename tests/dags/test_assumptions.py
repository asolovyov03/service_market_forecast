import csv
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from services_market import assumption_form, release_args


class TestAssumptions(unittest.TestCase):
    def setUp(self):
        self.folder = Path(self.enterContext(TemporaryDirectory()))
        self.selected = {
            "eval_id": "test-eval",
            "name": "two_drivers",
            "inputs": {
                "date": "2026-12-21",
                "drivers": [{"name": "price", "unit": "%"}, {"name": "income", "unit": "%"}],
                "history": [{"month": "2026-09", "price": 7, "income": 3}],
                "published": [
                    {"month": "2026-10", "price": 9, "income": 2},
                    {"month": "2026-11", "price": 10, "income": None},
                    {"month": "2026-12", "price": None, "income": None},
                ],
            },
        }
        self.values = {"price__2026-12": 8.25, "income__2026-11": 0, "income__2026-12": -1}

    def test_only_unknown_cells_are_editable(self):
        body, fields = assumption_form(self.selected)
        self.assertIn("2026-11 — 10 % (факт)", body)
        self.assertEqual(
            {key: field.value for key, field in fields.items()},
            {"price__2026-12": 10, "income__2026-11": 2, "income__2026-12": 2},
        )
        approved = {"eval_id": "test-eval", "values": self.values}
        args = release_args(self.folder, self.selected, approved)
        self.assertEqual(args[:2], ["--date", "2026-12-21"])
        with (self.folder / "scenario.csv").open() as stream:
            self.assertEqual(
                list(csv.reader(stream)),
                [["month", "price", "income"], ["2026-11", "", "0"], ["2026-12", "8.25", "-1"]],
            )

    def test_invalid_or_unrelated_approval_cannot_reach_refit(self):
        for value in (None, True, "7", float("nan"), float("inf")):
            values = {**self.values, "price__2026-12": value}
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "требуется число"):
                release_args(self.folder, self.selected, {"eval_id": "test-eval", "values": values})
        for approval in (
            {"eval_id": "wrong", "values": self.values},
            {"eval_id": "test-eval", "values": {}},
            {"eval_id": "test-eval", "values": {**self.values, "price__2026-10": 99}},
        ):
            with self.assertRaises(ValueError):
                release_args(self.folder, self.selected, approval)
