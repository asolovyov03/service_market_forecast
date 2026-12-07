import json
import unittest
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

from services_forecast.basket import BASKET, RUSSIA_FROM_2023, UNIT
from services_forecast.grid import grid_rows
from services_forecast.target import build_rows, rubles


def write_sample_snapshot(directory: Path) -> None:
    """В январе пропущена одна категория, в феврале по всем категориям опубликованы нули."""
    sources = {}
    for indicator, services in BASKET.items():
        records = []
        for service in services:
            record = {
                "dim57831": RUSSIA_FROM_2023,
                "dim57939": service.name,
                "dim30611": UNIT,
                "dim2024_2_d10_i11": "0",
            }
            if service.form_row != "15":
                record["dim2024_1_d10_i11"] = "1,5"
            records.append(record)

        raw = json.dumps({"results": records}).encode()
        (directory / f"{indicator}.json").write_bytes(raw)
        sources[indicator] = {
            "months": {"1": 1, "2": 2},
            "sha256": sha256(raw).hexdigest(),
        }

    manifest = {"start": "2024-01", "end": "2024-02", "indicators": sources}
    (directory / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")


class TestMonthlyTarget(unittest.TestCase):
    def setUp(self):
        self.snapshot = Path(self.enterContext(TemporaryDirectory()))
        write_sample_snapshot(self.snapshot)

    def test_missing_category_leaves_total_empty(self):
        january, _ = build_rows(self.snapshot)
        self.assertFalse(january["complete"])
        self.assertIsNone(january["total_rub"])
        self.assertIsNone(january["rub_15"])
        self.assertEqual(january["rub_02"], 1500)

    def test_published_zero_counts_as_a_value(self):
        _, february = build_rows(self.snapshot)
        self.assertTrue(february["complete"])
        self.assertEqual(february["total_rub"], 0)

    def test_changed_snapshot_fails_checksum(self):
        (self.snapshot / "57792.json").write_bytes(b"{}")
        with self.assertRaisesRegex(ValueError, "контрольная сумма"):
            build_rows(self.snapshot)


class TestFedstatValues(unittest.TestCase):
    def test_rejects_html_empty_grid_and_truncated_grid(self):
        for payload in [b"<html></html>", b'{"results":[]}', b'{"results":[{}],"__count":2}']:
            with self.subTest(payload=payload), self.assertRaises(ValueError):
                grid_rows(payload)

    def test_parses_thousands_of_rubles_and_missing_marker(self):
        self.assertEqual(rubles("3 704 135,2"), 3_704_135_200)
        self.assertIsNone(rubles("…"))
        with self.assertRaises(ValueError):
            rubles("unknown")
