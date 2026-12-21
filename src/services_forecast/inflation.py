"""Скачать из ЕМИСС годовой рост цен на услуги для территории корзины с 2024 года."""

import argparse
import csv
import json
from datetime import date, datetime, timezone
from decimal import Decimal, InvalidOperation
from pathlib import Path
from tempfile import TemporaryDirectory

from . import grid
from .basket import MONTHS, RUSSIA_FROM_2023
from .fedstat import download_indicator, month_arg
from .target import calendar_months

START = date(2024, 1, 1)
INDICATOR = "31074"
FILTERS = {
    grid.INDICATOR: (INDICATOR, "Индексы потребительских цен на товары и услуги"),
    "57937": ("1704140", "К соответствующему периоду предыдущего года"),
    "58273": ("1744147", "Услуги"),
    grid.TERRITORY: ("1849012", RUSSIA_FROM_2023),
    grid.UNIT_OF_MEASURE: ("950473", "процент"),
}


def query(card, indicator, start, end):
    dimensions = grid.parse_dimensions(card, indicator, tuple(FILTERS))
    selection = {}
    for field, (code, label) in FILTERS.items():
        if dimensions[field].get(code) != label:
            raise ValueError(f"{indicator}: изменился код для {label}")
        selection[field] = [code]
    codes = {label: code for code, label in dimensions[grid.PERIOD].items()}
    months = {codes[name]: i for i, name in enumerate(MONTHS, 1)}
    selection[grid.YEAR] = [str(year) for year in range(start.year, end.year + 1)]
    selection[grid.PERIOD] = months.keys()
    params = [("lineObjectIds", field) for field in FILTERS]
    params.extend(("columnObjectIds", field) for field in grid.COLUMN_DIMENSIONS)
    params.extend(
        ("selectedFilterIds", f"{key}_{code}") for key, values in selection.items() for code in values
    )
    return params, months


def inflation_rows(raw, months, end):
    (row,) = grid.grid_rows(raw)
    labels = {f"dim{field}": label for field, (_, label) in FILTERS.items()}
    if any(row.get(key) != label for key, label in labels.items()):
        raise ValueError("Проверьте вид индекса цен, категорию, территорию и единицы")
    values = {}
    for column in row.keys() - labels.keys():
        match = grid.VALUE_COLUMN.fullmatch(column)
        if not match or match["period"] not in months:
            raise ValueError(f"Неизвестный период ИПЦ: {column}")
        month = f"{match['year']}-{months[match['period']]:02}"
        if month > end:
            continue
        try:
            index = Decimal(str(row[column]).replace(",", "."))
        except InvalidOperation as exc:
            raise ValueError(f"{month}: нет численного ИПЦ услуг") from exc
        if not index.is_finite() or index <= 0 or month in values:
            raise ValueError(f"{month}: неверный или повторный ИПЦ")
        values[month] = index - 100
    for month in calendar_months(START.strftime("%Y-%m"), end):
        if month not in values:
            raise ValueError(f"{month}: нет ИПЦ услуг")
        yield month, values[month]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--end", type=month_arg, required=True, help="Последний опубликованный месяц YYYY-MM")
    args = parser.parse_args()
    if args.end < START:
        parser.error("Нужен месяц с января 2024 года")
    root = Path("data/raw/inflation")
    root.mkdir(exist_ok=True, parents=True)
    now = datetime.now(timezone.utc)
    destination = root / now.strftime("%Y%m%dT%H%M%S%fZ")
    with TemporaryDirectory(dir=root) as tmp:
        folder = Path(tmp)
        meta = download_indicator(folder, INDICATOR, START, args.end, build_query=query)
        meta.update(retrieved_at=now.isoformat(), end=args.end.strftime("%Y-%m"))
        (folder / "manifest.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n")
        raw = (folder / f"{INDICATOR}.json").read_bytes()
        with (folder / "inflation.csv").open("w", newline="") as stream:
            writer = csv.writer(stream, lineterminator="\n")
            writer.writerow(["month", "services_inflation_yoy"])
            writer.writerows(inflation_rows(raw, meta["months"], meta["end"]))
        folder.rename(destination)
    print(destination / "inflation.csv")


if __name__ == "__main__":
    main()
