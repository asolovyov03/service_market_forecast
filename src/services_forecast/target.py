"""Собрать месячный оборот в рублях из сохранённой выгрузки ЕМИСС."""

import argparse
import csv
import json
import sys
from calendar import monthrange
from collections.abc import Iterator
from datetime import date, timedelta
from decimal import Decimal, InvalidOperation
from hashlib import sha256
from itertools import groupby
from pathlib import Path
from tempfile import NamedTemporaryFile

from . import grid
from .basket import BASKET, RUSSIA, RUSSIA_FROM_2023, TERRITORIES, UNIT

FORM_ROWS = [service.form_row for services in BASKET.values() for service in services]
COLUMNS = ["month", "territory", *(f"rub_{code}" for code in FORM_ROWS), "total_rub", "complete"]


def rubles(value) -> Decimal | int | None:
    """Перевести значение ЕМИСС из тысяч рублей в рубли, сохранив пропуски."""
    if value is None:
        return None
    text = "".join(str(value).split()).replace(",", ".")
    if text in {"", "-", "–", "…", "..."}:
        return None
    try:
        number = Decimal(text) * 1000
    except InvalidOperation as exc:
        raise ValueError(f"Неизвестное значение в таблице: {value!r}") from exc
    if not number.is_finite() or number < 0:
        raise ValueError(f"Некорректный объём: {value!r}")
    return int(number) if number == number.to_integral_value() else number


def read_indicator(raw, indicator, months, start, end):
    """Развернуть таблицу в наблюдения (месяц, территория, строка формы, рубли)."""
    form_row_by_name = {service.name: service.form_row for service in BASKET[indicator]}
    for record in grid.grid_rows(raw):
        territory = record[f"dim{grid.TERRITORY}"]
        if territory not in TERRITORIES.values() or record[f"dim{grid.UNIT_OF_MEASURE}"] != UNIT:
            raise ValueError(f"{indicator}: неожиданная территория или единица измерения")
        form_row = form_row_by_name[record[f"dim{grid.CATEGORY}"]]

        for column, value in record.items():
            if column in grid.ROW_FIELDS:
                continue
            match = grid.VALUE_COLUMN.fullmatch(column)
            if not match:
                raise ValueError(f"{indicator}: изменился формат столбца {column}")
            year, period = match.group("year", "period")
            month = f"{year}-{months[period]:02}"
            if start <= month <= end:
                yield month, territory, form_row, rubles(value)


def load_observations(snapshot: Path, manifest: dict):
    """Собрать значения по месяцу, территории и категории до последнего факта."""
    observations = {}
    last_month = ""
    for indicator in BASKET:
        source = manifest["indicators"][indicator]
        raw = (snapshot / f"{indicator}.json").read_bytes()
        if sha256(raw).hexdigest() != source["sha256"]:
            raise ValueError(f"{indicator}: контрольная сумма исходного файла изменилась")

        has_values = False
        records = read_indicator(raw, indicator, source["months"], manifest["start"], manifest["end"])
        for month, territory, form_row, amount in records:
            by_territory = observations.setdefault(month, {})
            amounts = by_territory.setdefault(territory, {})
            if form_row in amounts:
                raise ValueError(f"Повтор значения: {month}, {territory}, строка {form_row}")
            amounts[form_row] = amount
            if amount is not None:
                has_values = True
                last_month = max(last_month, month)
        if not has_values:
            raise ValueError(f"{indicator}: за выбранный период нет численных данных")
    return observations, last_month


def calendar_months(start: str, end: str) -> Iterator[str]:
    current = date.fromisoformat(start + "-01")
    last = date.fromisoformat(end + "-01")
    while current <= last:
        yield current.strftime("%Y-%m")
        days_in_month = monthrange(current.year, current.month)[1]
        current += timedelta(days=days_in_month)


def build_rows(snapshot: Path) -> list[dict]:
    """Вернуть по одной строке на месяц и территорию, включая пропуски внутри ряда."""
    manifest = json.loads((snapshot / "manifest.json").read_text(encoding="utf-8"))
    observations, last_month = load_observations(snapshot, manifest)
    rows = []
    for month in calendar_months(manifest["start"], last_month):
        by_territory = observations.get(month)
        if not by_territory:
            territory = RUSSIA if month < "2023-01" else RUSSIA_FROM_2023
            by_territory = {territory: {}}

        for territory, amounts in sorted(by_territory.items()):
            values = {f"rub_{code}": amounts.get(code) for code in FORM_ROWS}
            complete = None not in values.values()
            rows.append({
                "month": month,
                "territory": territory,
                **values,
                "total_rub": sum(values.values()) if complete else None,
                "complete": complete,
            })
    return rows


def write_csv(rows: list[dict], output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", encoding="utf-8", newline="", dir=output.parent,
                            delete=False) as tmp:
        path = Path(tmp.name)
        try:
            writer = csv.DictWriter(tmp, fieldnames=COLUMNS)
            writer.writeheader()
            writer.writerows(rows)
            tmp.flush()
            path.replace(output)
        finally:
            path.unlink(missing_ok=True)


def report(rows: list[dict]) -> None:
    def coverage(row):
        return row["territory"], tuple(code for code in FORM_ROWS if row[f"rub_{code}"] is None)

    for (territory, missing), group in groupby(rows, coverage):
        segment = list(group)
        status = "пропущены " + ", ".join(missing) if missing else "корзина полная"
        print(f"{segment[0]['month']} — {segment[-1]['month']} ({len(segment)} мес.): {territory}, {status}")
    print("\nПоследние пять строк (₽):")
    writer = csv.DictWriter(sys.stdout, fieldnames=COLUMNS)
    writer.writeheader()
    writer.writerows(rows[-5:])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path, help="каталог выгрузки с manifest.json")
    parser.add_argument("--output", type=Path, help="по умолчанию data/processed/<версия>/monthly.csv")
    args = parser.parse_args()
    output = args.output or Path("data/processed") / args.snapshot.resolve().name / "monthly.csv"
    try:
        rows = build_rows(args.snapshot)
        write_csv(rows, output)
        report(rows)
        print(output)
    except (OSError, ValueError, KeyError) as exc:
        sys.exit(f"Сборка корзины: {exc}")


if __name__ == "__main__":
    main()
