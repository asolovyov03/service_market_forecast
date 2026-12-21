"""Скачать исходные таблицы ЕМИСС для корзины услуг."""

import argparse
import json
import re
import sys
from datetime import date, datetime, timezone
from hashlib import sha256
from html import unescape
from http.cookiejar import CookieJar
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import urlencode
from urllib.request import HTTPCookieProcessor, Request, build_opener

from .basket import BASKET, MONTHS, TERRITORIES, UNIT
from . import grid
from .target import build_rows

BASE = "https://www.fedstat.ru/indicator/"


def query(card: str, indicator: str, start: date, end: date):
    """Сформировать параметры таблицы и словарь кодов календарных месяцев."""
    dimensions = grid.parse_dimensions(card, indicator)
    categories = {service.fedstat_id: service.name for service in BASKET[indicator]}
    for field, expected in [(grid.TERRITORY, TERRITORIES), (grid.CATEGORY, categories)]:
        for code, name in expected.items():
            if dimensions[field].get(code) != name:
                raise ValueError(f"{indicator}: проверьте соответствие кода {code} строке {name}")

    period_by_name = {name: code for code, name in dimensions[grid.PERIOD].items()}
    months = {period_by_name[name]: number for number, name in enumerate(MONTHS, start=1)}
    # ЕМИСС сочетает каждый выбранный год с каждым периодом. Для нескольких
    # лет запрашиваем все месяцы и обрезаем крайние годы при сборке ряда.
    if start.year == end.year:
        periods = [code for code, month in months.items() if start.month <= month <= end.month]
    else:
        periods = months.keys()

    years = [str(year) for year in range(start.year, end.year + 1) if str(year) in dimensions[grid.YEAR]]
    units = [code for code, name in dimensions[grid.UNIT_OF_MEASURE].items() if name == UNIT]
    if not years or len(units) != 1 or indicator not in dimensions[grid.INDICATOR]:
        raise ValueError(f"{indicator}: проверьте годы, единицу измерения и код показателя")

    selection = {
        grid.INDICATOR: [indicator],
        grid.YEAR: years,
        grid.TERRITORY: TERRITORIES.keys(),
        grid.CATEGORY: categories.keys(),
        grid.UNIT_OF_MEASURE: units,
        grid.PERIOD: periods,
    }
    params = [("lineObjectIds", field) for field in grid.ROW_DIMENSIONS]
    params.extend(("columnObjectIds", field) for field in grid.COLUMN_DIMENSIONS)
    for field, codes in selection.items():
        params.extend(("selectedFilterIds", f"{field}_{code}") for code in codes)
    return params, months


def updated_at(card: str) -> str | None:
    text = " ".join(unescape(re.sub("<[^>]+>", " ", card)).split())
    match = re.search(r"Последнее обновление данных (\d{2}\.\d{2}\.\d{4})", text)
    return datetime.strptime(match[1], "%d.%m.%Y").date().isoformat() if match else None


def download_indicator(directory: Path, indicator: str, start: date, end: date, *, build_query=query) -> dict:
    """Сохранить исходный JSON одного показателя и вернуть запись для манифеста."""
    session = build_opener(HTTPCookieProcessor(CookieJar()))
    card_url = BASE + indicator
    with session.open(card_url, timeout=60) as response:
        card = response.read().decode("utf-8")

    params, months = build_query(card, indicator, start, end)
    endpoint = BASE + "dataGrid.do?id=" + indicator
    request = Request(
        endpoint,
        data=urlencode(params).encode(),
        headers={"Referer": card_url, "X-Requested-With": "XMLHttpRequest"},
    )
    with session.open(request, timeout=90) as response:
        raw = response.read()
    (directory / f"{indicator}.json").write_bytes(raw)
    return {
        "source": card_url,
        "endpoint": endpoint,
        "parameters": params,
        "months": months,
        "sha256": sha256(raw).hexdigest(),
        "indicator_updated_at": updated_at(card),
        "published_at": None,  # ЕМИСС не указывает дату публикации отдельного наблюдения.
    }


def download(root: Path, start: date, end: date) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    now = datetime.now(timezone.utc)
    version = now.strftime("%Y%m%dT%H%M%S%fZ")
    destination = root / version
    with TemporaryDirectory(prefix=".download-", dir=root) as temporary_dir:
        staging = Path(temporary_dir)
        sources = {}
        for indicator in BASKET:
            sources[indicator] = download_indicator(staging, indicator, start, end)
        manifest = {
            "version": version,
            "retrieved_at": now.isoformat(),
            "start": start.strftime("%Y-%m"),
            "end": end.strftime("%Y-%m"),
            "indicators": sources,
        }
        content = json.dumps(manifest, ensure_ascii=False, indent=2)
        (staging / "manifest.json").write_text(content + "\n", encoding="utf-8")

        # Публикуем версию только после успешной сборки из обоих ответов.
        build_rows(staging)
        staging.rename(destination)
    return destination


def month_arg(value: str) -> date:
    try:
        return date.fromisoformat(value + "-01")
    except ValueError as exc:
        raise argparse.ArgumentTypeError("ожидается YYYY-MM") from exc


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", type=month_arg, default=date(2017, 1, 1))
    parser.add_argument("--end", type=month_arg, default=date.today().replace(day=1))
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw/fedstat"))
    args = parser.parse_args()
    if args.start > args.end or args.start.year < 2017:
        parser.error("нужен диапазон с 2017 года, начало должно предшествовать концу")
    try:
        print(download(args.raw_dir, args.start, args.end))
    except (OSError, ValueError, KeyError) as exc:
        sys.exit(f"Загрузка ЕМИСС: {exc}")


if __name__ == "__main__":
    main()
