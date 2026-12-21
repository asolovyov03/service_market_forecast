"""Формат таблицы ЕМИСС. Идентификаторы измерений задаёт сам портал."""

import json
import re

INDICATOR = "0"
TERRITORY = "57831"
CATEGORY = "57939"
UNIT_OF_MEASURE = "30611"
YEAR = "3"
PERIOD = "33560"

ROW_DIMENSIONS = (INDICATOR, TERRITORY, CATEGORY, UNIT_OF_MEASURE)
COLUMN_DIMENSIONS = (YEAR, PERIOD)
ROW_FIELDS = {f"dim{dimension}" for dimension in ROW_DIMENSIONS}

# Пример ключа значения: dim2024_1540282_d103155684_i8968.
VALUE_COLUMN = re.compile(r"dim(?P<year>\d{4})_(?P<period>\d+)_d\d+_i\d+")

# Справочники находятся в JavaScript-блоке filters на странице показателя.
DIMENSION_BLOCK = re.compile(
    r"(\d+):\s*\{\s*title:\s*'[^']+',\s*all:\s*\w+,\s*values:\s*\{"
    r"(.*?)\}\s*,\s*indicator:",
    re.DOTALL,
)
FILTER_OPTION = re.compile(r"(\d+):\s*\{\s*title:\s*'([^']+)',\s*order:")


def parse_dimensions(card: str, indicator: str, rows=ROW_DIMENSIONS) -> dict[str, dict[str, str]]:
    """Прочитать пары код–название для каждого измерения карточки."""
    text = re.sub(r"\\u([0-9A-Fa-f]{4})", lambda match: chr(int(match[1], 16)), card)
    filters = text.split("filters:", 1)[-1].split("grid.init", 1)[0]
    dimensions = {
        field: dict(FILTER_OPTION.findall(options)) for field, options in DIMENSION_BLOCK.findall(filters)
    }
    if set(dimensions) != set(rows + COLUMN_DIMENSIONS):
        raise ValueError(f"{indicator}: изменился набор измерений карточки")
    return dimensions


def grid_rows(raw: bytes) -> list[dict]:
    try:
        grid = json.loads(raw)
    except ValueError as exc:
        raise ValueError("ЕМИСС вернул ответ, который не удалось прочитать как JSON") from exc

    rows = grid.get("results") if isinstance(grid, dict) else None
    if not isinstance(rows, list) or not rows:
        raise ValueError("ЕМИСС вернул пустую таблицу или изменил структуру ответа")
    if not all(isinstance(row, dict) for row in rows):
        raise ValueError("ЕМИСС изменил формат строк таблицы")
    if str(grid.get("__count", len(rows))) != str(len(rows)):
        raise ValueError("ЕМИСС вернул только часть запрошенных строк")
    return rows
