"""Проверка карточки, обучающей выборки и интерфейса прогноза."""

from copy import deepcopy
from importlib import import_module

import numpy as np
import pandas as pd

from .target import FORM_ROWS


def candidate(name):
    if not name.isidentifier() or name.startswith("_"):
        raise ValueError("Ожидается имя модуля модели в services_forecast.models")
    module_name = f"services_forecast.models.{name}"
    try:
        module = import_module(module_name)
    except ModuleNotFoundError as exc:
        if exc.name != module_name:
            raise
        raise ValueError(f"Нет модели {name}") from exc
    card = deepcopy(module.CONFIG)
    if card.get("name") != name:
        raise ValueError("CONFIG.name должен совпадать с именем модуля")
    for key in ("name", "version", "features_version"):
        if not isinstance(card.get(key), str) or not card[key].strip():
            raise ValueError(f"CONFIG: требуется {key}")
    if not isinstance(card.get("params"), dict):
        raise ValueError("CONFIG: params должен быть объектом")
    if type(card.get("min_history_months")) is not int or card["min_history_months"] < 1:
        raise ValueError("CONFIG: требуется положительное min_history_months")
    allowed = {"total_rub", *(f"rub_{code}" for code in FORM_ROWS)}
    columns = card["history_columns"]
    if not isinstance(columns, list) or any(not isinstance(c, str) for c in columns):
        raise ValueError("history_columns должен быть списком имён столбцов")
    if len(columns) != len(set(columns)) or set(columns) - allowed:
        raise ValueError(f"Некорректные history_columns: {columns}")
    if card["drivers"]:
        raise ValueError("Для этой оценки нужна модель без внешних показателей")
    return module.Model, card


def month_period(value):
    period = pd.Period(value, freq="M")
    if str(period) != value or pd.isna(period):
        raise ValueError(f"Требуется месяц YYYY-MM: {value}")
    return period


def check_numbers(frame, columns):
    for column in columns:
        if column not in frame:
            raise ValueError(f"Нет столбца {column}")
        values = frame[column]
        numeric = pd.api.types.is_numeric_dtype(values) and not pd.api.types.is_bool_dtype(values)
        if not numeric:
            raise ValueError(f"Требуются числовые значения {column}")
        invalid = ~np.isfinite(values)
        if invalid.any():
            raise ValueError(f"{frame.loc[invalid, 'month'].iloc[0]}: пропущено или некорректно {column}")


def complete_history(path):
    frame = pd.read_csv(path, float_precision="round_trip")
    periods = frame["month"].map(month_period)
    frame = frame.loc[frame["complete"].eq(True)].copy()
    if frame.empty:
        raise ValueError("В ряду нет полного месяца")
    frame.index = periods.loc[frame.index]
    frame = frame.sort_index()
    if frame.index.duplicated().any():
        raise ValueError(f"Несколько полных строк за {frame.index[frame.index.duplicated()][0]}")
    # Последний сопоставимый участок заканчивается последним полным фактом.
    month_gap = frame.index.to_series().astype("int64").diff().ne(1)
    boundary = month_gap | frame["territory"].ne(frame["territory"].shift())
    return frame.loc[frame.index[boundary][-1] :].reset_index(drop=True)


def predict(model, scenario):
    result = model.predict(scenario.copy())
    if not isinstance(result, pd.DataFrame) or list(result.columns) != ["month", "forecast_rub"]:
        raise ValueError("Модель должна вернуть DataFrame со столбцами month, forecast_rub")
    months = list(result["month"])
    expected = list(scenario["month"])
    if months != expected:
        raise ValueError(f"Месяцы прогноза: ожидались {expected}, получены {months}")
    check_numbers(result, ["forecast_rub"])
    return result.reset_index(drop=True)


def check_length(history, minimum):
    if len(history) < minimum:
        available = f"{history['month'].iloc[0]} — {history['month'].iloc[-1]}" if len(history) else "пусто"
        raise ValueError(
            f"Нужны {minimum} полных последовательных месяцев, доступны {len(history)} ({available})"
        )
