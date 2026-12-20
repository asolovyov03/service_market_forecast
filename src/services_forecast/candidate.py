"""Проверка карточки, обучающей выборки и интерфейса прогноза."""

import sys
from copy import deepcopy
from importlib import import_module
from pathlib import Path

import cloudpickle
import mlflow
import numpy as np
import pandas as pd
from mlflow.models import ModelSignature
from mlflow.types import ColSpec, Schema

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
    names = set()
    if not isinstance(card["drivers"], list):
        raise ValueError("drivers должен быть списком показателей")
    for driver in card["drivers"]:
        if not isinstance(driver, dict):
            raise ValueError("Для драйвера нужны name и unit")
        name = driver["name"]
        unit = driver["unit"]
        if not isinstance(name, str) or not name.strip() or not isinstance(unit, str) or not unit.strip():
            raise ValueError("Для драйвера нужны name и unit")
        if name in names | allowed | {"month", "complete", "territory", "forecast_rub"}:
            raise ValueError(f"Повтор или зарезервированное имя драйвера: {name}")
        names.add(name)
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


def read_drivers(path, months, names, *, partial=False):
    table = pd.DataFrame({"month": list(months)})
    if names:
        if path is None:
            if partial:
                return table.reindex(columns=["month", *names])
            raise ValueError(f"Для {', '.join(names)} требуется CSV за {months[0]} — {months[-1]}")
        source = pd.read_csv(path, float_precision="round_trip")
        required = ["month"] if partial else ["month", *names]
        missing = set(required) - set(source.columns)
        if missing:
            raise ValueError(f"В {path} нет столбцов {sorted(missing)}")
        source = source.reindex(columns=["month", *names])
        table = table.merge(source, on="month", how="left", validate="one_to_one")
        for name in names:
            observed = table.dropna(subset=[name]) if partial else table
            if not observed.empty:
                check_numbers(observed, [name])
        table[names] = table[names].astype(float)
    return table


def train_model(model_class, history, params, scenario, destination):
    """Сохраняем состояние и код локальных классов, затем проверяем загрузку."""
    fitted = model_class().fit(history.copy(), deepcopy(params))

    class Adapter(mlflow.pyfunc.PythonModel):
        def predict(self, context, model_input):
            return fitted.predict(model_input.copy())

    modules = [m for name, m in sys.modules.copy().items() if name.startswith("services_forecast.models.")]
    for module in modules:
        cloudpickle.register_pickle_by_value(module)
    try:
        requirements = Path("requirements.lock").read_text().splitlines()
        signature = ModelSignature(
            inputs=Schema(
                [ColSpec("string", "month"), *[ColSpec("double", c) for c in scenario.columns[1:]]]
            ),
            outputs=Schema([ColSpec("string", "month"), ColSpec("double", "forecast_rub")]),
        )
        mlflow.pyfunc.save_model(
            signature=signature,
            path=str(destination),
            python_model=Adapter(),
            input_example=scenario,
            pip_requirements=[s for s in requirements if not s.startswith(("httpx=", "httpcore=", "ruff="))],
        )
    finally:
        for module in modules:
            cloudpickle.unregister_pickle_by_value(module)
    return mlflow.pyfunc.load_model(str(destination))


def predict(model, scenario):
    # CSV с целыми значениями драйверов читается как int64. PyFunc ожидает double.
    drivers = [c for c in scenario.columns if c != "month"]
    check_numbers(scenario, drivers)
    request = scenario.astype({name: "float64" for name in drivers})
    result = model.predict(request)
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
