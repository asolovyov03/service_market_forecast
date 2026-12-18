"""Оценка моделей по последним 12 полным месяцам."""

from pathlib import Path

from .candidate import candidate, check_length, check_numbers, complete_history, predict
from .quality import cases


def evaluate(name, monthly):
    model_class, card = candidate(name)
    full = complete_history(monthly)
    check_length(full, card["min_history_months"] + 12)
    history = full.iloc[:-12][["month", *card["history_columns"]]]
    check_numbers(history, card["history_columns"])
    model = model_class().fit(history, card["params"])
    window = cases(full)
    result = predict(model, window[["month"]])
    result["total_rub"] = window["total_rub"]
    result["absolute_error_rub"] = (result.forecast_rub - result.total_rub).abs()
    return result


if __name__ == "__main__":
    for name in ("seasonal_naive", "seasonal_drift"):
        result = evaluate(name, Path("eval/monthly.csv"))
        print(name, result.to_string(index=False, float_format="{:,.2f}".format), sep="\n")
        print(f"MAE 12 = {result.absolute_error_rub.mean() / 1e9:.6f} млрд ₽")
