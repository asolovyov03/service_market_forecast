"""Контрольное окно из последних 12 полных месяцев."""

from .candidate import check_numbers


def cases(full):
    frame = full.tail(12)[["month", "total_rub"]].copy()
    check_numbers(frame, ["total_rub"])
    frame.insert(0, "id", "market-" + frame.month)
    frame["category"] = "monthly"
    frame["cutoff"] = full.month.iloc[-13]
    frame["step"] = range(1, 13)
    return frame.reset_index(drop=True)
