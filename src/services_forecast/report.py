"""Фиксированные представления одного расчёта план-факта."""

import csv
import json
from pathlib import Path

HEADERS = ("Показатель", "Ед.", "План", "Факт", "Разница", "Ед. разницы", "Вклад, ₽", "Нет факта за")


def report_rows(report):
    plan, actual, gap = report["plan_rub"], report["actual_rub"], report["difference_rub"]
    yield ("Оборот", "₽", plan, actual, gap, "₽", None, "")
    for factor in report["factors"]:
        unit = factor["unit"]
        name = factor["name"]
        yield (
            "Инфляция услуг" if name == "services_inflation_yoy" else name,
            unit,
            factor["plan"],
            factor["actual"],
            factor["difference"],
            "п. п." if unit.startswith("%") else unit,
            factor["contribution_rub"],
            ", ".join(factor["missing_months"]),
        )
    yield ("Остаточное отклонение", "", None, None, None, "", report["residual_rub"], "")
    yield ("Факт минус план", "", None, None, None, "", gap, "")


def cell(value, *, markdown=False):
    if value is None:
        return "—" if markdown else ""
    if isinstance(value, str):
        if markdown:
            return value.replace("|", r"\|").replace("\n", " ")
        if value.lstrip().startswith(("=", "+", "-", "@")):
            return "'" + value
        return value
    number = f"{value:,.2f}" if markdown else f"{value:.2f}"
    return number.replace(",", " ").replace(".", ",")


def write_report(report, directory: Path):
    directory.mkdir()
    (directory / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    complete = report["status"] == "complete"
    status = "Полное" if complete else "Неполное"
    month = report["month"]
    rows = list(report_rows(report))
    plan = report["plan_rub"]
    percent = 100 * report["difference_rub"] / plan if plan else None
    revised = report["actual_scenario_forecast_rub"]
    with (directory / "report.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.writer(stream, delimiter=";")
        writer.writerow(
            [
                "Месяц",
                *HEADERS,
                "Разложение",
                "Отклонение от плана, %",
                "Прогноз при фактических драйверах, ₽",
                "ID выпуска",
                "ID отчёта",
            ]
        )
        for i, row in enumerate(rows):
            writer.writerow(
                [
                    month,
                    *map(cell, row),
                    status,
                    cell(percent) if i == 0 else "",
                    cell(revised) if i == 0 else "",
                    report["release_id"],
                    report["report_id"],
                ]
            )

    lines = [
        f"# План-факт рынка услуг за {month}",
        "",
        report["territory"],
        "",
        f"**Разложение отклонения** · {status}",
        "",
        "| " + " | ".join(HEADERS) + " |",
        "|---|---|---:|---:|---:|---|---:|---|",
    ]
    for row in rows:
        lines.append("| " + " | ".join(cell(v, markdown=True) for v in row) + " |")
    if percent is not None:
        lines.extend(["", f"Отклонение от плана составляет {cell(percent, markdown=True)}%."])
    if not complete:
        lines.extend(["", "Не хватает фактов по драйверам. Вклады и остаток пока не рассчитаны."])
    elif report["factors"]:
        lines.extend(
            ["", f"Прогноз при фактических значениях драйверов равен {cell(revised, markdown=True)} ₽."]
        )
    else:
        lines.extend(["", "У модели нет внешних драйверов. Весь разрыв отнесён к остатку."])
    lines.extend(["", f"Выпуск `{report['release_id']}` · Отчёт `{report['report_id']}`", ""])
    (directory / "report.md").write_text("\n".join(lines), encoding="utf-8")
