"""Выдача готовых отчётов пользователям с доступом к задаче план-факта."""

import os
from pathlib import Path
from typing import Annotated, Literal

from airflow.api_fastapi.core_api.security import DagAccessEntity, requires_access_dag
from airflow.plugins_manager import AirflowPlugin
from fastapi import Depends, FastAPI, HTTPException, Path as PathParam
from fastapi.responses import FileResponse

reports = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
read_report = requires_access_dag("GET", DagAccessEntity.TASK_INSTANCE, param_dag_id="services_plan_fact")


@reports.get("/{report_id}/report.{extension}", dependencies=[Depends(read_report)])
def download(
    report_id: Annotated[str, PathParam(pattern="^[0-9a-f]{32}$")],
    extension: Literal["csv", "md", "json"],
):
    root = Path(os.environ.get("SERVICES_FORECAST_ROOT", Path(__file__).resolve().parents[1]))
    directory = root / "outputs" / "plan_fact" / report_id
    path = directory / f"report.{extension}"
    if directory.is_symlink() or path.is_symlink() or not path.is_file():
        raise HTTPException(404, "Отчёт не найден")
    return FileResponse(path, filename=f"plan-fact-{report_id}.{extension}")


class ServicesReportsPlugin(AirflowPlugin):
    name = "services_reports"
    fastapi_apps = [{"app": reports, "url_prefix": "/services-plan-fact", "name": name}]
