"""Локальный MLflow и происхождение запуска."""

import hashlib
import json
import os
import platform
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path

import mlflow

POLICY_PATH = Path("eval/policy.json")
LOCK = Path("requirements.lock")
PACKAGE = Path(__file__).parent


def configure_tracking():
    mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db"))
    mlflow.set_experiment("services-market-forecast")


def finished_run(run_id, stage):
    run = mlflow.get_run(run_id)
    if run.info.status != "FINISHED" or run.data.tags.get("stage") != stage:
        raise ValueError(f"{run_id}: нужен завершённый {stage}")
    return run


def artifact(run_id, name):
    return Path(mlflow.artifacts.download_artifacts(run_id=run_id, artifact_path=name))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def checked_csv(run, name):
    path = artifact(run.info.run_id, f"{name}.csv")
    if digest(path) != run.data.tags.get(f"{name}_sha256"):
        raise ValueError(f"Контрольная сумма {name}.csv не совпадает")
    return path


def policy():
    return json.loads(POLICY_PATH.read_text())


def code_hash():
    files = sorted(PACKAGE.rglob("*.py"))
    hashes = {str(p.relative_to(PACKAGE)): digest(p) for p in files}
    return hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()


def lineage():
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL
        ).strip()
        dirty = bool(
            subprocess.check_output(
                [
                    "git",
                    "status",
                    "--porcelain",
                    "--",
                    "src",
                    "dags",
                    "eval",
                    "pyproject.toml",
                    "requirements.lock",
                ]
            )
        )
    except (OSError, subprocess.CalledProcessError):
        commit, dirty = "unknown", True
    return {
        "git_commit": commit,
        "dirty": str(dirty),
        "backend_sha256": code_hash(),
        "lock_sha256": digest(LOCK),
        "python": platform.python_version(),
        "libraries": json.dumps({k: version(k) for k in ("pandas", "numpy", "cloudpickle", "mlflow-skinny")}),
        "dag_run_id": os.getenv("SERVICES_DAG_RUN", "cli"),
        "protocol": policy()["protocol"],
        "policy_sha256": digest(POLICY_PATH),
    }


def log_context():
    mlflow.log_artifact(str(POLICY_PATH))
    mlflow.log_artifact(str(LOCK))
    mlflow.log_dict({"argv": sys.argv[1:]}, "command.json")
    for path in PACKAGE.rglob("*.py"):
        mlflow.log_artifact(str(path), str(Path("source") / path.parent.relative_to(PACKAGE)))
