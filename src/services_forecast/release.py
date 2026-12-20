"""Публикация проверенной модели и переносимый комплект для одного процесса API."""

import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import mlflow
import pandas as pd

from .candidate import predict
from .quality import validate
from .replay import verify_replay
from .tracking import artifact, checked_csv, digest, finished_run

REGISTRY_NAME = "services-market"
RELEASES = Path("outputs/releases")


def checksums(directory):
    """Вернуть SHA-256 каждого файла выпуска по его относительному пути."""
    result = {}
    for path in sorted(directory.rglob("*")):
        if not path.is_file():
            continue
        if "__pycache__" in path.parts:
            continue
        # Сам манифест проверяем отдельно по хешу из MLflow.
        if path == directory / "manifest.json":
            continue

        relative_path = path.relative_to(directory).as_posix()
        result[relative_path] = digest(path)

    return result


def write_manifest(bundle, run, version, gate):
    run_id = run.info.run_id
    tags = run.data.tags
    card = json.loads(artifact(run_id, "candidate/candidate.json").read_text())
    manifest = {
        "release_id": run_id,
        "release_date": tags["release_date"],
        "registry_name": REGISTRY_NAME,
        "model_version": version,
        "candidate": tags["candidate"],
        "candidate_version": tags["candidate_version"],
        "features_version": tags["features_version"],
        "cutoff": run.data.params["cutoff"],
        "drivers": card["drivers"],
        "eval_id": tags["eval_id"],
        "gate": gate,
        "dag_run_id": tags["dag_run_id"],
        "git_commit": tags["git_commit"],
        "dirty": tags["dirty"],
        "backend_sha256": tags["backend_sha256"],
        "lock_sha256": tags["lock_sha256"],
        "data_sha256": tags["data_sha256"],
        "eval_sha256": tags["eval_sha256"],
        "sha256": checksums(bundle),
    }
    path = bundle / "manifest.json"
    path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True))
    return path


def load_bundle(directory):
    meta = json.loads((directory / "manifest.json").read_text())
    if meta["sha256"] != checksums(directory):
        raise ValueError("Комплект выпуска повреждён")
    model = mlflow.pyfunc.load_model(str(directory / "model"))
    scenario = pd.read_csv(directory / "scenario.csv", float_precision="round_trip")
    published = pd.read_csv(directory / "forecast.csv", float_precision="round_trip")
    pd.testing.assert_frame_equal(predict(model, scenario), published, check_dtype=False, check_exact=True)
    return meta, model, scenario


def verify_bundle(directory, run_id):
    run = finished_run(run_id, "release")
    if digest(directory / "manifest.json") != run.data.tags["manifest_sha256"]:
        raise ValueError("Манифест выпуска повреждён")
    meta, model, scenario = load_bundle(directory)
    registered = mlflow.MlflowClient().get_model_version(REGISTRY_NAME, meta["model_version"])
    if (
        meta["release_id"] != run_id
        or registered.run_id != run_id
        or run.data.tags["model_version"] != meta["model_version"]
    ):
        raise ValueError("Нет соответствия между выпуском, комплектом и Registry")
    return meta, model, scenario


def publish(run_id, monthly, root=RELEASES):
    destination = root / run_id
    if mlflow.get_run(run_id).data.tags.get("stage") == "release":
        verify_bundle(destination, run_id)
        return run_id
    run = finished_run(run_id, "refit")
    tags = run.data.tags
    gate = validate(tags["eval_id"], monthly)
    selected = finished_run(tags["eval_id"], "eval")
    for key in (
        "candidate",
        "candidate_version",
        "features_version",
        "backend_sha256",
        "data_sha256",
        "eval_sha256",
        "baseline_id",
        "policy_sha256",
        "lock_sha256",
    ):
        if tags[key] != selected.data.tags[key]:
            raise ValueError(f"{key}: выпуск не соответствует оценке")
    if digest(artifact(run_id, "monthly.csv")) != tags["data_sha256"]:
        raise ValueError("Срез переобучения повреждён")
    checked_csv(run, "training")
    tables = [checked_csv(run, key) for key in ("scenario", "forecast", "annual")]
    verify_replay(run_id)
    client = mlflow.MlflowClient()
    root.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=root) as tmp:
        bundle = Path(tmp) / "bundle"
        bundle.mkdir()
        shutil.copytree(artifact(run_id, "model"), bundle / "model")
        for table in tables:
            shutil.copyfile(table, bundle / table.name)
        if "model_version" in tags:
            version = tags["model_version"]
        else:
            registered = mlflow.register_model(
                f"runs:/{run_id}/model",
                REGISTRY_NAME,
                tags={"eval_id": tags["eval_id"], "release_id": run_id},
            )
            version = str(registered.version)
            client.set_tag(run_id, "model_version", version)

        manifest_path = write_manifest(bundle, run, version, gate)
        load_bundle(bundle)
        manifest_hash = digest(manifest_path)
        client.log_artifact(run_id, str(manifest_path))
        client.set_tag(run_id, "manifest_sha256", manifest_hash)

        if destination.exists():
            if digest(destination / "manifest.json") != manifest_hash:
                raise ValueError("Существующий комплект не совпадает с выпуском")
            load_bundle(destination)
        else:
            bundle.rename(destination)
        client.set_tag(run_id, "stage", "release")
    verify_bundle(destination, run_id)
    return run_id
