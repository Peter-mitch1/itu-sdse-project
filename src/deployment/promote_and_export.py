import json
import shutil
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from pprint import pprint

import mlflow
from mlflow.entities.model_registry.model_version_status import ModelVersionStatus
from mlflow.tracking import MlflowClient

from src.config.constants import (
    experiment_name,
    mlflow_artifact_location,
    mlflow_tracking_uri,
    model_name,
)
from src.config.paths import mlflow_state_dir

ARTIFACT_PATH = "model_pyfunc"
EXPORT_DIR = Path("models/model")


def setup_mlflow() -> MlflowClient:
    """Configure local SQLite MLflow tracking and ensure the experiment exists."""
    Path(mlflow_state_dir).mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(mlflow_tracking_uri)
    experiment = mlflow.get_experiment_by_name(experiment_name)
    if experiment is None:
        mlflow.create_experiment(experiment_name, artifact_location=mlflow_artifact_location)
    mlflow.set_experiment(experiment_name)
    return MlflowClient()


def wait_until_ready(client: MlflowClient, version: str, max_attempts: int = 10) -> bool:
    """Wait until the registered model version reaches READY status."""
    for attempt in range(max_attempts):
        try:
            details = client.get_model_version(name=model_name, version=version)
            status = ModelVersionStatus.from_string(details.status)
            if status == ModelVersionStatus.READY:
                print(f"Model {model_name} version {version} is READY")
                return True
        except Exception as exc:
            print(f"Error checking model status (attempt {attempt + 1}/{max_attempts}): {exc}")
        time.sleep(1)
    print(f"Model {model_name} version {version} did not become READY after {max_attempts} attempts")
    return False


def wait_for_stage(client: MlflowClient, version: str, stage: str, max_attempts: int = 20) -> bool:
    """Wait until the model version transitions to the target stage."""
    for _ in range(max_attempts):
        details = dict(client.get_model_version(name=model_name, version=version))
        if details["current_stage"] == stage:
            print(f"Transition completed to {stage}")
            return True
        time.sleep(1)
    return False


def get_best_training_run():
    """Fetch the finished run with the highest test F1-score."""
    experiment = mlflow.get_experiment_by_name(experiment_name)
    if experiment is None:
        raise ValueError(f"Experiment '{experiment_name}' not found.")

    runs = mlflow.search_runs(
        experiment_ids=[experiment.experiment_id],
        filter_string="attributes.status = 'FINISHED'",
        order_by=["metrics.test_f1_score DESC"],
        max_results=1,
    )
    if runs.empty:
        raise RuntimeError(f"No finished runs found in experiment '{experiment_name}'.")
    return runs.iloc[0]


def get_production_model(client: MlflowClient) -> tuple[str | None, str | None, str | None]:
    """Return (model_uri, version, run_id) of the current Production model, or (None, None, None)."""
    try:
        mv = client.get_model_version_by_alias(name=model_name, alias="Production")
        if mv:
            return f"models:/{model_name}@Production", str(mv.version), mv.run_id
    except Exception:
        pass

    for mv in client.search_model_versions(f"name='{model_name}'"):
        if dict(mv).get("current_stage") == "Production":
            return f"models:/{model_name}/{mv.version}", str(mv.version), mv.run_id

    return None, None, None


def register_and_promote(client: MlflowClient, candidate_run) -> str:
    """Register candidate run to Staging, compare against Production, and promote if better."""
    run_id = candidate_run["run_id"]
    train_score = float(
        candidate_run.get("metrics.test_f1_score")
        or candidate_run.get("metrics.f1_score")
        or 0.0
    )

    # 1. Register the candidate run (or reuse existing version for this run)
    existing = [
        mv for mv in client.search_model_versions(f"name='{model_name}'") if mv.run_id == run_id
    ]
    if existing:
        version = str(existing[0].version)
    else:
        model_details = mlflow.register_model(
            model_uri=f"runs:/{run_id}/{ARTIFACT_PATH}", name=model_name
        )
        version = str(model_details.version)
        if not wait_until_ready(client, version):
            sys.exit(1)

    # 2. Always transition candidate through Staging first
    details = dict(client.get_model_version(name=model_name, version=version))
    if details["current_stage"] != "Staging" and details["current_stage"] != "Production":
        client.transition_model_version_stage(
            name=model_name,
            version=version,
            stage="Staging",
            archive_existing_versions=True,
        )
        wait_for_stage(client, version, "Staging")

    client.set_model_version_tag(model_name, version, "deployed_to", "staging")
    client.set_model_version_tag(model_name, version, "task", "classification")
    client.set_registered_model_alias(name=model_name, alias="best", version=version)

    # 3. Compare against existing Production model
    prod_uri, prod_version, prod_run_id = get_production_model(client)
    promote_to_prod = False

    if prod_uri is not None:
        prod_run = mlflow.get_run(prod_run_id)
        prod_score = float(
            prod_run.data.metrics.get("test_f1_score")
            or prod_run.data.metrics.get("f1_score")
            or 0.0
        )
        print(f"Comparing models -> Candidate (v{version}): {train_score:.4f} vs Production (v{prod_version}): {prod_score:.4f}")
        if train_score > prod_score:
            print("Candidate model outperforms Production. Promoting to Production...")
            promote_to_prod = True
        else:
            print("Current Production model is better or equal. Keeping existing Production model.")
            return str(prod_version)
    else:
        print("No model in Production yet. Promoting candidate to Production...")
        promote_to_prod = True

    if promote_to_prod:
        client.transition_model_version_stage(
            name=model_name,
            version=version,
            stage="Production",
            archive_existing_versions=True,
        )
        wait_for_stage(client, version, "Production")
        client.set_registered_model_alias(name=model_name, alias="Production", version=version)
        client.set_model_version_tag(model_name, version, "deployed_to", "production")
        print(f"{model_name} version {version} is now in Production.")

    return version


def resolve_export_source(client: MlflowClient) -> tuple[str, str]:
    """Resolve the artifact URI and version string of the model to export."""
    try:
        mv = client.get_model_version_by_alias(name=model_name, alias="Production")
        source = getattr(mv, "source", None) or mv.storage_location
        return source, str(mv.version)
    except Exception:
        pass

    versions = client.search_model_versions(f"name='{model_name}'")
    if versions:
        mv = max(versions, key=lambda v: int(v.version))
        source = getattr(mv, "source", None) or mv.storage_location
        return source, str(mv.version)

    best_run = get_best_training_run()
    return f"runs:/{best_run['run_id']}/{ARTIFACT_PATH}", "unregistered"


def export_model(client: MlflowClient, export_dir: Path = EXPORT_DIR) -> Path:
    """Download the Production pyfunc model directory and bake version.json for serving."""
    source_uri, version_str = resolve_export_source(client)
    export_dir.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(dir=export_dir.parent) as tmp:
        downloaded = mlflow.artifacts.download_artifacts(artifact_uri=source_uri, dst_path=tmp)
        if export_dir.exists():
            shutil.rmtree(export_dir)
        shutil.move(str(downloaded), export_dir)

    trained_at = None
    try:
        prod_mv = client.get_model_version_by_alias(name=model_name, alias="Production")
        start_ms = client.get_run(prod_mv.run_id).info.start_time
        trained_at = datetime.fromtimestamp(start_ms / 1000, tz=timezone.utc).isoformat()
    except Exception:
        pass

    version_info = {"model_version": version_str, "trained_at": trained_at}
    (export_dir / "version.json").write_text(json.dumps(version_info, indent=2))
    print(f"Exported servable model to {export_dir.resolve()}")
    print("Version metadata:", version_info)
    return export_dir


def main():
    client = setup_mlflow()
    best_run = get_best_training_run()
    active_prod_version = register_and_promote(client, best_run)
    export_model(client, EXPORT_DIR)

    optimal_threshold = float(best_run.get("params.optimal_threshold", 0.0))
    test_f1 = float(best_run.get("metrics.test_f1_score", 0.0))
    mv_details = dict(client.get_model_version(name=model_name, version=active_prod_version))

    print("\n" + "=" * 50)
    print("MODEL REGISTRATION & EXPORT COMPLETE")
    print("=" * 50)
    print(f"  Candidate Run ID: {best_run['run_id']}")
    print(f"  Optimal threshold: {optimal_threshold:.4f}")
    print(f"  Candidate Test F1-score: {test_f1:.4f}")
    print(f"  Active Production Model: {model_name} version {active_prod_version}")
    pprint(mv_details)


if __name__ == "__main__":
    main()