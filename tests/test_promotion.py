import json
from pathlib import Path

import mlflow
import mlflow.pyfunc
import pandas as pd
from mlflow.tracking import MlflowClient

from src.deployment import promote_and_export


class DummyVialModel(mlflow.pyfunc.PythonModel):
    def predict(self, context, model_input):
        return [0] * len(model_input)


def _log_dummy_run(experiment_id: str, test_f1: float) -> str:
    with mlflow.start_run(experiment_id=experiment_id) as run:
        mlflow.log_metric("test_f1_score", test_f1)
        mlflow.log_param("optimal_threshold", 0.5)
        mlflow.pyfunc.log_model(
            artifact_path="model_pyfunc",
            python_model=DummyVialModel(),
            input_example=pd.DataFrame({"instances": ["dGVzdA=="]}),
        )
        return run.info.run_id


def test_register_promote_and_export(tmp_path, monkeypatch):
    tracking_uri = f"sqlite:///{tmp_path}/mlflow.db"
    artifact_loc = str(tmp_path / "mlruns")
    export_dir = tmp_path / "models" / "model"

    monkeypatch.setattr(promote_and_export, "mlflow_tracking_uri", tracking_uri)
    monkeypatch.setattr(promote_and_export, "mlflow_artifact_location", artifact_loc)
    monkeypatch.setattr(promote_and_export, "mlflow_state_dir", str(tmp_path))
    monkeypatch.setattr(promote_and_export, "experiment_name", "test_vial_exp")
    monkeypatch.setattr(promote_and_export, "model_name", "test_cnn_model")

    mlflow.set_tracking_uri(tracking_uri)
    exp_id = mlflow.create_experiment("test_vial_exp", artifact_location=artifact_loc)
    client = MlflowClient(tracking_uri=tracking_uri)

    # 1. First run (F1 = 0.80) should become Production v1
    _log_dummy_run(exp_id, test_f1=0.80)
    run_1 = promote_and_export.get_best_training_run()
    v1 = promote_and_export.register_and_promote(client, run_1)
    assert v1 == "1"

    # 2. Second run (F1 = 0.91) should outperform v1 and become Production v2
    _log_dummy_run(exp_id, test_f1=0.91)
    run_2 = promote_and_export.get_best_training_run()
    v2 = promote_and_export.register_and_promote(client, run_2)
    assert v2 == "2"

    # 3. Third run (F1 = 0.91) should keep the v2 model since they are equal in performance
    _log_dummy_run(exp_id, test_f1=0.91)
    run_3 = promote_and_export.get_best_training_run()
    v3 = promote_and_export.register_and_promote(client, run_3)
    assert v3 == "2"

    # 4. Fourth run (F1 = 0.87) is worse than the existing model, so again we keep the model we have
    worse_run_id = _log_dummy_run(exp_id, test_f1=0.87)
    worse_run = mlflow.search_runs(
        experiment_ids=[exp_id],
        filter_string=f"attributes.run_id = '{worse_run_id}'",
    ).iloc[0]
    v4 = promote_and_export.register_and_promote(client, worse_run)
    assert v4 == "2"
    
    # 5. Export should create models/model/ with MLmodel and version.json
    out_path = promote_and_export.export_model(client, export_dir=export_dir)
    assert (out_path / "MLmodel").exists()
    version_data = json.loads((out_path / "version.json").read_text())
    assert version_data["model_version"] == "2"
    assert version_data["trained_at"] is not None