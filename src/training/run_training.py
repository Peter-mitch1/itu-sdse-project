from .training_helpers import print_section_header
import torch
from pathlib import Path
import numpy as np
import mlflow
from .model_training import SimpleCNN, train_cnn_model
from ..config.constants import *
from .tuning import tune_threshold
from .evaluate import evaluate_cnn_model
from .preprocessing import split_dataset, create_dataloaders, load_image_dataset
from .read_data import pull_data_from_dvc
import json
import mlflow.pyfunc
from ..config.paths import (
    artifact_dir,
    class_names_path,
    drift_baseline_stats_path,
    model_results_path,
    pytorch_model_path,
)
from .drift_baseline import compute_baseline_statistics
from .logging_wrapper import SimpleLoggingWrapper
import cloudpickle
from ..config import constants, paths
from . import logging_wrapper, model_training
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
pull_data_from_dvc()
print_section_header("CNN MODEL TRAINING")

torch.manual_seed(random_state)
np.random.seed(random_state)

# Configure MLflow to use the exact same SQLite DB & experiment as promote_and_export.py
Path(mlflow_state_dir).mkdir(parents=True, exist_ok=True)
mlflow.set_tracking_uri(mlflow_tracking_uri)
experiment = mlflow.get_experiment_by_name(experiment_name)
if experiment is None:
    mlflow.create_experiment(experiment_name, artifact_location=mlflow_artifact_location)
mlflow.set_experiment(experiment_name)

if mlflow.active_run():
    mlflow.end_run()
    print("Ended previous active MLflow run")

run = mlflow.start_run(run_name="training")

# Log parameters to MLflow
mlflow.log_param("model_architecture", "SimpleCNN")
mlflow.log_param("batch_size", batch_size)
mlflow.log_param("num_epochs", num_epochs)
mlflow.log_param("learning_rate", learning_rate)
mlflow.log_param("initial_threshold", threshold)
mlflow.log_param("num_classes", num_classes)
mlflow.log_param("image_size", "64x64")
mlflow.log_param("random_seed", random_state)

# Log model architecture details
model_params = sum(p.numel() for p in SimpleCNN().parameters())
trainable_params = sum(p.numel() for p in SimpleCNN().parameters() if p.requires_grad)
mlflow.log_param("total_parameters", model_params)
mlflow.log_param("trainable_parameters", trainable_params)



image_dataset = load_image_dataset()
train_dataset, val_dataset, test_dataset = split_dataset(image_dataset)
train_loader, val_loader, test_loader = create_dataloaders(train_dataset, val_dataset, test_dataset)


cnn_model, training_history = train_cnn_model(
    train_loader, val_loader,
    num_epochs=num_epochs,
    learning_rate=learning_rate,
    device=device,
    random_seed=random_state,
)
# Tune threshold on validation set
optimal_threshold = tune_threshold(cnn_model, val_loader, device=device)

# Evaluate on test set with optimal threshold
test_results = evaluate_cnn_model(cnn_model, test_loader, device=device, threshold=optimal_threshold)

Path(artifact_dir).mkdir(parents=True, exist_ok=True)

# Save class names & drift baseline
with open(class_names_path, "w") as f:
    json.dump({0: "good", 1: "defective"}, f, indent=2)

baseline_stats = compute_baseline_statistics(cnn_model, val_loader, threshold=optimal_threshold)
with open(drift_baseline_stats_path, "w") as f:
    json.dump(baseline_stats, f, indent=2)
mlflow.log_artifact(drift_baseline_stats_path, "drift_detection")

# Save checkpoint, results, and log pyfunc model
torch.save({
    "model_state_dict": cnn_model.state_dict(),
    "architecture": SimpleCNN.__name__,
    "input_shape": (3, 64, 64),
    "output_shape": (1,),
    "threshold": optimal_threshold,
    "num_classes": num_classes,
}, pytorch_model_path)

with open(model_results_path, "w") as results_file:
    json.dump(test_results, results_file, indent=2)

mlflow.log_param("classification_threshold", optimal_threshold)

# Force cloudpickle to serialize the code by value rather than by 'src.*' module path
for mod in (constants, paths, model_training, logging_wrapper):
    cloudpickle.register_pickle_by_value(mod)

wrapper = SimpleLoggingWrapper(model=cnn_model, threshold=optimal_threshold)
mlflow.pyfunc.log_model(
    "model_pyfunc",
    python_model=wrapper,
    artifacts={"model_path": pytorch_model_path},
)

mlflow.end_run()