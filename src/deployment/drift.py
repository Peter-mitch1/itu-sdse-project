import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
from scipy.stats import ks_2samp

from src.config.paths import drift_baseline_stats_path, inference_log_path

DRIFT_DEFAULT_DAYS = 7
DRIFT_KS_PVALUE_THRESHOLD = 0.05


def load_inference_logs(log_path: str | Path = inference_log_path) -> list[dict]:
    path = Path(log_path)
    if not path.exists():
        return []
    try:
        logs = json.loads(path.read_text())
        return logs if isinstance(logs, list) else []
    except Exception:
        return []


def filter_logs_by_time(logs: list[dict], days: int = DRIFT_DEFAULT_DAYS) -> list[dict]:
    if not logs:
        return []
    cutoff = datetime.now(timezone.utc) - timedelta(days=days)
    filtered = []
    for log in logs:
        ts_str = log.get("timestamp", "")
        if not ts_str:
            filtered.append(log)
            continue
        try:
            ts = datetime.fromisoformat(ts_str)
            if ts >= cutoff:
                filtered.append(log)
        except (ValueError, TypeError):
            filtered.append(log)
    return filtered


def load_baseline_stats(stats_path: str | Path = drift_baseline_stats_path) -> dict | None:
    path = Path(stats_path)
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text())
    except Exception:
        return None


def calculate_confidence_metrics(confidences: list[float]) -> dict[str, float]:
    arr = np.array(confidences, dtype=float)
    if len(arr) == 0:
        return {"mean": 0.0, "std": 0.0, "min": 0.0, "max": 0.0}
    return {
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr)),
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
    }


def check_confidence_drift(current_confidences: list[float], baseline_stats: dict) -> dict:
    if not baseline_stats or "confidence_statistics" not in baseline_stats:
        return {
            "ks_statistic": 0.0,
            "ks_pvalue": 1.0,
            "drift_detected": False,
            "threshold_ks": DRIFT_KS_PVALUE_THRESHOLD,
        }

    arr = np.array(current_confidences, dtype=float)
    if len(arr) < 2:
        return {
            "ks_statistic": 0.0,
            "ks_pvalue": 1.0,
            "drift_detected": False,
            "threshold_ks": DRIFT_KS_PVALUE_THRESHOLD,
        }

    baseline = baseline_stats["confidence_statistics"]
    baseline_mean = baseline["mean"]
    baseline_std = baseline["std"]
    current_mean = float(np.mean(arr))

    baseline_samples = np.random.normal(baseline_mean, baseline_std, size=len(arr))
    ks_statistic, ks_pvalue = ks_2samp(baseline_samples, arr)

    mean_diff = abs(current_mean - baseline_mean)
    drift_detected = bool((ks_pvalue < DRIFT_KS_PVALUE_THRESHOLD) or (mean_diff > 0.1))

    return {
        "ks_statistic": float(ks_statistic),
        "ks_pvalue": float(ks_pvalue),
        "mean_diff": mean_diff,
        "current_mean": current_mean,
        "baseline_mean": baseline_mean,
        "drift_detected": drift_detected,
        "threshold_ks": DRIFT_KS_PVALUE_THRESHOLD,
        "threshold_mean": 0.1,
    }


def check_class_distribution_drift(predictions: list[int], baseline_stats: dict) -> dict:
    if not baseline_stats or "class_distribution" not in baseline_stats or len(predictions) == 0:
        return {
            "ks_statistic": 0.0,
            "ks_pvalue": 1.0,
            "drift_detected": False,
            "threshold_ks": DRIFT_KS_PVALUE_THRESHOLD,
        }

    baseline = baseline_stats["class_distribution"]
    baseline_total = baseline["total"]
    baseline_probs = np.array(
        [baseline["class_0_count"] / baseline_total, baseline["class_1_count"] / baseline_total]
    )
    baseline_samples = np.random.choice([0, 1], size=baseline_total, p=baseline_probs)
    ks_statistic, ks_pvalue = ks_2samp(baseline_samples, predictions)

    return {
        "ks_statistic": float(ks_statistic),
        "ks_pvalue": float(ks_pvalue),
        "drift_detected": bool(ks_pvalue < DRIFT_KS_PVALUE_THRESHOLD),
        "threshold_ks": DRIFT_KS_PVALUE_THRESHOLD,
    }


def detect_drift(
    logs: list[dict],
    days: int = DRIFT_DEFAULT_DAYS,
    baseline_stats: dict | None = None,
) -> dict:
    filtered_logs = filter_logs_by_time(logs, days=days)
    if not filtered_logs:
        return {
            "overall_drift_detected": False,
            "num_samples": 0,
            "confidence_drift": None,
            "class_distribution_drift": None,
            "error": "No logs found",
        }

    confidences = [float(l["confidence"]) for l in filtered_logs if l.get("confidence") is not None]
    predictions = [int(l["prediction"]) for l in filtered_logs if l.get("prediction") is not None]

    conf_res = check_confidence_drift(confidences, baseline_stats or {})
    class_res = check_class_distribution_drift(predictions, baseline_stats or {})

    return {
        "overall_drift_detected": bool(
            conf_res.get("drift_detected", False) or class_res.get("drift_detected", False)
        ),
        "num_samples": len(filtered_logs),
        "confidence_drift": conf_res,
        "class_distribution_drift": class_res,
        "confidence_stats": calculate_confidence_metrics(confidences),
        "class_distribution": {
            "class_0_count": predictions.count(0),
            "class_1_count": predictions.count(1),
            "total": len(predictions),
        },
    }