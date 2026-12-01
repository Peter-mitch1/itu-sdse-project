from datetime import datetime, timedelta, timezone

import numpy as np

from src.deployment.drift import (
    check_class_distribution_drift,
    check_confidence_drift,
    detect_drift,
    filter_logs_by_time,
)


BASELINE_STATS = {
    "confidence_statistics": {"mean": 0.92, "std": 0.04, "min": 0.75, "max": 0.99},
    "class_distribution": {"class_0_count": 50, "class_1_count": 50, "total": 100},
}


def test_filter_logs_by_time():
    now = datetime.now(timezone.utc)
    logs = [
        {"timestamp": (now - timedelta(days=1)).isoformat(), "prediction": 1, "confidence": 0.9},
        {"timestamp": (now - timedelta(days=10)).isoformat(), "prediction": 0, "confidence": 0.8},
    ]
    recent = filter_logs_by_time(logs, days=7)
    assert len(recent) == 1
    assert recent[0]["prediction"] == 1


def test_detect_drift_empty_logs():
    result = detect_drift([], days=7, baseline_stats=BASELINE_STATS)
    assert result["overall_drift_detected"] is False
    assert result["num_samples"] == 0
    assert result["error"] == "No logs found"


def test_no_drift_when_distribution_matches():
    np.random.seed(42)
    now = datetime.now(timezone.utc).isoformat()
    logs = [
        {
            "timestamp": now,
            "prediction": i % 2,
            "confidence": float(np.clip(np.random.normal(0.92, 0.03), 0.0, 1.0)),
        }
        for i in range(60)
    ]
    result = detect_drift(logs, days=7, baseline_stats=BASELINE_STATS)
    assert result["num_samples"] == 60
    assert result["overall_drift_detected"] is False


def test_drift_detected_on_confidence_drop():
    np.random.seed(42)
    conf_res = check_confidence_drift([0.55] * 40, BASELINE_STATS)
    assert conf_res["drift_detected"] is True
    assert conf_res["mean_diff"] > 0.1


def test_drift_detected_on_class_skew():
    np.random.seed(42)
    class_res = check_class_distribution_drift([1] * 80, BASELINE_STATS)
    assert class_res["drift_detected"] is True