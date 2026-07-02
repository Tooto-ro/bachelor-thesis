"""
tests/test_profiler.py
Tests for profiler.py.

Works on both CPU and GPU. On CPU, GPU-specific metrics (vram, power)
will be zero, which the tests account for. Uses a mock logger so no
MinIO connection is needed.
"""

import time

import pytest

from profiler import Profiler


class MockLogger:
    """Captures logged events without touching S3."""
    def __init__(self):
        self.events = []

    def log(self, event_type, payload=None):
        self.events.append((event_type, payload or {}))

    def flush(self):
        pass

    def close(self):
        pass


def test_returns_metrics_dict():
    logger = MockLogger()
    with Profiler(run_id="test", logger=logger, phase="training", num_epochs=10) as prof:
        time.sleep(0.3)
    assert isinstance(prof.result, dict)


def test_metrics_keys_present():
    logger = MockLogger()
    with Profiler(run_id="test", logger=logger, phase="training", num_epochs=10) as prof:
        time.sleep(0.3)

    expected = {
        "wall_time_s", "time_per_epoch_s", "peak_vram_mb",
        "avg_gpu_pct", "avg_power_w", "energy_wh",
    }
    assert expected.issubset(prof.result.keys())


def test_co2_not_computed_by_profiler():
    """co2 is a derived estimate — profiler should NOT compute it."""
    logger = MockLogger()
    with Profiler(run_id="test", logger=logger, phase="training", num_epochs=10) as prof:
        time.sleep(0.2)
    assert "co2_grams" not in prof.result


def test_wall_time_positive():
    logger = MockLogger()
    with Profiler(run_id="test", logger=logger, phase="training") as prof:
        time.sleep(0.3)
    assert prof.result["wall_time_s"] > 0.2


def test_time_per_epoch_computed():
    logger = MockLogger()
    NUM_EPOCHS = 5
    with Profiler(run_id="test", logger=logger, phase="training", num_epochs=NUM_EPOCHS) as prof:
        time.sleep(0.5)
    # time_per_epoch should be roughly wall_time / num_epochs
    expected = prof.result["wall_time_s"] / NUM_EPOCHS
    assert abs(prof.result["time_per_epoch_s"] - expected) < 0.01


def test_time_per_epoch_none_without_epochs():
    logger = MockLogger()
    with Profiler(run_id="test", logger=logger, phase="inference") as prof:
        time.sleep(0.2)
    assert prof.result["time_per_epoch_s"] is None


def test_logs_started_and_completed():
    logger = MockLogger()
    with Profiler(run_id="test", logger=logger, phase="training", num_epochs=10) as prof:
        time.sleep(0.2)

    event_types = [e[0] for e in logger.events]
    assert "training.started" in event_types
    assert "training.completed" in event_types


def test_exception_logged_as_failed():
    logger = MockLogger()
    with pytest.raises(RuntimeError):
        with Profiler(run_id="test", logger=logger, phase="training") as prof:
            time.sleep(0.1)
            raise RuntimeError("simulated failure")

    event_types = [e[0] for e in logger.events]
    assert "training.failed" in event_types
    # metrics should still be recorded despite the exception
    assert prof.result["wall_time_s"] > 0


def test_exception_propagates():
    """Profiler must NOT swallow exceptions — they should still raise."""
    logger = MockLogger()
    with pytest.raises(ValueError):
        with Profiler(run_id="test", logger=logger, phase="training"):
            raise ValueError("should propagate")


def test_works_without_logger():
    """Profiler should work even if logger is None."""
    with Profiler(run_id="test", logger=None, phase="training", num_epochs=5) as prof:
        time.sleep(0.2)
    assert prof.result["wall_time_s"] > 0


def test_metrics_non_negative():
    logger = MockLogger()
    with Profiler(run_id="test", logger=logger, phase="training", num_epochs=10) as prof:
        time.sleep(0.3)
    for key in ["wall_time_s", "peak_vram_mb", "avg_gpu_pct",
                "avg_power_w", "energy_wh"]:
        assert prof.result[key] >= 0, f"{key} should be non-negative"