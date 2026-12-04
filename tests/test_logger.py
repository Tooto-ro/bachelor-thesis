"""
tests/test_logger.py
Tests for logger.py: one JSON file per event under LOG_DIR, written by a
background thread, with a .jsonl fallback if a file write fails.
Everything goes to a temporary folder, so nothing else is needed.
"""

import json
import uuid

import pytest

import config
from logger import Logger


@pytest.fixture
def local_logger(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "LOG_DIR", str(tmp_path))
    run_id = str(uuid.uuid4())
    logger = Logger(run_id=run_id, model="gcn", dataset="dblp")
    yield logger, tmp_path / "gcn" / "dblp" / run_id
    logger.close()


def test_one_file_per_event(local_logger):
    logger, run_dir = local_logger
    logger.log("run.started", {"seed": 42})
    for epoch in range(3):
        logger.log("epoch.completed", {"epoch": epoch, "loss": 0.5})
    logger.flush()
    assert len(list(run_dir.glob("*.json"))) == 4


def test_filename_layout(local_logger):
    logger, run_dir = local_logger
    logger.log("run.started", {})
    logger.flush()
    name = next(run_dir.glob("*.json")).name
    assert name.startswith("000000_")
    assert name.endswith("_run_started.json")


def test_files_sort_in_event_order(local_logger):
    logger, run_dir = local_logger
    for i in range(12):
        logger.log("epoch.completed", {"epoch": i})
    logger.flush()
    files = sorted(run_dir.glob("*.json"))
    epochs = [json.loads(f.read_text(encoding="utf-8"))["epoch"] for f in files]
    assert epochs == list(range(12))


def test_event_content(local_logger):
    logger, run_dir = local_logger
    logger.log("run.started", {"seed": 42, "lr": 0.01})
    logger.flush()
    data = json.loads(next(run_dir.glob("*.json")).read_text(encoding="utf-8"))
    assert data["event_type"] == "run.started"
    assert data["run_id"] == logger.run_id
    assert data["model"] == "gcn" and data["dataset"] == "dblp"
    assert data["seed"] == 42
    assert "timestamp" in data


def test_flush_waits_for_all_events(local_logger):
    logger, run_dir = local_logger
    for i in range(10):
        logger.log("epoch.completed", {"epoch": i})
    logger.flush()
    assert len(list(run_dir.glob("*.json"))) == 10


def test_failed_write_falls_back_to_jsonl(local_logger, monkeypatch, tmp_path):
    logger, run_dir = local_logger

    def broken(event):
        raise OSError("disk full")
    monkeypatch.setattr(logger, "_write_file", broken)

    logger.log("run.started", {"seed": 1})
    logger.log("run.completed", {"accuracy": 0.9})
    logger.flush()

    lines = (tmp_path / f"{logger.run_id}.jsonl").read_text(encoding="utf-8").splitlines()
    assert [json.loads(l)["event_type"] for l in lines] == ["run.started",
                                                            "run.completed"]