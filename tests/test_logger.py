"""
tests/test_logger.py
Tests for logger.py.

S3 tests require a running MinIO (or S3) and clean up the objects they
create. Local-backend tests write to a temporary folder and need nothing.
"""

import uuid
import json
import os

import boto3
import pytest

import config
from logger import Logger


@pytest.fixture
def s3_client():
    return boto3.client(
        "s3",
        endpoint_url          = config.S3_ENDPOINT_URL,
        aws_access_key_id     = os.getenv("AWS_ACCESS_KEY_ID"),
        aws_secret_access_key = os.getenv("AWS_SECRET_ACCESS_KEY"),
        region_name           = config.AWS_REGION,
    )


@pytest.fixture
def logger_and_cleanup(s3_client, monkeypatch):
    """Create an S3 logger with a unique run_id, clean up its objects after."""
    monkeypatch.setattr(config, "LOG_BACKEND", "s3")
    run_id = str(uuid.uuid4())
    model, dataset = "gcn", "dblp"
    logger = Logger(run_id=run_id, model=model, dataset=dataset)

    yield logger, run_id, model, dataset

    # teardown — delete all objects under this run's prefix
    logger.close()
    prefix = f"logs/{model}/{dataset}/{run_id}/"
    resp   = s3_client.list_objects_v2(Bucket=config.S3_BUCKET, Prefix=prefix)
    objects = resp.get("Contents", [])
    if objects:
        s3_client.delete_objects(
            Bucket=config.S3_BUCKET,
            Delete={"Objects": [{"Key": o["Key"]} for o in objects]},
        )


def _list_objects(s3_client, model, dataset, run_id):
    prefix = f"logs/{model}/{dataset}/{run_id}/"
    resp   = s3_client.list_objects_v2(Bucket=config.S3_BUCKET, Prefix=prefix)
    return resp.get("Contents", [])


def test_single_event_lands_in_s3(s3_client, logger_and_cleanup):
    logger, run_id, model, dataset = logger_and_cleanup
    logger.log("run.started", {"model": model, "dataset": dataset, "seed": 42})
    logger.flush()

    objects = _list_objects(s3_client, model, dataset, run_id)
    assert len(objects) == 1


def test_multiple_events(s3_client, logger_and_cleanup):
    logger, run_id, model, dataset = logger_and_cleanup
    logger.log("run.started", {"model": model, "dataset": dataset})
    for epoch in range(1, 6):
        logger.log("epoch.completed", {"epoch": epoch, "loss": 0.5})
    logger.log("run.completed", {"accuracy": 0.9})
    logger.flush()

    objects = _list_objects(s3_client, model, dataset, run_id)
    assert len(objects) == 7   # 1 started + 5 epochs + 1 completed


def test_event_content_is_valid_json(s3_client, logger_and_cleanup):
    logger, run_id, model, dataset = logger_and_cleanup
    logger.log("run.started", {"seed": 42, "lr": 0.01})
    logger.flush()

    objects = _list_objects(s3_client, model, dataset, run_id)
    assert len(objects) >= 1

    # fetch and parse the object
    obj  = s3_client.get_object(Bucket=config.S3_BUCKET, Key=objects[0]["Key"])
    body = obj["Body"].read().decode("utf-8")
    data = json.loads(body)

    assert data["event_type"] == "run.started"
    assert data["run_id"] == run_id
    assert data["seed"] == 42
    assert "timestamp" in data


def test_flush_blocks_until_written(s3_client, logger_and_cleanup):
    logger, run_id, model, dataset = logger_and_cleanup
    for i in range(10):
        logger.log("epoch.completed", {"epoch": i})
    logger.flush()

    # after flush, all 10 must be present immediately
    objects = _list_objects(s3_client, model, dataset, run_id)
    assert len(objects) == 10


def test_key_structure(s3_client, logger_and_cleanup):
    logger, run_id, model, dataset = logger_and_cleanup
    logger.log("run.started", {})
    logger.flush()

    objects = _list_objects(s3_client, model, dataset, run_id)
    key = objects[0]["Key"]
    assert key.startswith(f"logs/{model}/{dataset}/{run_id}/")
    assert key.endswith(".json")
    assert "run_started" in key

# ── local backend (the cluster path) ───────────────────────────────────────────

@pytest.fixture
def local_logger(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "LOG_BACKEND", "local")
    monkeypatch.setattr(config, "LOG_DIR", str(tmp_path))
    run_id = str(uuid.uuid4())
    logger = Logger(run_id=run_id, model="gcn", dataset="dblp")
    yield logger, tmp_path / "gcn" / "dblp" / run_id
    logger.close()


def test_local_one_file_per_event(local_logger):
    logger, run_dir = local_logger
    logger.log("run.started", {"seed": 42})
    for epoch in range(3):
        logger.log("epoch.completed", {"epoch": epoch, "loss": 0.5})
    logger.flush()
    assert len(list(run_dir.glob("*.json"))) == 4


def test_local_same_layout_as_s3_keys(local_logger):
    logger, run_dir = local_logger
    logger.log("run.started", {})
    logger.flush()
    name = next(run_dir.glob("*.json")).name
    assert name.startswith("000000_")
    assert name.endswith("_run_started.json")


def test_local_event_content(local_logger):
    logger, run_dir = local_logger
    logger.log("run.started", {"seed": 42, "lr": 0.01})
    logger.flush()
    data = json.loads(next(run_dir.glob("*.json")).read_text(encoding="utf-8"))
    assert data["event_type"] == "run.started"
    assert data["seed"] == 42
    assert "timestamp" in data


def test_local_backend_needs_no_s3(monkeypatch, tmp_path):
    """Local backend must not create an S3 client at all."""
    monkeypatch.setattr(config, "LOG_BACKEND", "local")
    monkeypatch.setattr(config, "LOG_DIR", str(tmp_path))
    logger = Logger(run_id="x", model="gcn", dataset="dblp")
    assert not hasattr(logger, "_s3")
    logger.close()