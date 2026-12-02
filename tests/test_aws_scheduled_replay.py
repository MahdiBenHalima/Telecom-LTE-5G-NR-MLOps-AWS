
import sqlite3
from types import SimpleNamespace

import pandas as pd
import pytest

from src.streaming import aws_scheduled_replay as replay


def prepare_environment(tmp_path):
    csv_path = tmp_path / "simulation.csv"
    state_db = tmp_path / "replay_state.db"
    kpi_db = tmp_path / "kpi.db"
    monitoring_db = tmp_path / "monitoring.db"

    rows = []

    for timestamp in [
        "2025-04-26T10:00:00Z",
        "2025-04-26T10:15:00Z",
    ]:
        for technology in ["LTE", "NR"]:
            rows.append({
                "technology": technology,
                "base_station": "Site 16",
                "sector": "2",
                "timestamp": timestamp,
                "rb_utilization": 35.0,
                "rrc_users": 20.0,
            })

    pd.DataFrame(rows).to_csv(
        csv_path, index=False
    )

    with sqlite3.connect(kpi_db) as conn:
        conn.execute("""
            CREATE TABLE kpi_history (
                technology TEXT,
                base_station TEXT,
                sector TEXT,
                timestamp TEXT,
                rb_utilization REAL,
                rrc_users REAL,
                PRIMARY KEY (
                    technology,
                    base_station,
                    sector,
                    timestamp
                )
            )
        """)

    with sqlite3.connect(
        monitoring_db
    ) as conn:
        conn.execute("""
            CREATE TABLE predictions (
                id INTEGER PRIMARY KEY,
                technology TEXT,
                base_station TEXT,
                sector TEXT,
                timestamp TEXT,
                prediction_timestamp TEXT,
                model_version TEXT,
                UNIQUE (
                    technology,
                    base_station,
                    sector,
                    prediction_timestamp,
                    model_version
                )
            )
        """)

    args = SimpleNamespace(
        csv=str(csv_path),
        state_db=str(state_db),
        kpi_db=str(kpi_db),
        monitoring_db=str(monitoring_db),
        model_version="v1",
        api_url="http://127.0.0.1:8000",
    )

    return args


def test_scheduled_replay_progress(
    tmp_path, monkeypatch
):
    args = prepare_environment(tmp_path)
    requests = []

    def fake_post(api_url, endpoint, payload):
        requests.append(
            (endpoint, payload.copy())
        )

        return 200, {
            "status": "ok",
            "predicted_rb_utilization": 36.5,
        }

    monkeypatch.setattr(
        replay, "post", fake_post
    )

    assert replay.run(args) == 0
    assert len(requests) == 4

    assert replay.run(args) == 0
    assert len(requests) == 8

    assert replay.run(args) == 0
    assert len(requests) == 8

    with sqlite3.connect(
        args.state_db
    ) as conn:
        completed = conn.execute("""
            SELECT COUNT(*)
            FROM replay_progress
            WHERE actual_sent = 1
              AND prediction_sent = 1
        """).fetchone()[0]

    assert completed == 4


def test_reconcile_existing_data(
    tmp_path, monkeypatch
):
    args = prepare_environment(tmp_path)

    timestamp = replay.normalize_timestamp(
        "2025-04-26T10:00:00Z"
    )

    with sqlite3.connect(
        args.kpi_db
    ) as conn:
        conn.execute("""
            INSERT INTO kpi_history
            VALUES (?, ?, ?, ?, ?, ?)
        """, (
            "LTE",
            "Site 16",
            "2",
            timestamp,
            35.0,
            20.0,
        ))

    with sqlite3.connect(
        args.monitoring_db
    ) as conn:
        conn.execute("""
            INSERT INTO predictions (
                technology,
                base_station,
                sector,
                timestamp,
                prediction_timestamp,
                model_version
            )
            VALUES (?, ?, ?, ?, ?, ?)
        """, (
            "LTE",
            "Site 16",
            "2",
            timestamp,
            replay.normalize_timestamp(
                "2025-04-26T10:15:00Z"
            ),
            "v1",
        ))

    requests = []

    def fake_post(api_url, endpoint, payload):
        requests.append(
            (endpoint, payload.copy())
        )
        return 200, {"status": "ok"}

    monkeypatch.setattr(
        replay, "post", fake_post
    )

    assert replay.run(args) == 0

    # Existing LTE observation and prediction
    # must not be sent again.
    assert len(requests) == 2
    assert all(
        payload["technology"] == "NR"
        for _, payload in requests
    )


def test_retry_after_prediction_failure(
    tmp_path, monkeypatch
):
    args = prepare_environment(tmp_path)

    calls = []
    failed_once = False

    def fake_post(api_url, endpoint, payload):
        nonlocal failed_once

        calls.append(endpoint)

        if (
            endpoint == "/predict/raw"
            and not failed_once
        ):
            failed_once = True
            return 500, {"error": "temporary"}

        return 200, {"status": "ok"}

    monkeypatch.setattr(
        replay, "post", fake_post
    )

    assert replay.run(args) == 1

    actual_calls_before = calls.count(
        "/actuals"
    )

    assert replay.run(args) == 0

    # Successful actuals should not be resent.
    assert calls.count(
        "/actuals"
    ) == actual_calls_before

    with sqlite3.connect(
        args.state_db
    ) as conn:
        completed = conn.execute("""
            SELECT COUNT(*)
            FROM replay_progress
            WHERE actual_sent = 1
              AND prediction_sent = 1
        """).fetchone()[0]

    assert completed == 2


def test_worker_lock(tmp_path):
    state_db = tmp_path / "state.db"

    with replay.worker_lock(state_db):
        with pytest.raises(RuntimeError):
            with replay.worker_lock(state_db):
                pass


def test_timestamp_normalization():
    assert replay.normalize_timestamp(
        "2025-04-26T10:00:00Z"
    ) == "2025-04-26T10:00:00.000000Z"

    assert replay.normalize_timestamp(
        "2025-04-26T12:00:00+02:00"
    ) == "2025-04-26T10:00:00.000000Z"
