
import os
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import src.api.main as api_main

from src.prediction_store import initialize_database
from src.kpi_store import initialize_kpi_database


@pytest.fixture
def client(tmp_path, monkeypatch):
    """
    Utiliser des bases temporaires pour ne pas toucher
    aux bases de notre simulation LTE/NR.
    """
    monitoring_db = tmp_path / "monitoring_test.db"
    kpi_db = tmp_path / "kpi_test.db"

    initialize_database(db_path=monitoring_db)
    initialize_kpi_database(db_path=kpi_db)

    monkeypatch.setattr(
        api_main, "API_DB", monitoring_db
    )

    monkeypatch.setattr(
        api_main, "RAW_KPI_DB", kpi_db
    )

    with TestClient(api_main.app) as test_client:
        yield test_client


def test_root(client):
    response = client.get("/")

    assert response.status_code == 200

    data = response.json()

    assert data["status"] == "running"
    assert "LTE" in data["technologies"]
    assert "NR" in data["technologies"]


def test_health(client):
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_lte_without_rrc_users(client):
    payload = {
        "technology": "LTE",
        "base_station": "Site Test",
        "sector": "1",
        "timestamp": "2025-04-26T10:00:00Z",
        "rb_utilization": 65.0,
    }

    response = client.post(
        "/predict/raw",
        json=payload,
    )

    assert response.status_code == 422
    assert "rrc_users" in str(response.json())


def test_invalid_rb_utilization(client):
    payload = {
        "technology": "LTE",
        "base_station": "Site Test",
        "sector": "1",
        "timestamp": "2025-04-26T10:00:00Z",
        "rb_utilization": 120.0,
        "rrc_users": 50.0,
    }

    response = client.post(
        "/predict/raw",
        json=payload,
    )

    assert response.status_code == 422


def test_invalid_technology(client):
    payload = {
        "technology": "3G",
        "base_station": "Site Test",
        "sector": "1",
        "timestamp": "2025-04-26T10:00:00Z",
        "rb_utilization": 50.0,
    }

    response = client.post(
        "/predict/raw",
        json=payload,
    )

    assert response.status_code == 422


def test_actuals_without_matching_prediction(client):
    payload = {
        "technology": "LTE",
        "base_station": "Site Test",
        "sector": "1",
        "timestamp": "2025-04-26T10:15:00Z",
        "rb_utilization": 70.0,
    }

    response = client.post(
        "/actuals",
        json=payload,
    )

    assert response.status_code == 200

    data = response.json()

    assert data["updated_predictions"] == 0
    assert data["status"] == "no_matching_prediction"


def test_monitoring(client):
    response = client.get("/monitoring")

    assert response.status_code == 200

    data = response.json()

    assert data["status"] == "ok"
    assert "metrics" in data


def test_database_paths_are_configurable():
    """
    Verifier que les chemins definis lors de
    l'importation de l'API correspondent a la
    configuration des variables d'environnement.
    """
    expected_monitoring = Path(
        os.environ.get(
            "MONITORING_DB_PATH",
            str(api_main.DEFAULT_MONITORING_DB),
        )
    )

    expected_kpi = Path(
        os.environ.get(
            "KPI_DB_PATH",
            str(api_main.DEFAULT_KPI_DB),
        )
    )

    assert api_main.API_DB == expected_monitoring
    assert api_main.RAW_KPI_DB == expected_kpi
