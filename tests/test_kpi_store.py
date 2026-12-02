
import pytest

from src.kpi_store import (
    initialize_kpi_database,
    save_kpi,
    get_kpi_history
)


def test_save_and_read_lte_kpi(tmp_path):

    # Base temporaire independante
    test_db = tmp_path / "test_kpi.db"

    initialize_kpi_database(db_path=test_db)

    inserted = save_kpi(
        technology="LTE",
        base_station="Site Test",
        sector="1",
        timestamp="2025-04-26T10:00:00Z",
        rb_utilization=65.0,
        rrc_users=72.58,
        db_path=test_db
    )

    assert inserted == 1

    history = get_kpi_history(
        technology="LTE",
        base_station="Site Test",
        sector="1",
        until_timestamp="2025-04-26T10:00:00Z",
        db_path=test_db
    )

    assert len(history) == 1
    assert history.iloc[0]["rb_utilization"] == 65.0
    assert history.iloc[0]["rrc_users"] == 72.58


def test_duplicate_kpi_is_ignored(tmp_path):

    test_db = tmp_path / "test_duplicate.db"

    initialize_kpi_database(db_path=test_db)

    payload = {
        "technology": "NR",
        "base_station": "Site Test",
        "sector": "2",
        "timestamp": "2025-04-26T10:00:00Z",
        "rb_utilization": 42.0,
        "db_path": test_db
    }

    first = save_kpi(**payload)
    second = save_kpi(**payload)

    assert first == 1
    assert second == 0


def test_invalid_rb_utilization(tmp_path):

    test_db = tmp_path / "test_invalid.db"

    with pytest.raises(ValueError):
        save_kpi(
            technology="LTE",
            base_station="Site Test",
            sector="1",
            timestamp="2025-04-26T10:00:00Z",
            rb_utilization=120.0,
            rrc_users=50.0,
            db_path=test_db
        )
