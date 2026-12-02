
import sqlite3
import tempfile
import unittest

from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path

from src.prediction_store import initialize_database
from src.monitoring.drift_detector import (
    calculate_monitoring,
)
from src.monitoring.cloudwatch_publisher import (
    build_metric_data,
)


class TestMonitoringDrift(unittest.TestCase):

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()

        self.db_path = (
            Path(self.temp_dir.name)
            / "monitoring_test.db"
        )

        initialize_database(self.db_path)

    def tearDown(self):
        self.temp_dir.cleanup()

    def insert_predictions(
        self,
        technology,
        model_version,
        actual,
        predicted,
        count,
    ):
        timestamp = datetime.now(
            timezone.utc
        ).strftime("%Y-%m-%d %H:%M:%S")

        # Explicitly close SQLite connection.
        # Required for reliable cleanup on Windows.
        with closing(
            sqlite3.connect(self.db_path)
        ) as conn, conn:

            for i in range(count):

                conn.execute(
                    """
                    INSERT INTO predictions (
                        technology,
                        base_station,
                        sector,
                        timestamp,
                        prediction_timestamp,
                        predicted_rb,
                        raw_predicted_rb,
                        model_version,
                        was_clipped,
                        missing_feature_count,
                        complete_history,
                        actual_rb,
                        absolute_error,
                        evaluated_at
                    )
                    VALUES (
                        ?, ?, ?, ?, ?, ?, ?, ?,
                        0, 0, 1, ?, ?, ?
                    )
                    """,
                    (
                        technology,
                        f"TEST_BS_{i}",
                        "S1",
                        timestamp,
                        timestamp,
                        predicted,
                        predicted,
                        model_version,
                        actual,
                        abs(actual - predicted),
                        timestamp,
                    ),
                )

    # ========================================================
    # TEST 1 — HEALTHY LTE
    # ========================================================

    def test_healthy_lte(self):
        self.insert_predictions(
            technology="LTE",
            model_version="v1",
            actual=50,
            predicted=48,
            count=40,
        )

        report = calculate_monitoring(
            technology="LTE",
            db_path=self.db_path,
            min_samples=30,
        )

        model = report["models"][0]

        self.assertEqual(
            model["status"],
            "HEALTHY",
        )

        self.assertAlmostEqual(
            model["mae"],
            2.0,
        )

        metrics = build_metric_data(report)

        self.assertTrue(
            any(
                metric["MetricName"] == "MAE"
                for metric in metrics
            )
        )

        degradation = [
            metric
            for metric in metrics
            if metric["MetricName"]
            == "PerformanceDegradation"
        ]

        self.assertEqual(
            len(degradation),
            1,
        )

        self.assertEqual(
            degradation[0]["Value"],
            0.0,
        )

    # ========================================================
    # TEST 2 — DEGRADED LTE
    # ========================================================

    def test_degraded_lte(self):
        self.insert_predictions(
            technology="LTE",
            model_version="v1",
            actual=70,
            predicted=50,
            count=40,
        )

        report = calculate_monitoring(
            technology="LTE",
            db_path=self.db_path,
            min_samples=30,
        )

        model = report["models"][0]

        self.assertEqual(
            model["status"],
            "DEGRADATION_DETECTED",
        )

        self.assertAlmostEqual(
            model["mae"],
            20.0,
        )

        metrics = build_metric_data(report)

        degradation = [
            metric
            for metric in metrics
            if metric["MetricName"]
            == "PerformanceDegradation"
        ]

        self.assertEqual(
            len(degradation),
            1,
        )

        self.assertEqual(
            degradation[0]["Value"],
            1.0,
        )

    # ========================================================
    # TEST 3 — INSUFFICIENT NR DATA
    # ========================================================

    def test_insufficient_data(self):
        self.insert_predictions(
            technology="NR",
            model_version="v1",
            actual=60,
            predicted=40,
            count=10,
        )

        report = calculate_monitoring(
            technology="NR",
            db_path=self.db_path,
            min_samples=30,
        )

        model = report["models"][0]

        self.assertEqual(
            model["status"],
            "INSUFFICIENT_DATA",
        )

        self.assertEqual(
            model["evaluated_predictions"],
            10,
        )

        metrics = build_metric_data(report)

        self.assertEqual(
            len(metrics),
            0,
        )

    # ========================================================
    # TEST 4 — NO DATA
    # ========================================================

    def test_no_data(self):
        report = calculate_monitoring(
            technology="LTE",
            db_path=self.db_path,
            min_samples=30,
        )

        model = report["models"][0]

        self.assertEqual(
            model["status"],
            "INSUFFICIENT_DATA",
        )

        self.assertEqual(
            model["evaluated_predictions"],
            0,
        )

        self.assertIsNone(
            model["mae"]
        )

        self.assertIsNone(
            model["rmse"]
        )


if __name__ == "__main__":
    unittest.main()
