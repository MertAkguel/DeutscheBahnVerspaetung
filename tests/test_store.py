"""Tests for monitoring/store.py: which numbers go to Postgres (the database itself: see the integration tests)."""

import logging

import polars as pl

from db_delay_mlops.monitoring.decide import Decision
from db_delay_mlops.monitoring.store import metric_rows, save_if_configured

PERFORMANCE = {
    "champion_version": "2",  # text: a tag, not a number for the chart
    "champion_month": "2026-10",
    "roc_auc": 0.80,
    "late_share": 0.22,
    "baseline_roc_auc": None,  # unknown baseline: must be left out, Postgres column is NOT NULL
}
DRIFT = pl.DataFrame({"feature": ["temperature_2m", "hour"], "psi": [1.6, 0.01], "level": ["strong", "stable"]})


def test_metric_rows_has_numbers_only():
    numbers = metric_rows(PERFORMANCE, DRIFT, Decision(retrain=False), served=None)
    assert numbers == {
        "roc_auc": 0.80,
        "late_share": 0.22,
        "psi_temperature_2m": 1.6,
        "psi_hour": 0.01,
        "n_strong_drift": 1.0,
        "retrain": 0.0,
    }


def test_metric_rows_with_served_predictions_and_retrain():
    numbers = metric_rows(PERFORMANCE, DRIFT, Decision(retrain=True, reasons=["x"]), served={"served_n": 12.0})
    assert numbers["retrain"] == 1.0
    assert numbers["served_n"] == 12.0


def test_without_database_url_nothing_is_written(monkeypatch, caplog):
    caplog.set_level(logging.INFO)  # caplog records only WARNING and above by default
    monkeypatch.delenv("MONITORING_DB_URL", raising=False)
    save_if_configured("2026-10", {"roc_auc": 0.8}, "2", "skip")  # must not try to connect
    assert "not set" in caplog.text
