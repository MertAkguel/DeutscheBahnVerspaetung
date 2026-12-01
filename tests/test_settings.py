"""Tests for settings.py: defaults for the laptop, environment variables win."""

from pathlib import Path

from db_delay_mlops.settings import get_settings


def test_defaults_for_running_locally(monkeypatch):
    for name in ["MLFLOW_TRACKING_URI", "API_URL", "MONITORING_DB_URL", "PREDICTION_LOG_DIR"]:
        monkeypatch.delenv(name, raising=False)
    settings = get_settings()
    assert settings.mlflow_tracking_uri == "http://127.0.0.1:5000"
    assert settings.monitoring_db_url is None  # no dashboard database: numbers only in MLflow


def test_environment_variables_override_the_defaults(monkeypatch):
    # This is how Docker Compose (and later AWS) configures the same code differently
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "http://mlflow:5000")
    monkeypatch.setenv("PREDICTION_LOG_DIR", "/tmp/predictions")
    settings = get_settings()
    assert settings.mlflow_tracking_uri == "http://mlflow:5000"
    assert settings.prediction_log_dir == Path("/tmp/predictions")  # text from the environment became a Path
