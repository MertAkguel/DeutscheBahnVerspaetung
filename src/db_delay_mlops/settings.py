"""All addresses and folders that differ between my laptop, the Docker stack and the cloud.

One place instead of os.environ.get(...) in every module. Each value can be set by an
environment variable of the same name (upper case), e.g. MLFLOW_TRACKING_URI; otherwise the
default for running locally applies. Docker Compose (and later AWS) only sets variables,
the code never changes. This is the "config in the environment" rule of twelve-factor apps.

Usage:
    from db_delay_mlops.settings import get_settings, configure_mlflow
    configure_mlflow()                         # before talking to MLflow
    get_settings().prediction_log_dir          # Path
"""

from pathlib import Path

from pydantic import SecretStr
from pydantic_settings import BaseSettings

from db_delay_mlops.paths import DATA_DIR


class Settings(BaseSettings):
    # Where MLflow runs: locally on port 5000; in Docker "http://mlflow:5000"
    mlflow_tracking_uri: str = "http://127.0.0.1:5000"
    # Where the prediction API runs (used by the Streamlit demo and the DAG task reload_api)
    api_url: str = "http://localhost:8000"
    # Postgres database for the Grafana dashboard; None = numbers only in MLflow
    monitoring_db_url: str | None = None
    # Folder for the API's prediction log (one JSON line per prediction)
    prediction_log_dir: Path = DATA_DIR / "predictions"
    # Secret for POST /reload. None (local default) = no check. In the cloud it is set, and only
    # who sends "Authorization: Bearer <token>" (the Airflow task reload_api) may reload the model.
    reload_token: SecretStr | None = None
    # Where the API gets its model: "mlflow" = ask the MLflow server for @champion (local stack),
    # or the address of an export (models/export.py): a folder, later "s3://<bucket>/champion".
    model_source: str = "mlflow"
    # Where models/export.py writes the champion (locally; the cloud copies this folder to S3)
    model_export_dir: Path = DATA_DIR / "models" / "champion"


def get_settings() -> Settings:
    """Read the settings now. Not cached on purpose: tests change environment variables
    at run time (monkeypatch), and reading a few variables costs microseconds."""
    return Settings()


def configure_mlflow() -> None:
    """Point the MLflow client to the tracking server from the settings."""
    import mlflow  # imported here: modules that never talk to MLflow (the demo) stay light

    mlflow.set_tracking_uri(get_settings().mlflow_tracking_uri)
