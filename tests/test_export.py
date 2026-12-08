"""Tests for loading an exported champion (models/export.py layout) without any MLflow server."""

import mlflow.sklearn
import numpy as np
import pandas as pd
import pytest

from db_delay_mlops.api import predictor
from db_delay_mlops.api.schemas import ModelInfo, known_stations
from db_delay_mlops.features.build import RAIL_GROUPS
from db_delay_mlops.features.columns import FEATURES
from db_delay_mlops.models.export import INFO_FILE
from db_delay_mlops.models.train import TRUSTED_TYPES, make_pipeline


@pytest.fixture(scope="module")
def export_dir(tmp_path_factory):
    """An export as models/export.py writes it: model/ (MLflow format, skops) + model_info.json."""
    rng = np.random.default_rng(0)
    n = 300
    X = pd.DataFrame(
        {
            "stada_name": rng.choice(known_stations()[:5], n),
            "line": rng.choice(["RE1", "S1"], n),
            "final_destination_station": rng.choice(["Aachen Hbf", "Bonn Hbf"], n),
            "train_group": rng.choice(RAIL_GROUPS, n),
            "hour": rng.integers(0, 24, n).astype("int8"),
            "weekday": rng.integers(1, 8, n).astype("int8"),
            "month": rng.integers(1, 13, n).astype("int8"),
            "weather_code": rng.choice([0, 3], n).astype("int16"),
            "train_line_station_num": rng.integers(1, 30, n).astype("int32"),
            "minutes_since_departure": rng.integers(0, 300, n),
            "temperature_2m": rng.normal(10, 5, n),
            "precipitation": rng.exponential(0.5, n),
            "is_holiday": rng.random(n) < 0.05,
        }
    )[FEATURES]
    y = (rng.random(n) < 0.25).astype(int)
    pipeline = make_pipeline().set_params(model__n_estimators=5, model__min_child_samples=5).fit(X, y)

    folder = tmp_path_factory.mktemp("champion")
    mlflow.sklearn.save_model(
        pipeline, folder / "model", serialization_format="skops", skops_trusted_types=TRUSTED_TYPES
    )
    info = ModelInfo(model_name="db-delay-lightgbm", model_version="4", valid_month="2026-11", valid_pr_auc=0.5399)
    (folder / INFO_FILE).write_text(info.model_dump_json(), encoding="utf-8")
    return folder


def test_exported_champion_loads_without_mlflow_server(export_dir):
    loaded = predictor.load_exported(str(export_dir))
    assert loaded.info.model_version == "4"
    assert loaded.info.valid_month == "2026-11"
    assert loaded.known["line"] == {"RE1", "S1"}  # the categories came along with the model


def test_model_source_decides_where_the_api_loads_from(export_dir, monkeypatch):
    monkeypatch.setenv("MODEL_SOURCE", str(export_dir))
    assert predictor.load_from_settings().info.model_version == "4"

    monkeypatch.setenv("MODEL_SOURCE", "mlflow")
    monkeypatch.setattr(predictor, "load_champion", lambda: "asked the MLflow server")
    assert predictor.load_from_settings() == "asked the MLflow server"
