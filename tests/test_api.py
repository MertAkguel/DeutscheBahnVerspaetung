"""Tests for the FastAPI app, with a tiny model trained in the test (no MLflow, no internet)."""

from datetime import UTC, datetime, timedelta
from zoneinfo import ZoneInfo

import httpx
import numpy as np
import pandas as pd
import polars as pl
import pytest
from fastapi.testclient import TestClient

from db_delay_mlops.api.main import create_app
from db_delay_mlops.api.predictor import Predictor
from db_delay_mlops.api.schemas import ModelInfo, known_stations
from db_delay_mlops.features import serving
from db_delay_mlops.features.build import RAIL_GROUPS
from db_delay_mlops.features.columns import FEATURES
from db_delay_mlops.models.calibration import CalibratedPipeline
from db_delay_mlops.models.train import make_pipeline


def fake_weather(df, time_col, station_col):
    return df.with_columns(
        temperature_2m=pl.lit(5.0), precipitation=pl.lit(0.0), weather_code=pl.lit(3, dtype=pl.Int16)
    )


@pytest.fixture(scope="module")  # module: train the tiny model once for all tests in this file
def tiny_model():
    """The real pipeline (CategoryCaster + LightGBM), trained on 400 random rows: fast, but real."""
    rng = np.random.default_rng(0)
    n = 400
    X = pd.DataFrame(
        {
            "stada_name": rng.choice(known_stations()[:20] + ["Köln Hbf"], n),
            "line": rng.choice(["RE1", "S1", "ICE10"], n),
            "final_destination_station": rng.choice(["Aachen Hbf", "Bonn Hbf"], n),
            "train_group": rng.choice(RAIL_GROUPS, n),
            "hour": rng.integers(0, 24, n).astype("int8"),
            "weekday": rng.integers(1, 8, n).astype("int8"),
            "month": rng.integers(1, 13, n).astype("int8"),
            "weather_code": rng.choice([0, 3, 61], n).astype("int16"),
            "train_line_station_num": rng.integers(1, 30, n).astype("int32"),
            "minutes_since_departure": rng.integers(0, 300, n),
            "temperature_2m": rng.normal(10, 5, n),
            "precipitation": rng.exponential(0.5, n),
            "is_holiday": rng.random(n) < 0.05,
        }
    )[FEATURES]
    y = ((X["hour"] >= 16) & (X["hour"] <= 18) | (rng.random(n) < 0.2)).astype(int)  # rush hour is late
    pipeline = make_pipeline().set_params(model__n_estimators=20, model__min_child_samples=5).fit(X, y)
    return CalibratedPipeline(pipeline).fit(X, y)  # like models/train.py: calibration around the pipeline


@pytest.fixture
def client(tiny_model, monkeypatch, tmp_path):
    monkeypatch.setattr(serving, "add_forecast", fake_weather)
    monkeypatch.setenv("PREDICTION_LOG_DIR", str(tmp_path))  # test predictions must not land in data/predictions
    # Every load gets a new version number: the reload test can see that the model changed
    versions = iter(range(1, 100))

    def load():
        version = f"test-{next(versions)}"
        info = ModelInfo(model_name="db-delay-lightgbm", model_version=version, valid_month="2026-10", valid_pr_auc=0.5)
        return Predictor(model=tiny_model, info=info)

    app = create_app(load_predictor=load)
    with TestClient(app) as client:  # "with" runs the lifespan: the model is "loaded" here
        yield client


TOMORROW = (datetime.now() + timedelta(days=1)).replace(hour=17, minute=42, second=0, microsecond=0)


def arrival(**changes) -> dict:
    data = {
        "station": "Köln Hbf",
        "train_type": "RE",
        "line_number": "1",
        "final_destination": "Aachen Hbf",
        "stop_number": 12,
        "planned_arrival": TOMORROW.isoformat(),
        "ride_start": (TOMORROW - timedelta(minutes=97)).isoformat(),
    }
    return data | changes


def test_health(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok", "model_loaded": True}


def test_starts_without_a_model_and_loads_it_later(tiny_model, monkeypatch, tmp_path):
    # Fresh clone: no champion exported yet. The API must start (not crash-loop) and say why it cannot predict.
    monkeypatch.setattr(serving, "add_forecast", fake_weather)
    monkeypatch.setenv("PREDICTION_LOG_DIR", str(tmp_path))
    model_ready = False

    def load():
        if not model_ready:
            raise FileNotFoundError("data/models/champion/model_info.json")
        info = ModelInfo(model_name="db-delay-lightgbm", model_version="1", valid_month="2026-10", valid_pr_auc=0.5)
        return Predictor(model=tiny_model, info=info)

    with TestClient(create_app(load_predictor=load)) as client:
        assert client.get("/health").json() == {"status": "ok", "model_loaded": False}  # healthy: Docker is happy
        for response in [client.get("/model"), client.post("/predict", json=arrival())]:
            assert response.status_code == 503
            assert "make train" in response.json()["detail"]  # tells the user what to do

        model_ready = True  # make train + make export happened
        assert client.post("/reload").json()["model_version"] == "1"
        assert client.get("/health").json()["model_loaded"] is True
        assert client.post("/predict", json=arrival()).status_code == 200


def test_failed_reload_keeps_the_old_model(tiny_model):
    mlflow_up = True

    def load():
        if not mlflow_up:
            raise ConnectionError("MLflow down")
        info = ModelInfo(model_name="db-delay-lightgbm", model_version="7", valid_month="2026-10", valid_pr_auc=0.5)
        return Predictor(model=tiny_model, info=info)

    with TestClient(create_app(load_predictor=load)) as client:
        mlflow_up = False
        response = client.post("/reload")
        assert response.status_code == 503
        assert client.get("/model").json()["model_version"] == "7"  # still serving the old model


def test_model_info(client):
    assert client.get("/model").json()["model_version"] == "test-1"


def test_reload_loads_the_champion_again(client):
    before = client.get("/model").json()["model_version"]
    response = client.post("/reload")
    assert response.status_code == 200
    assert response.json()["model_version"] != before  # the loader was called again
    assert client.get("/model").json()["model_version"] == response.json()["model_version"]


@pytest.mark.parametrize(
    ("header", "status"),
    [
        (None, 401),  # no token sent
        ("Bearer wrong", 401),  # wrong token
        ("secret-123", 401),  # right token, but without "Bearer "
        ("Bearer secret-123", 200),  # the only way in
    ],
)
def test_reload_needs_the_token_when_one_is_set(client, monkeypatch, header, status):
    monkeypatch.setenv("RELOAD_TOKEN", "secret-123")  # like in the cloud
    headers = {"Authorization": header} if header else {}
    before = client.get("/model").json()["model_version"]
    assert client.post("/reload", headers=headers).status_code == status
    if status == 401:
        assert client.get("/model").json()["model_version"] == before  # refused: the model did not change


def test_train_types_list(client):
    types = client.get("/train-types").json()
    assert "ICE" in types and "RE" in types
    assert "Bus" not in types


def test_predictions_are_logged(client, tmp_path):
    client.post("/predict/batch", json={"arrivals": [arrival(), arrival()]})
    [file] = tmp_path.glob("predictions-*.jsonl")
    assert len(file.read_text(encoding="utf-8").splitlines()) == 2


def test_stations_list(client):
    stations = client.get("/stations").json()
    assert "Köln Hbf" in stations
    assert "Berlin Hauptbahnhof" in stations


def test_predict(client):
    response = client.post("/predict", json=arrival())
    assert response.status_code == 200
    body = response.json()
    assert 0 <= body["probability_late"] <= 1
    assert body["risk"] in {"low", "medium", "high"}
    assert body["model_version"] == "test-1"
    assert len(body["top_reasons"]) == 3
    assert {r["feature"] for r in body["top_reasons"]} <= set(FEATURES)
    assert body["warnings"] == []  # Aachen Hbf and RE1 are known to the tiny model


def test_unknown_destination_gives_a_warning_not_an_error(client):
    # Destinations use the timetable's names ("Berlin Hbf"), not our station list ("Berlin Hauptbahnhof")
    response = client.post("/predict", json=arrival(final_destination="Aachen Hauptbahnhof"))
    assert response.status_code == 200  # still answered: new destinations do appear (construction, new lines)
    [warning] = response.json()["warnings"]
    assert "final_destination" in warning
    assert "Aachen Hbf" in warning  # the suggestion


def test_unknown_line_gives_a_warning(client):
    response = client.post("/predict", json=arrival(line_number="99"))  # becomes "RE99"
    assert "RE99" in response.json()["warnings"][0]


def test_unknown_station_gives_422_with_suggestions(client):
    response = client.post("/predict", json=arrival(station="Berlin Hbf"))
    assert response.status_code == 422
    assert "Berlin Hauptbahnhof" in response.text  # the suggestion reaches the caller


def test_batch_answers_in_the_same_order(client):
    morning = arrival(
        planned_arrival=(TOMORROW.replace(hour=9)).isoformat(),
        ride_start=(TOMORROW.replace(hour=8)).isoformat(),
    )
    response = client.post("/predict/batch", json={"arrivals": [arrival(), morning, arrival()]})
    assert response.status_code == 200
    p = [prediction["probability_late"] for prediction in response.json()["predictions"]]
    assert len(p) == 3
    assert p[0] == p[2]  # the same train twice -> the same answer, in its own position


def test_weather_service_down_gives_503(client, monkeypatch):
    def broken_weather(*args, **kwargs):
        raise httpx.ConnectError("Open-Meteo unreachable")

    monkeypatch.setattr(serving, "add_forecast", broken_weather)
    response = client.post("/predict", json=arrival())
    assert response.status_code == 503


def test_times_with_a_time_zone_are_read_as_local_time(client):
    # Swagger fills ride_start with "now" in UTC ("...Z"); comparing it with a plain time crashed (500)
    start_utc = TOMORROW.replace(hour=15, minute=30, tzinfo=ZoneInfo("Europe/Berlin")).astimezone(UTC)
    response = client.post("/predict", json=arrival(ride_start=start_utc.isoformat().replace("+00:00", "Z")))
    assert response.status_code == 200
