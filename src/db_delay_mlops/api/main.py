"""FastAPI app: delay predictions over HTTP.

Start locally (MLflow must be running):
    uv run uvicorn db_delay_mlops.api.main:app --reload --port 8000
Then open http://localhost:8000/docs to try every endpoint in the browser.
"""

import logging
import secrets
from collections.abc import Callable
from contextlib import asynccontextmanager
from typing import Annotated

import httpx
from fastapi import Depends, FastAPI, Header, HTTPException, Request

from db_delay_mlops.api.prediction_log import log_predictions
from db_delay_mlops.api.predictor import Predictor, load_from_settings
from db_delay_mlops.api.schemas import (
    ArrivalRequest,
    BatchRequest,
    BatchResponse,
    ModelInfo,
    Prediction,
    PredictionResponse,
    known_stations,
    known_train_types,
)
from db_delay_mlops.settings import get_settings

logger = logging.getLogger(__name__)

NO_MODEL = "no model loaded yet: train and export a champion (make train, make export), then POST /reload"


def create_app(load_predictor: Callable[[], Predictor] = load_from_settings) -> FastAPI:
    """Build the app. Tests pass their own load_predictor, so they need neither MLflow nor the real model."""

    def try_load() -> Predictor | None:
        """The champion, or None if there is none yet (fresh clone) or it cannot be loaded right now."""
        try:
            return load_predictor()
        except Exception:  # any reason (no export yet, MLflow down, ...): the API must still start
            logger.exception("could not load the model; the API runs without one until POST /reload")
            return None

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        # Runs ONCE at start-up: loading the model takes seconds, a prediction milliseconds.
        # Without a model the API still starts (and stays healthy) and answers 503 to predictions,
        # instead of crashing and restarting forever.
        app.state.predictor = try_load()
        yield  # the API serves requests here; code after yield would run at shutdown

    app = FastAPI(
        title="DB delay prediction",
        description="Probability that a Deutsche Bahn train arrives at a station 6 or more minutes late.",
        version="1.0.0",
        lifespan=lifespan,
    )

    def get_predictor(request: Request) -> Predictor:
        predictor = request.app.state.predictor
        if predictor is None:  # 503 = "not available right now", the client may try again later
            raise HTTPException(status_code=503, detail=NO_MODEL)
        return predictor

    # "Give this endpoint the predictor": FastAPI calls get_predictor for every request (dependency injection)
    PredictorDep = Annotated[Predictor, Depends(get_predictor)]

    def run(predictor: Predictor, arrivals: list[ArrivalRequest]) -> list[Prediction]:
        try:
            predictions = predictor.predict(arrivals)
        except httpx.HTTPError as error:  # Open-Meteo down or slow: our fault would be 500, theirs is 503
            raise HTTPException(status_code=503, detail="weather forecast unavailable, try again later") from error
        log_predictions(arrivals, predictions, predictor.info.model_version)  # D6: for monitoring later
        return predictions

    @app.get("/health")
    def health(request: Request) -> dict[str, str | bool]:
        """Is the API up? Docker and monitoring call this. model_loaded: can it predict yet?"""
        return {"status": "ok", "model_loaded": request.app.state.predictor is not None}

    @app.get("/model")
    def model_info(predictor: PredictorDep) -> ModelInfo:
        """Which model answers: version, validation month and PR-AUC."""
        return predictor.info

    @app.get("/stations")
    def stations() -> list[str]:
        """All station names the model knows; use them exactly as written."""
        return known_stations()

    @app.get("/train-types")
    def train_types() -> list[str]:
        """All train types the model knows (rail only, no buses)."""
        return known_train_types()

    def require_reload_token(authorization: Annotated[str | None, Header()] = None) -> None:
        """Runs before /reload. No RELOAD_TOKEN set (local): anyone may reload.
        Set (cloud): the request must carry the header "Authorization: Bearer <token>"."""
        token = get_settings().reload_token
        if token is None:
            return
        expected = f"Bearer {token.get_secret_value()}"
        # compare_digest takes the same time for every wrong token, so timing does not reveal its letters
        if authorization is None or not secrets.compare_digest(authorization, expected):
            raise HTTPException(status_code=401, detail="missing or wrong reload token")

    @app.post("/reload", dependencies=[Depends(require_reload_token)])
    def reload(request: Request) -> ModelInfo:
        """Load the current @champion again. Airflow calls this after a new champion was registered.

        Protected by RELOAD_TOKEN when it is set (see settings.py).
        """
        old = request.app.state.predictor
        new = try_load()
        if new is None:  # keep serving the old model instead of losing it
            raise HTTPException(status_code=503, detail="reload failed, the previous model is still in use")
        request.app.state.predictor = new  # one assignment: requests see the old or the new model
        logger.info("reload: model version %s -> %s", old.info.model_version if old else None, new.info.model_version)
        return new.info

    @app.post("/predict")
    def predict(arrival: ArrivalRequest, predictor: PredictorDep) -> PredictionResponse:
        """Delay risk for one arrival."""
        [prediction] = run(predictor, [arrival])
        return PredictionResponse(**prediction.model_dump(), model_version=predictor.info.model_version)

    @app.post("/predict/batch")
    def predict_batch(batch: BatchRequest, predictor: PredictorDep) -> BatchResponse:
        """Delay risk for many arrivals at once (answers in the same order)."""
        return BatchResponse(model_version=predictor.info.model_version, predictions=run(predictor, batch.arrivals))

    return app


app = create_app()  # what uvicorn starts: "db_delay_mlops.api.main:app"
