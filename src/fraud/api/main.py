"""FastAPI scoring service.

Endpoints:
    GET  /health          liveness + whether the model is loaded
    POST /predict         score one transaction
    POST /predict/batch   score up to 1,000 transactions

Every response carries an ``X-Process-Time-Ms`` header (server-side latency).

Run locally:
    uvicorn fraud.api.main:app --port 8000      # or: make serve
"""

from __future__ import annotations

import logging
import os
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, HTTPException, Request, Response

from fraud.api.schemas import (
    BatchPredictionOut,
    BatchRequest,
    FeatureContributionOut,
    HealthOut,
    PredictionOut,
    Transaction,
)
from fraud.features.schema import CATEGORICAL_COLS, RAW_INPUT_COLS
from fraud.models.bundle import ModelBundle

logger = logging.getLogger("fraud.api")
DEFAULT_MODEL_DIR = Path("artifacts/model")
TOP_K = 5


def transactions_to_frame(txns: list[Transaction]) -> pd.DataFrame:
    """Validated requests -> raw-feature DataFrame in the model's expected column order."""
    df = pd.DataFrame([t.model_dump(exclude={"TransactionID"}) for t in txns])
    df["has_identity"] = df["has_identity"].astype(int)
    numeric = [c for c in RAW_INPUT_COLS if c not in CATEGORICAL_COLS]
    return df[list(RAW_INPUT_COLS)].astype(dict.fromkeys(numeric, "float64"))


def create_app(model_dir: Path | None = None) -> FastAPI:
    """Build the app; the model bundle is loaded once at startup.

    Args:
        model_dir: Bundle directory. Defaults to ``$FRAUD_MODEL_DIR`` or ``artifacts/model``.
    """
    model_dir = model_dir or Path(os.environ.get("FRAUD_MODEL_DIR", DEFAULT_MODEL_DIR))
    state: dict[str, ModelBundle] = {}

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        try:
            state["bundle"] = ModelBundle.load(model_dir)
            logger.info("Loaded model from %s", model_dir)
        except FileNotFoundError:
            logger.error("No model bundle at %s; run `make train` first.", model_dir)
        yield
        state.clear()

    app = FastAPI(title="Fraud Detection API", version="1.0.0", lifespan=lifespan)

    @app.middleware("http")
    async def time_request(
        request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        start = time.perf_counter()
        response = await call_next(request)
        elapsed_ms = (time.perf_counter() - start) * 1000
        response.headers["X-Process-Time-Ms"] = f"{elapsed_ms:.2f}"
        logger.info("%s %s %.2fms", request.method, request.url.path, elapsed_ms)
        return response

    def get_bundle() -> ModelBundle:
        if "bundle" not in state:
            raise HTTPException(status_code=503, detail="Model not loaded")
        return state["bundle"]

    def score(txns: list[Transaction]) -> list[PredictionOut]:
        bundle = get_bundle()
        preds = bundle.predict(transactions_to_frame(txns), top_k=TOP_K)
        return [
            PredictionOut(
                transaction_id=t.TransactionID,
                fraud_probability=p.fraud_probability,
                decision="flag" if p.decision == "flag" else "approve",
                threshold=bundle.threshold,
                top_features=[
                    FeatureContributionOut(
                        feature=c.feature, value=c.value, contribution=c.contribution
                    )
                    for c in p.top_features
                ],
            )
            for t, p in zip(txns, preds, strict=True)
        ]

    @app.get("/health", response_model=HealthOut)
    def health(response: Response) -> HealthOut:
        bundle = state.get("bundle")
        if bundle is None:
            response.status_code = 503
            return HealthOut(status="unavailable", model_loaded=False)
        return HealthOut(
            status="ok",
            model_loaded=True,
            model_name=str(bundle.metadata.get("model")),
            threshold=bundle.threshold,
        )

    @app.post("/predict", response_model=PredictionOut)
    def predict(txn: Transaction) -> PredictionOut:
        return score([txn])[0]

    @app.post("/predict/batch", response_model=BatchPredictionOut)
    def predict_batch(req: BatchRequest) -> BatchPredictionOut:
        return BatchPredictionOut(predictions=score(req.transactions))

    return app


logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
app = create_app()
