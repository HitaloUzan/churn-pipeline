"""FastAPI app serving the churn prediction model."""

import json
import logging
import time
from contextlib import asynccontextmanager
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException, Request

from api.schemas import CustomerFeatures, HealthResponse, MetricsResponse, PredictionResponse

ROOT = Path(__file__).resolve().parents[2]
MODEL_PATH = ROOT / "models" / "model.joblib"
METRICS_PATH = ROOT / "models" / "metrics.json"

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
logger = logging.getLogger("churn-api")

state = {"model": None, "metrics": None}


@asynccontextmanager
async def lifespan(app: FastAPI):
    if MODEL_PATH.exists():
        state["model"] = joblib.load(MODEL_PATH)
        logger.info(f"Model loaded from {MODEL_PATH}")
    else:
        logger.warning(f"No model found at {MODEL_PATH} — /predict will return 503 until trained")

    if METRICS_PATH.exists():
        with open(METRICS_PATH) as f:
            state["metrics"] = json.load(f)

    yield
    state.clear()


app = FastAPI(
    title="Churn Prediction API",
    description="Predicts customer churn probability for telecom subscribers.",
    version="1.0.0",
    lifespan=lifespan,
)


@app.middleware("http")
async def log_requests(request: Request, call_next):
    start = time.perf_counter()
    response = await call_next(request)
    duration_ms = round((time.perf_counter() - start) * 1000, 2)
    logger.info(
        json.dumps(
            {
                "method": request.method,
                "path": request.url.path,
                "status_code": response.status_code,
                "duration_ms": duration_ms,
            }
        )
    )
    response.headers["X-Process-Time-Ms"] = str(duration_ms)
    return response


def risk_band(probability: float) -> str:
    if probability < 0.3:
        return "low"
    if probability < 0.6:
        return "medium"
    return "high"


@app.get("/health", response_model=HealthResponse)
def health():
    return HealthResponse(status="ok", model_loaded=state["model"] is not None)


@app.get("/metrics", response_model=MetricsResponse)
def metrics():
    if state["metrics"] is None:
        raise HTTPException(status_code=503, detail="Metrics not available — model not trained yet")
    return MetricsResponse(model=state["metrics"])


@app.post("/predict", response_model=PredictionResponse)
def predict(customer: CustomerFeatures):
    if state["model"] is None:
        raise HTTPException(status_code=503, detail="Model not loaded — run src/model/train.py first")

    X = pd.DataFrame([customer.model_dump()])
    try:
        probability = float(state["model"].predict_proba(X)[0, 1])
    except Exception as exc:
        logger.error(f"Prediction failed: {exc}")
        raise HTTPException(status_code=500, detail="Prediction failed") from exc

    return PredictionResponse(
        churn_probability=round(probability, 4),
        churn_prediction="Yes" if probability >= 0.5 else "No",
        risk_band=risk_band(probability),
    )
