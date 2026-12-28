"""FastAPI service for the final RUL predictor."""
import json
from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, ConfigDict, Field

from ml.predictor import MODELS_DIR, RULPredictor

SAMPLES_DIR = Path(__file__).resolve().parent / "samples"
SAMPLE_NAMES = {"critical", "warning", "healthy"}
MAX_READINGS = 500

state = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Load the model once at startup, not on every request
    state["predictor"] = RULPredictor()
    state["meta"] = json.loads((MODELS_DIR / "metadata.json").read_text())
    yield
    state.clear()


app = FastAPI(
    title="Predictive Maintenance RUL API",
    version="0.1.0",
    description=(
        "Send the recent sensor readings of ONE engine and get back its estimated remaining "
        "useful life (in cycles) with an 80% interval, a health score, a status and the sensors "
        "that drove the estimate. Trained on NASA C-MAPSS FD001 (simulated data, demo project)."
    ),
    lifespan=lifespan,
)

# Lets the React dashboard (running on another port during development) call this API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173",
                   "http://localhost:3000", "http://127.0.0.1:3000"],
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


class Reading(BaseModel):
    """One cycle of one engine: the cycle number plus one numeric field per sensor."""
    model_config = ConfigDict(extra="allow")
    cycle: int = Field(ge=0)


class PredictRequest(BaseModel):
    engine_id: str | None = Field(default=None, description="Any label for the engine (optional)")
    readings: list[Reading] = Field(min_length=1, max_length=MAX_READINGS,
                                    description="Recent readings; the last 30 cycles are used")


class Factor(BaseModel):
    feature: str
    value: float
    effect_cycles: float
    direction: str


class PredictResponse(BaseModel):
    engine_id: str | None
    cycle: int
    cycles_used: int
    rul: float
    rul_low: float
    rul_high: float
    health_score: int
    status: str
    top_factors: list[Factor]


@app.get("/health")
def health():
    p = state["predictor"]
    return {"status": "ok", "window": p.window, "n_sensors": len(p.sensors),
            "model": state["meta"]["model"]}


@app.get("/model-info")
def model_info():
    m = state["meta"]
    keys = ("dataset", "model", "window", "cap", "sensors", "thresholds", "metrics", "created")
    return {k: m[k] for k in keys}


@app.get("/samples/{name}")
def sample(name: str):
    """A ready-to-send request body taken from a real test engine (critical, warning or healthy)."""
    path = SAMPLES_DIR / f"{name}.json"
    if name not in SAMPLE_NAMES or not path.exists():
        raise HTTPException(status_code=404, detail=f"unknown sample, choose one of {sorted(SAMPLE_NAMES)}")
    return json.loads(path.read_text())


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    predictor = state["predictor"]
    df = pd.DataFrame([r.model_dump() for r in req.readings])

    missing = [s for s in predictor.sensors if s not in df.columns]
    if missing:
        raise HTTPException(status_code=422, detail=f"missing sensor fields: {missing}")
    try:
        values = df[predictor.sensors].to_numpy(dtype=float)
    except (TypeError, ValueError):
        raise HTTPException(status_code=422, detail="sensor values must be numbers")
    if not np.isfinite(values).all():
        raise HTTPException(status_code=422, detail="sensor values must be finite numbers")
    if not df["cycle"].is_unique:
        raise HTTPException(status_code=422, detail="cycle numbers must be unique")

    df[predictor.sensors] = values
    try:
        result = predictor.predict(df)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
    return {"engine_id": req.engine_id, **result}