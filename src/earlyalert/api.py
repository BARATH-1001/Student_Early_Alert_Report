"""Stage 6 - Deployment: REST API serving risk scores with explanations.

    uvicorn earlyalert.api:app --reload      ->  http://127.0.0.1:8000/docs
"""

from __future__ import annotations

import json
import os
from contextlib import asynccontextmanager
from typing import Any

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from earlyalert.config import PROJECT_ROOT, load_config, resolve
from earlyalert.predict import RiskModel

MODEL: RiskModel | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global MODEL
    path = os.environ.get("EARLYALERT_MODEL_PATH") or resolve(load_config()["paths"]["model"])
    MODEL = RiskModel.load(path)
    _ = MODEL.explainer  # build the SHAP explainer once at startup, not on the first request
    yield


app = FastAPI(title="EarlyAlert API", version="0.1.0", lifespan=lifespan,
              description="Predicts which learners are at risk of failing or withdrawing.")

_EXAMPLE_FILE = PROJECT_ROOT / "examples" / "request.json"
EXAMPLE = (json.loads(_EXAMPLE_FILE.read_text())["students"][0] if _EXAMPLE_FILE.exists()
           else {"student_id": "1", "features": {}})


class Student(BaseModel):
    student_id: str = Field(description="Your identifier, echoed back")
    features: dict[str, Any] = Field(description="Engineered features (see GET /model-info)")

    model_config = {"json_schema_extra": {"examples": [EXAMPLE]}}


class PredictRequest(BaseModel):
    students: list[Student] = Field(min_length=1, max_length=5000)


class Prediction(BaseModel):
    student_id: str
    risk_score: float
    at_risk: bool
    risk_level: str
    top_reasons: list[str]


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": MODEL is not None}


@app.get("/model-info")
def model_info():
    b = MODEL.bundle
    return {
        "model": b["model_name"], "version": b["version"], "trained_at": b["trained_at"],
        "threshold": b["threshold"], "cutoff_day": b["cutoff_day"],
        "test_metrics": {k: round(v, 4) for k, v in b["metrics"]["test"].items()},
        "categorical_features": MODEL.cat, "numeric_features": MODEL.num,
    }


@app.post("/predict", response_model=list[Prediction])
def predict(req: PredictRequest):
    X = pd.DataFrame([s.features for s in req.students])
    try:
        scored = MODEL.score(X)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return [
        Prediction(student_id=s.student_id, risk_score=float(r.risk_score),
                   at_risk=bool(r.at_risk), risk_level=r.risk_level, top_reasons=r.top_reasons)
        for s, r in zip(req.students, scored.itertuples())
    ]
