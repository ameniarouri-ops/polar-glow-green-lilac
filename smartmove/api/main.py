from __future__ import annotations

import io
import json
from functools import lru_cache
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "best_model.joblib"
MODEL_META_PATH = ROOT / "models" / "best_model.json"
SAMPLE_PATH = ROOT / "results" / "smartmove_test_sample.csv"
METRICS_PATH = ROOT / "results" / "test_metrics.csv"
CV_PATH = ROOT / "results" / "cv_search.csv"
IMPORTANCE_PATH = ROOT / "results" / "permutation_importance.csv"

ACTIVITIES = {
    1: ("WALKING", "The subject is walking on a level surface."),
    2: ("WALKING_UPSTAIRS", "The subject is walking up a staircase."),
    3: ("WALKING_DOWNSTAIRS", "The subject is walking down a staircase."),
    4: ("SITTING", "The subject is in a seated position."),
    5: ("STANDING", "The subject is standing upright."),
    6: ("LAYING", "The subject is lying down."),
}

app = FastAPI(title="SmartMove API", version="1.0.0", description="Inference API for the saved UCI HAR activity-recognition pipeline.")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:8080", "http://127.0.0.1:8080"],
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


@lru_cache(maxsize=1)
def get_model():
    if not MODEL_PATH.is_file():
        raise RuntimeError(f"Saved model not found: {MODEL_PATH}")
    return joblib.load(MODEL_PATH)


@lru_cache(maxsize=1)
def get_feature_names() -> list[str]:
    model = get_model()
    names = getattr(model, "feature_names_in_", None)
    if names is not None and len(names) == 561:
        return [str(name) for name in names]
    if not SAMPLE_PATH.is_file():
        raise RuntimeError("Cannot establish the 561 feature names. Restore the UCI HAR features.txt or results/smartmove_test_sample.csv.")
    frame = pd.read_csv(SAMPLE_PATH, nrows=0)
    names = [str(name).strip() for name in frame.columns]
    if len(names) != 561 or len(set(names)) != 561:
        raise RuntimeError(f"Expected 561 unique feature names, found {len(names)}.")
    return names


def _model_key() -> str:
    if MODEL_META_PATH.is_file():
        return str(json.loads(MODEL_META_PATH.read_text(encoding="utf-8")).get("model", "saved pipeline"))
    return "saved pipeline"


def _validate_frame(frame: pd.DataFrame) -> pd.DataFrame:
    expected = get_feature_names()
    actual = [str(c).strip() for c in frame.columns]
    if len(actual) != 561:
        raise HTTPException(422, detail=f"Expected exactly 561 feature columns; received {len(actual)}.")
    if len(set(actual)) != len(actual):
        raise HTTPException(422, detail="Duplicate feature names are not allowed.")
    missing = [name for name in expected if name not in actual]
    extra = [name for name in actual if name not in expected]
    if missing or extra:
        detail = []
        if missing:
            detail.append(f"Missing features: {', '.join(missing[:6])}" + (f" (+{len(missing)-6} more)" if len(missing) > 6 else ""))
        if extra:
            detail.append(f"Unexpected features: {', '.join(extra[:6])}" + (f" (+{len(extra)-6} more)" if len(extra) > 6 else ""))
        raise HTTPException(422, detail="; ".join(detail))
    if actual != expected:
        position = next(i for i, (a, b) in enumerate(zip(actual, expected)) if a != b)
        raise HTTPException(422, detail=f"Feature names are correct but their order is wrong at column {position + 1}: expected '{expected[position]}', received '{actual[position]}'.")
    try:
        numeric = frame.loc[:, expected].apply(pd.to_numeric, errors="raise")
    except (ValueError, TypeError) as exc:
        raise HTTPException(422, detail=f"Every feature must be numeric: {exc}") from exc
    values = numeric.to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise HTTPException(422, detail="Missing, infinite, or non-finite values are not allowed.")
    if len(numeric) == 0:
        raise HTTPException(422, detail="The input contains no observations.")
    return numeric


def _predict(frame: pd.DataFrame) -> dict[str, Any]:
    model = get_model()
    predictions = np.asarray(model.predict(frame))
    output = []
    decision = None
    if hasattr(model, "decision_function"):
        try:
            decision = np.asarray(model.decision_function(frame))
        except Exception:
            decision = None
    for i, raw_label in enumerate(predictions):
        label_id = int(raw_label)
        name, description = ACTIVITIES.get(label_id, (str(raw_label), "Predicted activity."))
        item: dict[str, Any] = {
            "observation": i + 1,
            "class_id": label_id,
            "activity": name,
            "display_name": name.replace("_", " ").title(),
            "description": description,
        }
        if decision is not None:
            row = decision[i] if decision.ndim > 1 else decision
            if np.ndim(row) > 0 and len(row) == len(ACTIVITIES):
                item["decision_scores"] = [
                    {"activity": ACTIVITIES[k][0], "score": float(row[k - 1])}
                    for k in ACTIVITIES
                ]
        output.append(item)
    return {"model": _model_key(), "count": len(output), "predictions": output, "probabilities_available": hasattr(model, "predict_proba")}


class PredictionRequest(BaseModel):
    rows: list[dict[str, float]] = Field(min_length=1, max_length=500)


@app.get("/api/health")
def health():
    try:
        model = get_model()
        names = get_feature_names()
        return {"status": "ok", "model_loaded": True, "model": _model_key(), "features": len(names), "estimator": type(model.named_steps.get("clf", model)).__name__}
    except Exception as exc:
        return {"status": "degraded", "model_loaded": False, "detail": str(exc)}


@app.get("/api/metadata")
def metadata():
    names = get_feature_names()
    return {
        "project": "SmartMove",
        "dataset": "UCI Human Activity Recognition Using Smartphones",
        "observations": 10299,
        "training_observations": 7352,
        "test_observations": 2947,
        "features": len(names),
        "subjects": 30,
        "sampling_rate_hz": 50,
        "window_seconds": 2.56,
        "activities": [{"id": key, "name": value[0], "display_name": value[0].replace("_", " ").title(), "description": value[1]} for key, value in ACTIVITIES.items()],
        "model": _model_key(),
        "feature_names": names,
    }


@app.get("/api/samples")
def samples():
    if not SAMPLE_PATH.is_file():
        raise HTTPException(503, detail="The predefined observation file is missing.")
    names = get_feature_names()
    frame = pd.read_csv(SAMPLE_PATH, nrows=8)
    frame = _validate_frame(frame)
    return {"count": len(frame), "samples": [{"id": i + 1, "values": {name: float(value) for name, value in row.items()}} for i, row in frame.iterrows()]}


@app.post("/api/predict")
def predict(request: PredictionRequest):
    names = get_feature_names()
    frame = pd.DataFrame(request.rows)
    if list(frame.columns) != names:
        # JSON object ordering is not a reliable contract; names must match exactly and are then aligned.
        if set(frame.columns) != set(names) or len(frame.columns) != len(names):
            _validate_frame(frame)
        else:
            frame = frame.loc[:, names]
    frame = _validate_frame(frame)
    return _predict(frame)


@app.post("/api/predict-csv")
async def predict_csv(file: UploadFile = File(...)):
    if not file.filename or not file.filename.lower().endswith(".csv"):
        raise HTTPException(415, detail="Please upload a .csv file.")
    raw = await file.read()
    if not raw:
        raise HTTPException(422, detail="The uploaded file is empty.")
    try:
        frame = pd.read_csv(io.BytesIO(raw))
    except Exception as exc:
        raise HTTPException(422, detail=f"Could not read the CSV: {exc}") from exc
    frame.columns = [str(column).strip() for column in frame.columns]
    frame = _validate_frame(frame)
    return _predict(frame)


def _read_csv(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    return pd.read_csv(path).replace({np.nan: None}).to_dict(orient="records")


@app.get("/api/metrics")
def metrics():
    return {"test_metrics": _read_csv(METRICS_PATH), "cross_validation": _read_csv(CV_PATH)}


@app.get("/api/importance")
def importance():
    rows = _read_csv(IMPORTANCE_PATH)
    return {"features": rows[:20]}


@app.get("/")
def root():
    return {"service": "SmartMove API", "docs": "/docs", "health": "/api/health"}
