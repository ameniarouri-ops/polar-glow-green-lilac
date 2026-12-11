"""Cached readers for saved artifacts. Nothing here refits a model."""

from __future__ import annotations

import json
import re
from importlib.metadata import version

import joblib
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics import confusion_matrix

from src.config import (
    ACTIVITY_LABELS,
    DATA_DIR,
    FIG_DIR,
    MODELS_DIR,
    N_SPLITS,
    RESULTS_DIR,
    SEED,
)
from src.data_loader import load_feature_names, load_split


MODEL_PATH = MODELS_DIR / "best_model.joblib"


@st.cache_data(show_spinner=False)
def feature_names() -> list[str]:
    names = load_feature_names()
    if len(names) != 561 or len(set(names)) != 561:
        raise ValueError("features.txt did not produce 561 unique feature names.")
    return names


@st.cache_data(show_spinner=False)
def read_result(filename: str) -> pd.DataFrame:
    path = RESULTS_DIR / filename
    if not path.is_file():
        return pd.DataFrame()
    return pd.read_csv(path)


@st.cache_data(show_spinner=False)
def best_model_key() -> str:
    path = MODELS_DIR / "best_model.json"
    if not path.is_file():
        raise FileNotFoundError("models/best_model.json is missing.")
    payload = json.loads(path.read_text(encoding="utf-8"))
    key = payload.get("model")
    if not key:
        raise ValueError("models/best_model.json has no 'model' field.")
    return str(key)


@st.cache_resource(show_spinner=False)
def load_model():
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(f"Saved pipeline not found: {MODEL_PATH.name}")
    return joblib.load(MODEL_PATH)


@st.cache_data(show_spinner=False)
def artifact_sklearn_version() -> str | None:
    if not MODEL_PATH.is_file():
        return None
    data = MODEL_PATH.read_bytes()
    match = re.search(rb"_sklearn_version.{0,30}(\d+\.\d+\.\d+)", data)
    if not match:
        return None
    return match.group(1).decode("ascii")


def runtime_versions() -> dict[str, str]:
    packages = ("scikit-learn", "numpy", "pandas", "streamlit", "plotly", "joblib")
    found = {}
    for package in packages:
        try:
            found[package] = version(package)
        except Exception:
            continue
    return found


@st.cache_data(show_spinner=False)
def load_targets(split: str) -> tuple[pd.Series, pd.Series]:
    folder = DATA_DIR / split
    y = pd.read_csv(folder / f"y_{split}.txt", header=None).iloc[:, 0].astype(int)
    subjects = pd.read_csv(folder / f"subject_{split}.txt", header=None).iloc[:, 0].astype(int)
    if len(y) != len(subjects):
        raise ValueError(f"{split} labels and subject ids have different lengths.")
    return y, subjects


@st.cache_data(show_spinner=False)
def load_features(split: str) -> pd.DataFrame:
    frame, labels, _subjects = load_split(split)
    if list(frame.columns) != feature_names():
        raise ValueError(f"{split} feature order does not match features.txt.")
    if len(frame) != len(labels):
        raise ValueError(f"{split} features and labels have different lengths.")
    return frame


@st.cache_data(show_spinner=False)
def class_counts(split: str) -> pd.DataFrame:
    labels, _subjects = load_targets(split)
    counts = labels.map(ACTIVITY_LABELS).value_counts()
    order = [ACTIVITY_LABELS[i] for i in range(1, 7)]
    return pd.DataFrame(
        {
            "activity": order,
            "windows": [int(counts.get(name, 0)) for name in order],
        }
    )


@st.cache_data(show_spinner=False)
def confusion_frame(model_key: str) -> pd.DataFrame:
    path = RESULTS_DIR / f"confusion_{model_key}.csv"
    if not path.is_file():
        return pd.DataFrame()
    return pd.read_csv(path, index_col=0)


@st.cache_data(show_spinner=False)
def verified_test_replay() -> dict:
    """Replay the saved pipeline on the official test split and check the matrix.

    The returned errors are shown only when this replay reproduces
    results/confusion_<model>.csv exactly.
    """
    key = best_model_key()
    model = joblib.load(MODEL_PATH)
    features = load_features("test")
    labels, subjects = load_targets("test")
    if len(features) != len(labels):
        raise ValueError("Test features and labels are not aligned.")

    predicted = np.asarray(model.predict(features))
    actual = labels.to_numpy()
    label_ids = sorted(ACTIVITY_LABELS)
    label_names = [ACTIVITY_LABELS[i] for i in label_ids]
    live = confusion_matrix(actual, predicted, labels=label_ids)
    saved = confusion_frame(key)
    matches = False
    if not saved.empty and list(saved.index) == label_names and list(saved.columns) == label_names:
        matches = bool(np.array_equal(live, saved.to_numpy()))

    error_positions = np.flatnonzero(predicted != actual)
    errors = pd.DataFrame(
        {
            "row": error_positions.astype(int),
            "subject": subjects.iloc[error_positions].astype(int).to_numpy(),
            "actual": [ACTIVITY_LABELS[int(actual[i])] for i in error_positions],
            "predicted": [ACTIVITY_LABELS[int(predicted[i])] for i in error_positions],
        }
    )
    grouped = (
        pd.DataFrame(
            {
                "subject": subjects.astype(int),
                "incorrect": predicted != actual,
            }
        )
        .groupby("subject", as_index=False)
        .agg(windows=("incorrect", "size"), errors=("incorrect", "sum"))
    )
    grouped["error_rate"] = grouped["errors"] / grouped["windows"]
    return {
        "matches_saved_matrix": matches,
        "model": key,
        "accuracy": float((predicted == actual).mean()),
        "errors": errors,
        "subjects": grouped,
        "n_test": int(len(actual)),
    }


def figure_path(filename: str):
    path = FIG_DIR / filename
    return path if path.is_file() else None


def experiment_constants() -> dict[str, int]:
    return {"seed": SEED, "n_splits": N_SPLITS}
