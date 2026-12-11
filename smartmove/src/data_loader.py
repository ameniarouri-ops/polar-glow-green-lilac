import numpy as np
import pandas as pd

from .config import ACTIVITY_LABELS, DATA_DIR


def load_activity_labels():
    """Read and validate the numeric activity labels supplied with the data."""
    labels = pd.read_csv(
        DATA_DIR / "activity_labels.txt",
        sep=r"\s+",
        header=None,
        names=["label", "activity"],
    )
    result = dict(zip(labels["label"], labels["activity"]))
    if result != ACTIVITY_LABELS:
        raise ValueError("activity_labels.txt does not match the configured labels")
    return result


def load_feature_names():
    """Read features.txt and make duplicate names unique."""
    f = pd.read_csv(DATA_DIR / "features.txt", sep=r"\s+", header=None,
                    names=["idx", "name"])
    dup = f["name"].duplicated(keep=False)
    return list(np.where(dup, f["name"] + "_" + f["idx"].astype(str), f["name"]))


def load_split(split):
    """Load X, y, subject_id for 'train' or 'test'."""
    if split not in ("train", "test"):
        raise ValueError("split must be 'train' or 'test'")
    names = load_feature_names()
    X = pd.read_csv(DATA_DIR / split / f"X_{split}.txt", sep=r"\s+",
                    header=None, names=names)
    y = pd.read_csv(DATA_DIR / split / f"y_{split}.txt", header=None).iloc[:, 0]
    s = pd.read_csv(DATA_DIR / split / f"subject_{split}.txt", header=None).iloc[:, 0]
    if X.shape[1] != 561:
        raise ValueError(f"Expected 561 features, found {X.shape[1]}")
    if len(X) != len(y) or len(X) != len(s):
        raise ValueError("Features, labels, and subject IDs must have equal row counts")
    if not set(y.unique()).issubset(load_activity_labels()):
        raise ValueError("Labels contain an activity not listed in activity_labels.txt")
    return X, y, s