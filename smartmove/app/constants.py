"""Display constants and formatters. Metric values are never stored here."""

from __future__ import annotations

from src.config import ACTIVITY_LABELS

MODEL_NAMES = {
    "knn": "K-Nearest Neighbors",
    "logistic_regression": "Logistic Regression",
    "random_forest": "Random Forest",
    "svm_linear": "Linear SVM",
    "svm_rbf": "RBF SVM",
}

ACTIVITY_ORDER = [ACTIVITY_LABELS[i] for i in range(1, 7)]

ACTIVITY_COLORS = {
    "WALKING": "#3B82F6",
    "WALKING_UPSTAIRS": "#22D3EE",
    "WALKING_DOWNSTAIRS": "#2DD4BF",
    "SITTING": "#F59E0B",
    "STANDING": "#A78BFA",
    "LAYING": "#FB7185",
}

ACTIVITY_SHORT = {
    "WALKING": "Walking",
    "WALKING_UPSTAIRS": "Upstairs",
    "WALKING_DOWNSTAIRS": "Downstairs",
    "SITTING": "Sitting",
    "STANDING": "Standing",
    "LAYING": "Laying",
}

ACTIVITY_DESCRIPTIONS = {
    "WALKING": "The subject is walking on a level surface.",
    "WALKING_UPSTAIRS": "The subject is walking up a staircase.",
    "WALKING_DOWNSTAIRS": "The subject is walking down a staircase.",
    "SITTING": "The subject is in a seated position.",
    "STANDING": "The subject is standing upright.",
    "LAYING": "The subject is lying down.",
}

NAV_ITEMS = [
    ("overview", "Overview", ":material/space_dashboard:"),
    ("data", "Data Intelligence", ":material/dataset:"),
    ("methodology", "Methodology", ":material/account_tree:"),
    ("benchmark", "Model Benchmark", ":material/leaderboard:"),
    ("final", "Final Model", ":material/verified:"),
    ("features", "Feature Efficiency", ":material/tune:"),
    ("errors", "Error Analysis", ":material/troubleshoot:"),
    ("classifier", "Activity Classifier", ":material/sensors:"),
    ("about", "About", ":material/info:"),
]

TOUR_PAGES = [
    "overview",
    "data",
    "methodology",
    "benchmark",
    "final",
    "features",
    "errors",
    "classifier",
    "about",
]

PAGE_TITLES = {
    "overview": "SmartMove Control Center",
    "data": "Data Intelligence",
    "methodology": "Methodology & Validation",
    "benchmark": "Model Benchmark",
    "final": "Final Model",
    "features": "Feature Efficiency",
    "errors": "Error Analysis",
    "classifier": "SmartMove Activity Classifier",
    "about": "About & Methodology",
}


def pretty_activity(activity: str) -> str:
    return activity.replace("_", " ").title()


def pct(value: float) -> str:
    return f"{float(value) * 100:.2f}%"


def seconds(value: float) -> str:
    return f"{float(value):.3f} s"


def model_label(key: str) -> str:
    return MODEL_NAMES.get(key, key)
