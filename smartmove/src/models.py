from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.model_selection import GroupKFold, cross_val_score

from .config import SEED, N_SPLITS


def get_models():
    """Return one scaled pipeline for each model and SVM kernel."""
    return {
        "knn": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", KNeighborsClassifier()),
        ]),
        "logistic_regression": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=2000, random_state=SEED)),
        ]),
        "random_forest": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", RandomForestClassifier(random_state=SEED, n_jobs=-1)),
        ]),
        "svm_linear": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LinearSVC(
                random_state=SEED, max_iter=500, dual=False, tol=0.01
            )),
        ]),
        "svm_rbf": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", SVC(kernel="rbf", random_state=SEED)),
        ]),
    }


def cv_score(model, X, y, groups):
    """GroupKFold: windows from the same subject stay in the same fold."""
    gkf = GroupKFold(n_splits=N_SPLITS)
    scores = cross_val_score(model, X, y, groups=groups,
                             cv=gkf, scoring="f1_macro", n_jobs=-1)
    return scores.mean(), scores.std()


def get_search_spaces():
    """Small grids that are searched using grouped cross-validation."""
    models = get_models()
    grids = {
        "knn": {
            "clf__n_neighbors": [5, 11],
            "clf__weights": ["uniform", "distance"],
        },
        "logistic_regression": {"clf__C": [0.1, 1, 10]},
        "random_forest": {
            "clf__n_estimators": [50],
            "clf__max_depth": [None, 20],
        },
        "svm_linear": {"clf__C": [0.1, 1]},
        "svm_rbf": {
            "clf__C": [1, 10],
            "clf__gamma": ["scale"],
        },
    }
    return {name: (models[name], grid) for name, grid in grids.items()}
