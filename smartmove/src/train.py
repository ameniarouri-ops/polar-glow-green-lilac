import json
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.inspection import permutation_importance
from sklearn.metrics import f1_score
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .config import MODELS_DIR, N_SPLITS, RESULTS_DIR, SEED
from .data_loader import load_split
from .evaluate import evaluate_models
from .models import get_search_spaces


def train_models(X_train, y_train, subjects):
    """Tune each model on training subjects, then fit its best version."""
    grouped_cv = GroupKFold(n_splits=N_SPLITS)
    fitted_models = {}
    search_rows = []

    for name, (pipeline, parameter_grid) in get_search_spaces().items():
        search = GridSearchCV(
            pipeline,
            parameter_grid,
            cv=grouped_cv,
            scoring="f1_macro",
            n_jobs=1,
            refit=False,
        )
        start = time.perf_counter()
        search.fit(X_train, y_train, groups=subjects)
        search_time = time.perf_counter() - start

        model = clone(pipeline).set_params(**search.best_params_)
        start = time.perf_counter()
        model.fit(X_train, y_train)
        fit_time = time.perf_counter() - start
        joblib.dump(model, MODELS_DIR / f"{name}_best.joblib")
        fitted_models[name] = model
        search_rows.append({
            "model": name,
            "cv_f1_macro": search.best_score_,
            "search_time_s": search_time,
            "training_time_s": fit_time,
            "best_params": json.dumps(search.best_params_, sort_keys=True),
        })
        (RESULTS_DIR / f"{name}_search.json").write_text(
            json.dumps({
                "best_score": float(search.best_score_),
                "best_params": search.best_params_,
            }, indent=2),
            encoding="utf-8",
        )
        print(
            f"{name}: grouped CV F1={search.best_score_:.4f}; "
            f"fit={fit_time:.2f}s; params={search.best_params_}",
            flush=True,
        )

    search_results = pd.DataFrame(search_rows)
    search_results.to_csv(RESULTS_DIR / "cv_search.csv", index=False)
    best_name = str(search_results.loc[
        search_results["cv_f1_macro"].idxmax(), "model"
    ])
    joblib.dump(fitted_models[best_name], MODELS_DIR / "best_model.joblib")
    (MODELS_DIR / "best_model.json").write_text(
        json.dumps({"model": best_name}, indent=2),
        encoding="utf-8",
    )
    return fitted_models, search_results, best_name


def run_feature_selection_study(model_name, best_model, X, y, subjects):
    """Compare four feature counts using the selected model and grouped CV."""
    grouped_cv = GroupKFold(n_splits=N_SPLITS)
    rows = []

    for feature_count in (561, 100, 50, 20):
        fold_scores = []
        fit_seconds = []
        inference_ms_per_sample = []
        for train_indices, valid_indices in grouped_cv.split(X, y, subjects):
            pipeline = Pipeline([
                ("scaler", StandardScaler()),
                ("select", SelectKBest(score_func=f_classif, k=feature_count)),
                ("clf", clone(best_model.named_steps["clf"])),
            ])
            start = time.perf_counter()
            pipeline.fit(X.iloc[train_indices], y.iloc[train_indices])
            fit_seconds.append(time.perf_counter() - start)

            valid_X = X.iloc[valid_indices]
            start = time.perf_counter()
            predictions = pipeline.predict(valid_X)
            prediction_seconds = time.perf_counter() - start
            fold_scores.append(f1_score(
                y.iloc[valid_indices], predictions, average="macro"
            ))
            inference_ms_per_sample.append(
                prediction_seconds * 1000 / len(valid_X)
            )

        rows.append({
            "model": model_name,
            "features": feature_count,
            "f1_macro": float(np.mean(fold_scores)),
            "cv_fit_time_s": float(np.sum(fit_seconds)),
            "inference_ms_per_sample": float(np.mean(inference_ms_per_sample)),
        })

    results = pd.DataFrame(rows)
    results.to_csv(RESULTS_DIR / "feature_selection.csv", index=False)
    return results


def get_permutation_importance(model, X, y, subjects):
    """Measure importance on one held-out subject fold from the training set."""
    train_indices, valid_indices = next(
        GroupKFold(n_splits=N_SPLITS).split(X, y, subjects)
    )
    validation_model = clone(model)
    validation_model.fit(X.iloc[train_indices], y.iloc[train_indices])
    importance = permutation_importance(
        validation_model,
        X.iloc[valid_indices],
        y.iloc[valid_indices],
        scoring="f1_macro",
        n_repeats=3,
        random_state=SEED,
        n_jobs=1,
    )
    results = pd.DataFrame({
        "feature": X.columns,
        "importance_mean": importance.importances_mean,
        "importance_std": importance.importances_std,
    }).sort_values("importance_mean", ascending=False)
    results.to_csv(RESULTS_DIR / "permutation_importance.csv", index=False)
    return results


def run_experiment():
    X_train, y_train, subjects = load_split("train")
    if X_train.isna().any().any():
        raise ValueError("Training data contains missing feature values")

    fitted_models, search_results, best_name = train_models(
        X_train, y_train, subjects
    )
    feature_results = run_feature_selection_study(
        best_name, fitted_models[best_name], X_train, y_train, subjects
    )
    importance_results = get_permutation_importance(
        fitted_models[best_name], X_train, y_train, subjects
    )

    print("\nFeature-selection study:")
    print(feature_results.to_string(index=False))
    print("\nTop permutation-importance features:")
    print(importance_results.head(10).to_string(index=False))

    # The official test split is loaded only after all model selection is done.
    X_test, y_test, _ = load_split("test")
    if X_test.isna().any().any():
        raise ValueError("Test data contains missing feature values")
    test_results = evaluate_models(
        fitted_models, X_test, y_test, search_results, best_name
    )
    return {
        "search_results": search_results,
        "feature_results": feature_results,
        "importance_results": importance_results,
        "test_results": test_results,
        "best_model": best_name,
    }


if __name__ == "__main__":
    run_experiment()
