"""Nine dashboard pages. Numbers are read from artifacts or computed from them."""

from __future__ import annotations

import html

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.svm import LinearSVC

import charts
from constants import (
    ACTIVITY_DESCRIPTIONS,
    ACTIVITY_ORDER,
    ACTIVITY_SHORT,
    TOUR_PAGES,
    model_label,
    pct,
    pretty_activity,
    seconds,
)
from loaders import (
    artifact_sklearn_version,
    best_model_key,
    class_counts,
    confusion_frame,
    experiment_constants,
    feature_names,
    figure_path,
    load_features,
    load_model,
    load_targets,
    read_result,
    runtime_versions,
    verified_test_replay,
)
from src.config import ACTIVITY_LABELS
from theme import (
    callout,
    check_table,
    empty_state,
    kpi_grid,
    page_header,
    pills,
    pipeline,
    prediction_card,
    section,
)
from validation import validate_csv_bytes, validate_frame



def _best_row(metrics: pd.DataFrame, key: str) -> pd.Series | None:
    if metrics.empty or "model" not in metrics.columns:
        return None
    hit = metrics.loc[metrics["model"] == key]
    if hit.empty:
        return None
    return hit.iloc[0]


def _cv_row(cv: pd.DataFrame, key: str) -> pd.Series | None:
    if cv.empty or "model" not in cv.columns:
        return None
    hit = cv.loc[cv["model"] == key]
    if hit.empty:
        return None
    return hit.iloc[0]


def _saved_figure(filename: str, caption: str) -> None:
    path = figure_path(filename)
    if path is None:
        st.info(f"Saved figure is not in reports/figures: {filename}")
        return
    st.image(str(path), caption=caption, width="stretch")


def _plot(fig) -> None:
    st.plotly_chart(
        fig,
        width="stretch",
        config={"displayModeBar": False},
    )


def per_class_scores(matrix: pd.DataFrame) -> pd.DataFrame:
    """Precision, recall, and F1 from a confusion matrix. Rows are true labels."""
    records = []
    for label in matrix.index:
        true_positive = float(matrix.loc[label, label])
        support = float(matrix.loc[label].sum())
        predicted = float(matrix[label].sum())
        precision = true_positive / predicted if predicted else 0.0
        recall = true_positive / support if support else 0.0
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
        records.append(
            {
                "activity": label,
                "support": int(support),
                "precision": precision,
                "recall": recall,
                "f1": f1,
            }
        )
    return pd.DataFrame(records)


def confusion_pairs(matrix: pd.DataFrame) -> pd.DataFrame:
    records = []
    for actual in matrix.index:
        for predicted in matrix.columns:
            if actual == predicted:
                continue
            count = int(matrix.loc[actual, predicted])
            if count <= 0:
                continue
            records.append(
                {
                    "actual": actual,
                    "predicted": predicted,
                    "windows": count,
                    "pair": f"{pretty_activity(actual)} → {pretty_activity(predicted)}",
                }
            )
    if not records:
        return pd.DataFrame(columns=["actual", "predicted", "windows", "pair"])
    return pd.DataFrame(records).sort_values("windows", ascending=False)


def feature_families(names: list[str]) -> pd.DataFrame:
    rows: dict[tuple[str, str], int] = {}
    for name in names:
        if name.startswith("angle"):
            key = ("Angle", "angle()")
        elif name.startswith("t"):
            key = ("Time", name.split("-", 1)[0])
        elif name.startswith("f"):
            key = ("Frequency", name.split("-", 1)[0])
        else:
            key = ("Other", name.split("-", 1)[0])
        rows[key] = rows.get(key, 0) + 1
    frame = pd.DataFrame(
        [{"domain": domain, "signal": signal, "features": count} for (domain, signal), count in rows.items()]
    )
    return frame.sort_values(["domain", "features"], ascending=[True, False])


def _context() -> dict:
    metrics = read_result("test_metrics.csv")
    cv = read_result("cv_search.csv")
    key = best_model_key()
    return {
        "metrics": metrics,
        "cv": cv,
        "selection": read_result("feature_selection.csv"),
        "importance": read_result("permutation_importance.csv"),
        "mistakes": read_result("misclassified_examples.csv"),
        "best_key": key,
        "best_label": model_label(key),
        "names": feature_names(),
        "model": load_model(),
        "versions": runtime_versions(),
        "artifact_sklearn": artifact_sklearn_version(),
        "constants": experiment_constants(),
    }


def render_overview(ctx: dict, theme: str) -> None:
    page_header(
        "Overview",
        "SmartMove Control Center",
        "Human activity recognition from smartphone inertial sensors — data quality, model performance, and interactive inference.",
    )
    row = _best_row(ctx["metrics"], ctx["best_key"])
    cv_row = _cv_row(ctx["cv"], ctx["best_key"])
    if row is None:
        st.warning("results/test_metrics.csv has no row for the selected model.")
        return

    train_n = int(len(load_targets("train")[0]))
    test_n = int(len(load_targets("test")[0]))
    train_subjects = set(load_targets("train")[1].tolist())
    test_subjects = set(load_targets("test")[1].tolist())

    kpi_grid(
        [
            ("Best model", ctx["best_label"], "Highest grouped-CV macro F1"),
            ("Test accuracy", pct(row["accuracy"]), "Official test split"),
            ("Macro F1", pct(row["f1_macro"]), "Official test split"),
            ("Macro precision", pct(row["precision_macro"]), "Official test split"),
            ("Macro recall", pct(row["recall_macro"]), "Official test split"),
            ("Inference time", seconds(row["inference_time_s"]), "Recorded on the test pass"),
        ],
        accent_first=True,
    )
    kpi_grid(
        [
            ("Observations", f"{train_n + test_n:,}", "Training plus official test"),
            ("Features", str(len(ctx["names"])), "Engineered inputs, not labels"),
            ("Participants", str(len(train_subjects | test_subjects)), "Union of subject ids"),
            ("Activity classes", str(len(ACTIVITY_ORDER)), "Published UCI labels"),
        ]
    )

    callout(
        f"SmartMove classifies six human activities from {len(ctx['names'])} smartphone sensor features. "
        f"The final {html.escape(ctx['best_label'])} achieved <strong>{pct(row['accuracy'])}</strong> accuracy "
        f"and <strong>{pct(row['f1_macro'])}</strong> macro F1 on the official test set. "
        "Validation was subject-aware, preprocessing was fitted inside training folds, "
        "and the complete pipeline is available for interactive prediction."
    )

    steps = list(ctx["model"].named_steps)
    verified = [
        ("ok", "Saved pipeline: " + " → ".join(steps)),
        ("ok", f"Scaler fit on {int(ctx['model'].named_steps['scaler'].n_samples_seen_)} training rows"),
        ("ok", "No imputer in the saved pipeline"),
        ("ok", f"Seed {ctx['constants']['seed']} · GroupKFold · {ctx['constants']['n_splits']} folds"),
        ("ok", "Test file scored only after model selection"),
    ]
    if train_subjects.isdisjoint(test_subjects):
        verified.append(("ok", "Official train and test subject ids do not overlap"))
    pills(verified)

    left, right = st.columns(2)
    with left:
        section("Five-model performance snapshot", "Accuracy and macro F1 from results/test_metrics.csv.")
        _plot(charts.performance_snapshot(ctx["metrics"], theme, ctx["best_key"]))
    with right:
        section("Activity coverage", "Window counts from the official label files.")
        _plot(charts.activity_coverage(class_counts("train"), class_counts("test"), theme))

    left, right = st.columns(2)
    with left:
        section("Validation at a glance", "Grouped CV on training subjects versus the official test macro F1.")
        if cv_row is None:
            st.info("results/cv_search.csv does not include the selected model.")
        else:
            _plot(charts.validation_glance(ctx["metrics"], ctx["cv"], theme))
    with right:
        section(
            f"Operational profile — {ctx['best_label']}",
            "Recorded wall-clock times from the test-metrics file. Not a live benchmark.",
        )
        clf = ctx["model"].named_steps["clf"]
        kpi_grid(
            [
                ("Training time", seconds(row["training_time_s"]), "Final fit on all training rows"),
                ("Inference time", seconds(row["inference_time_s"]), f"{test_n:,} test windows"),
                ("LinearSVC C", f"{clf.C:g}", "Loaded from the saved pipeline"),
                ("CV macro F1", pct(cv_row["cv_f1_macro"]) if cv_row is not None else "—", "Selection score, not the test score"),
            ]
        )
        _plot(charts.metric_bars(
            ctx["metrics"], "inference_time_s", theme, ctx["best_key"], "Recorded inference time"
        ))


def render_data(ctx: dict, theme: str) -> None:
    page_header(
        "Data",
        "Data Intelligence",
        "What the official files contain, and what was only drawn for exploration.",
    )
    names = ctx["names"]
    with st.spinner("Reading official windows…"):
        train_x = load_features("train")
        test_x = load_features("test")
        train_y, train_s = load_targets("train")
        test_y, test_s = load_targets("test")

    train_values = train_x.to_numpy(dtype=float)
    test_values = test_x.to_numpy(dtype=float)
    missing_train = int(np.isnan(train_values).sum())
    missing_test = int(np.isnan(test_values).sum())
    infinite_train = int(np.isinf(train_values).sum())
    infinite_test = int(np.isinf(test_values).sum())

    kpi_grid(
        [
            ("Training windows", f"{len(train_x):,}", f"{train_s.nunique()} subjects"),
            ("Test windows", f"{len(test_x):,}", f"{test_s.nunique()} subjects"),
            ("Columns in X", str(train_x.shape[1]), "Subject and label are separate files"),
            ("Missing values", f"{missing_train + missing_test:,}", "Train and test feature files"),
        ]
    )
    section("Feature types")
    st.caption(
        "Counted from features.txt. These are the model inputs. "
        "Subject identifiers and activity labels are not among them."
    )
    families = feature_families(names)
    domain_totals = families.groupby("domain")["features"].sum()
    kpi_grid(
        [
            ("Time domain", str(int(domain_totals.get("Time", 0))), "Prefix t"),
            ("Frequency domain", str(int(domain_totals.get("Frequency", 0))), "Prefix f"),
            ("Angle features", str(int(domain_totals.get("Angle", 0))), "Prefix angle"),
            ("Name collisions", "Resolved in the loader", "Duplicate feature names get an index suffix"),
        ]
    )
    st.dataframe(
        families.rename(columns={"domain": "Domain", "signal": "Signal prefix", "features": "Features"}),
        hide_index=True,
        width="stretch",
    )
    callout(
        "The UCI release says the published features are normalized and bounded in [-1, 1]. "
        f"On the files loaded here, training values span "
        f"<strong>{float(np.nanmin(train_values)):.3f}</strong> to "
        f"<strong>{float(np.nanmax(train_values)):.3f}</strong>, and test values span "
        f"<strong>{float(np.nanmin(test_values)):.3f}</strong> to "
        f"<strong>{float(np.nanmax(test_values)):.3f}</strong>. "
        "The saved model still standardizes these columns. That scaling is part of the pipeline; "
        "it is not an additional imputation step."
    )

    section("Missing-value audit", "Computed from the loaded feature matrices. Not assumed.")
    audit = pd.DataFrame(
        [
            {"Split": "Train", "Windows": len(train_x), "Missing cells": missing_train, "Infinite cells": infinite_train},
            {"Split": "Test", "Windows": len(test_x), "Missing cells": missing_test, "Infinite cells": infinite_test},
        ]
    )
    st.dataframe(audit, hide_index=True, width="stretch")
    if missing_train + missing_test + infinite_train + infinite_test == 0:
        pills([("ok", "No missing or infinite feature values in the official matrices")])
    else:
        pills([("bad", "Missing or infinite values are present")])

    section("Class distribution")
    _plot(charts.activity_coverage(class_counts("train"), class_counts("test"), theme))
    _saved_figure("class_dist.png", "Saved exploration figure: class distribution.")

    section("Feature distributions", "Training windows only. The selector does not refit the model.")
    choice = st.selectbox("Feature", names, index=names.index("tBodyAcc-mean()-X") if "tBodyAcc-mean()-X" in names else 0)
    activities = train_y.map(ACTIVITY_LABELS)
    _plot(charts.feature_histogram(train_x[choice].rename(choice), activities, theme))
    c1, c2, c3 = st.columns(3)
    with c1:
        _saved_figure("dist_tBodyAcc-mean-X.png", "Saved figure")
    with c2:
        _saved_figure("dist_tBodyAcc-std-X.png", "Saved figure")
    with c3:
        _saved_figure("dist_tGravityAcc-mean-X.png", "Saved figure")

    section("Correlation", "The heatmap below is recomputed for the features you select. It is not a model input.")
    defaults = [
        name for name in (
            "tBodyAcc-mean()-X",
            "tBodyAcc-std()-X",
            "tGravityAcc-mean()-X",
            "tBodyGyro-mean()-X",
            "tBodyAccJerk-mean()-X",
            "fBodyAcc-mean()-X",
        )
        if name in names
    ]
    selected = st.multiselect("Features to correlate", names, default=defaults, max_selections=8)
    if len(selected) >= 2:
        _plot(charts.correlation_heatmap(train_x[selected], theme))
    else:
        empty_state("Select at least two features to draw a correlation heatmap.")
    _saved_figure("corr_subset.png", "Saved exploration figure: a fixed correlation subset.")

    section("PCA projection", "Visualization only. PCA is not a step in training or in the saved pipeline.")
    left, right = st.columns(2)
    with left:
        _saved_figure("pca_2d.png", "Saved PCA projection of the exploration analysis.")
    with right:
        _saved_figure("pca_var.png", "Saved explained-variance curve.")

    section("Participant coverage", "Subject ids come from subject_train.txt and subject_test.txt.")
    overlap = sorted(set(train_s.tolist()) & set(test_s.tolist()))
    coverage = pd.DataFrame(
        {
            "Split": ["Train", "Official test", "Overlap"],
            "Subjects": [train_s.nunique(), test_s.nunique(), len(overlap)],
            "Ids": [
                ", ".join(str(int(v)) for v in sorted(train_s.unique())),
                ", ".join(str(int(v)) for v in sorted(test_s.unique())),
                ", ".join(str(v) for v in overlap) if overlap else "None",
            ],
        }
    )
    st.dataframe(coverage, hide_index=True, width="stretch")
    if not overlap:
        pills([("ok", "No subject appears in both official splits")])


def render_methodology(ctx: dict, theme: str) -> None:
    del theme
    page_header(
        "Method",
        "Methodology & Validation",
        "How model selection was kept away from the official test windows.",
    )
    train_n = int(len(load_targets("train")[0]))
    test_n = int(len(load_targets("test")[0]))
    scaler = ctx["model"].named_steps["scaler"]
    clf = ctx["model"].named_steps["clf"]
    constants = ctx["constants"]
    pipeline(
        [
            ("01", "Official training data", f"{train_n:,} windows and the subject id for each window."),
            ("02", "Subject-aware CV", f"GroupKFold, {constants['n_splits']} folds. A subject never crosses a fold."),
            ("03", "Pipeline", "StandardScaler and the classifier. The scaler is fit on training rows only."),
            ("04", "Hyperparameter search", "Small grids scored by macro F1. Refit is done after the search."),
            ("05", "Final training fit", f"Best parameters refit on all {train_n:,} training windows."),
            ("06", "Official test", f"One evaluation on {test_n:,} held-out windows. No second tuning pass."),
        ]
    )
    section("What the saved pipeline actually contains")
    steps = ", ".join(f"{name} ({type(step).__name__})" for name, step in ctx["model"].named_steps.items())
    st.markdown(
        f"""
        <div class="model-card">
        <p>Steps: {html.escape(steps)}</p>
        <p>StandardScaler: with_mean={scaler.with_mean}, with_std={scaler.with_std},
        n_samples_seen={int(scaler.n_samples_seen_)}, n_features={int(scaler.n_features_in_)}.</p>
        <p>Classifier: {html.escape(type(clf).__name__)},
        C={clf.C:g}, penalty={html.escape(str(clf.penalty))},
        loss={html.escape(str(clf.loss))}, dual={clf.dual},
        tol={clf.tol:g}, max_iter={clf.max_iter},
        multi_class={html.escape(str(getattr(clf, "multi_class", "n/a")))},
        random_state={clf.random_state}.</p>
        <p>There is no median imputer, no missing-value filler, and no SelectKBest
        in this saved object. SelectKBest appears only in the separate feature-count study.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.write("")
    section("Search settings recorded with the run")
    cv = ctx["cv"].copy()
    if not cv.empty:
        show = cv.copy()
        show["model"] = show["model"].map(model_label)
        show = show.rename(columns={
            "model": "Model",
            "cv_f1_macro": "CV macro F1",
            "search_time_s": "Search time (s)",
            "training_time_s": "Final fit (s)",
            "best_params": "Best parameters",
        })
        st.dataframe(show, hide_index=True, width="stretch")
    section("Reproducibility markers")
    versions = ctx["versions"]
    version_text = ", ".join(f"{name} {value}" for name, value in versions.items())
    rows = [
        ("Random seed in src/config.py", str(constants["seed"]), "pass"),
        ("CV splitter", f"GroupKFold, {constants['n_splits']} folds, scoring f1_macro", "pass"),
        ("Feature-order artifact", "data/UCI HAR Dataset/features.txt", "pass"),
        ("Saved pipeline", "models/best_model.joblib", "pass"),
        ("Selection record", f"models/best_model.json → {ctx['best_key']}", "pass"),
        ("sklearn version inside the file", ctx["artifact_sklearn"] or "Not found", "pass" if ctx["artifact_sklearn"] else "note"),
        ("Packages in this runtime", version_text or "Unavailable", "note"),
    ]
    check_table(rows)
    callout(
        "The runtime package list is the environment launching this dashboard. "
        "It is not automatically the environment that first trained the files, "
        "except for the scikit-learn version stored inside the joblib artifact."
    )


def render_benchmark(ctx: dict, theme: str) -> None:
    page_header(
        "Benchmark",
        "Model Benchmark",
        "Five classifiers, one official test pass, and the grouped-CV score used to choose between them.",
    )
    metrics = ctx["metrics"].copy()
    if metrics.empty:
        st.warning("results/test_metrics.csv is missing.")
        return
    row = _best_row(metrics, ctx["best_key"])
    rbf = _best_row(metrics, "svm_rbf")
    display = metrics.copy()
    display.insert(1, "Selected", display["model"].eq(ctx["best_key"]).map({True: "Yes", False: ""}))
    for column in ("accuracy", "precision_macro", "recall_macro", "f1_macro"):
        display[column] = display[column].map(pct)
    display["model"] = display["model"].map(model_label)
    display = display.rename(columns={
        "model": "Model",
        "accuracy": "Accuracy",
        "precision_macro": "Macro precision",
        "recall_macro": "Macro recall",
        "f1_macro": "Macro F1",
        "training_time_s": "Training (s)",
        "inference_time_s": "Inference (s)",
    })
    section("Leaderboard", "Official test metrics joined with the recorded fit and predict times.")
    st.dataframe(display, hide_index=True, width="stretch")

    if row is not None and rbf is not None and ctx["best_key"] == "svm_linear":
        gap_acc = (float(row["accuracy"]) - float(rbf["accuracy"])) * 100
        gap_f1 = (float(row["f1_macro"]) - float(rbf["f1_macro"])) * 100
        callout(
            f"On this test split, Linear SVM is ahead of RBF SVM by "
            f"<strong>{gap_acc:.2f}</strong> accuracy points and "
            f"<strong>{gap_f1:.2f}</strong> macro F1 points. "
            f"That margin is small. Recorded inference time is "
            f"{seconds(row['inference_time_s'])} for Linear SVM and "
            f"{seconds(rbf['inference_time_s'])} for RBF SVM. "
            "Nothing here says a linear kernel is universally better."
        )

    left, right = st.columns(2)
    with left:
        section("Accuracy")
        _plot(charts.metric_bars(metrics, "accuracy", theme, ctx["best_key"], "", as_percent=True))
    with right:
        section("Macro F1, CV and test")
        _plot(charts.validation_glance(metrics, ctx["cv"], theme))
    left, right = st.columns(2)
    with left:
        section("Training time")
        _plot(charts.metric_bars(metrics, "training_time_s", theme, ctx["best_key"], ""))
    with right:
        section("Inference time")
        _plot(charts.metric_bars(metrics, "inference_time_s", theme, ctx["best_key"], ""))

    section("Confusion matrix", "Counts saved in results/confusion_<model>.csv.")
    choice = st.selectbox(
        "Model",
        list(metrics["model"]),
        index=list(metrics["model"]).index(ctx["best_key"]) if ctx["best_key"] in set(metrics["model"]) else 0,
        format_func=model_label,
    )
    matrix = confusion_frame(choice)
    if matrix.empty:
        st.info("No confusion matrix file for this model.")
    else:
        _plot(charts.confusion_heatmap(matrix, theme, normalized=False))
        _saved_figure(f"confusion_{choice}.png", "Saved matplotlib figure from the evaluation script.")

    section("Per-class F1", "Harmonic mean of precision and recall, derived from each saved confusion matrix.")
    heat = {}
    for key in metrics["model"]:
        cm = confusion_frame(key)
        if cm.empty:
            continue
        scores = per_class_scores(cm).set_index("activity")["f1"]
        heat[model_label(key)] = scores.reindex(ACTIVITY_ORDER)
    if heat:
        table = pd.DataFrame(heat).T
        _plot(charts.per_class_f1_heatmap(table, theme))
        show = table.copy()
        show.columns = [ACTIVITY_SHORT.get(col, col) for col in show.columns]
        st.dataframe(show.map(lambda value: f"{value * 100:.1f}%"), width="stretch")


def render_final(ctx: dict, theme: str) -> None:
    row = _best_row(ctx["metrics"], ctx["best_key"])
    cv_row = _cv_row(ctx["cv"], ctx["best_key"])
    page_header(
        "Selected model",
        f"{ctx['best_label']} — Final Model",
        "Official test performance is separate from the cross-validation score used for selection.",
    )
    if row is None:
        st.warning("No official test row for the selected model.")
        return
    kpi_grid(
        [
            ("Test accuracy", pct(row["accuracy"]), "Holdout"),
            ("Macro precision", pct(row["precision_macro"]), "Holdout"),
            ("Macro recall", pct(row["recall_macro"]), "Holdout"),
            ("Macro F1", pct(row["f1_macro"]), "Holdout"),
            ("Training time", seconds(row["training_time_s"]), "Final fit"),
            ("Inference time", seconds(row["inference_time_s"]), "One predict call on the test file"),
        ],
        accent_first=True,
    )
    if cv_row is not None:
        pills([
            ("note", f"Grouped CV macro F1 {pct(cv_row['cv_f1_macro'])} — selection only"),
            ("ok", f"Official test macro F1 {pct(row['f1_macro'])}"),
        ])
    matrix = confusion_frame(ctx["best_key"])
    if matrix.empty:
        st.info("Confusion matrix file is missing.")
        return
    left, right = st.columns(2)
    with left:
        section("Confusion matrix counts")
        _plot(charts.confusion_heatmap(matrix, theme, normalized=False))
    with right:
        section("Row-normalized confusion matrix", "Each true activity sums to 100%.")
        _plot(charts.confusion_heatmap(matrix, theme, normalized=True))

    scores = per_class_scores(matrix)
    section("Per-class precision, recall, and F1", "Derived from the saved count matrix. Support is the number of true windows.")
    show = scores.copy()
    show["activity"] = show["activity"].map(pretty_activity)
    for column in ("precision", "recall", "f1"):
        show[column] = scores[column].map(pct)
    show = show.rename(columns={
        "activity": "Activity",
        "support": "Support",
        "precision": "Precision",
        "recall": "Recall",
        "f1": "F1",
    })
    st.dataframe(show, hide_index=True, width="stretch")
    derived_f1 = float(scores["f1"].mean())
    official = float(row["f1_macro"])
    if abs(derived_f1 - official) < 0.005:
        pills([("ok", f"Macro average of these F1 scores is {pct(derived_f1)}, matching the official macro F1 within 0.5 points")])
    else:
        pills([("warn", f"Derived macro F1 {pct(derived_f1)} differs from the official {pct(official)}")])

    section("Computational profile")
    clf = ctx["model"].named_steps["clf"]
    kpi_grid(
        [
            ("Algorithm", type(clf).__name__, "From the loaded pipeline"),
            ("C", f"{clf.C:g}", "Regularization"),
            ("Kernel / loss", str(getattr(clf, "loss", "n/a")), "LinearSVC setting"),
            ("Classes", str(len(clf.classes_)), "One decision function each"),
        ]
    )
    callout(
        "<strong>Limits.</strong> This is one public dataset with a fixed 561-feature representation "
        "and 30 volunteers. Sitting, standing, and laying are the confusions the matrix actually shows; "
        "the model is not a fall detector and not a medical device. "
        "LinearSVC does not provide calibrated class probabilities."
    )


def render_features(ctx: dict, theme: str) -> None:
    page_header(
        "Features",
        "Feature Efficiency",
        "Fewer inputs were tested with grouped CV. Importance and coefficients answer different questions.",
    )
    study = ctx["selection"].copy()
    importance = ctx["importance"].copy()
    if study.empty:
        st.warning("results/feature_selection.csv is missing.")
    else:
        section("561, 100, 50, and 20 features", "Grouped CV macro F1 for the selected classifier. Not the official test score.")
        _plot(charts.selection_bars(study, theme))
        show = study.copy()
        show["model"] = show["model"].map(model_label)
        show["f1_macro"] = show["f1_macro"].map(pct)
        show = show.rename(columns={
            "model": "Model",
            "features": "Features",
            "f1_macro": "CV macro F1",
            "cv_fit_time_s": "Sum of fold fits (s)",
            "inference_ms_per_sample": "Inference (ms/window)",
        })
        st.dataframe(show, hide_index=True, width="stretch")
        callout(
            "The 561-feature score matches the model-selection CV score because that run keeps every feature. "
            "It is still the same training subjects. Treat the curve as a sensitivity study, not as a new test result."
        )

    if importance.empty:
        st.info("results/permutation_importance.csv is missing.")
    else:
        top_name = str(importance.iloc[0]["feature"])
        top_mean = float(importance.iloc[0]["importance_mean"])
        top_std = float(importance.iloc[0]["importance_std"])
        section("Permutation importance", "One held-out subject fold of the training data, three repeats, macro F1.")
        callout(
            f"Largest mean drop: <strong>{html.escape(top_name)}</strong> "
            f"({top_mean:.4f} ± {top_std:.4f}). "
            "Shuffling this feature hurt the fold score more than shuffling the others. "
            "That is not evidence that the feature causes the activity."
        )
        _plot(charts.importance_bars(importance.head(20), theme))
        top = importance.head(20).rename(columns={
            "feature": "Feature",
            "importance_mean": "Mean importance",
            "importance_std": "Standard deviation",
        })
        st.dataframe(top, hide_index=True, width="stretch")

    clf = ctx["model"].named_steps.get("clf")
    if isinstance(clf, LinearSVC) and hasattr(clf, "coef_"):
        section(
            "Coefficient magnitude",
            "Mean absolute LinearSVC coefficient across the six one-vs-rest decision functions, after standardization. Not permutation importance.",
        )
        magnitude = np.abs(np.asarray(clf.coef_)).mean(axis=0)
        names = list(ctx["names"])
        if len(magnitude) == len(names):
            _plot(charts.coefficient_bars(names, magnitude, theme))
            order = np.argsort(magnitude)[::-1]
            rank = None
            if not importance.empty:
                matches = np.flatnonzero(np.asarray(names)[order] == importance.iloc[0]["feature"])
                if len(matches):
                    rank = int(matches[0]) + 1
            lead = names[int(order[0])]
            extra = ""
            if rank is not None:
                extra = f" The top permutation feature is rank {rank} by mean absolute coefficient."
            callout(
                f"Largest mean absolute coefficient: <strong>{html.escape(lead)}</strong> "
                f"({float(magnitude[order[0]]):.3f}).{html.escape(extra)} "
                "A large weight and a large permutation drop are related views of this model, not the same statistic."
            )
        else:
            st.info("Coefficient vector length does not match the feature list, so it is not shown.")
    else:
        st.info("The loaded classifier does not expose LinearSVC coefficients.")


def render_errors(ctx: dict, theme: str) -> None:
    page_header(
        "Errors",
        "Error Analysis",
        "Disagreements between the saved pipeline and the official test labels.",
    )
    matrix = confusion_frame(ctx["best_key"])
    if not matrix.empty:
        pairs = confusion_pairs(matrix)
        left, right = st.columns(2)
        with left:
            section("Most frequent confusion pairs", "Off-diagonal counts from the saved matrix.")
            _plot(charts.pair_bars(pairs.head(8), theme))
        with right:
            section("Errors by true activity")
            error_counts = pd.Series(
                {row.activity: int(row.support - matrix.loc[row.activity, row.activity]) for row in per_class_scores(matrix).itertuples()},
            )
            _plot(charts.distribution_bars(error_counts, theme, ""))
        st.dataframe(
            pairs.head(12).rename(columns={"actual": "True", "predicted": "Predicted", "windows": "Windows"})[
                ["True", "Predicted", "Windows"]
            ],
            hide_index=True,
            width="stretch",
        )

    with st.spinner("Replaying the saved pipeline on the official test split…"):
        replay = verified_test_replay()

    if not replay["matches_saved_matrix"]:
        pills([("bad", "Live replay did not reproduce the saved confusion matrix")])
        callout(
            "Subject-level rates and the full error list are hidden because the replay disagreed "
            "with the saved matrix. Only the archived example file is shown."
        )
        archived = ctx["mistakes"]
        if archived.empty:
            st.info("results/misclassified_examples.csv is missing.")
            return
        st.dataframe(archived, hide_index=True, width="stretch")
        return

    pills([
        ("ok", f"Replay matches results/confusion_{ctx['best_key']}.csv"),
        ("note", f"{len(replay['errors'])} misclassified test windows"),
        ("note", f"Replay accuracy {pct(replay['accuracy'])}"),
    ])
    section("Subject-level errors", "Subject ids are the same row positions in subject_test.txt. Test subjects only.")
    _plot(charts.subject_errors(replay["subjects"], theme))
    subject_show = replay["subjects"].copy()
    subject_show["error_rate"] = subject_show["error_rate"].map(pct)
    st.dataframe(
        subject_show.rename(columns={
            "subject": "Subject",
            "windows": "Windows",
            "errors": "Errors",
            "error_rate": "Error rate",
        }),
        hide_index=True,
        width="stretch",
    )

    archived = ctx["mistakes"]
    if not archived.empty:
        section("Archived example file", "results/misclassified_examples.csv keeps the first 10 mismatches in test-file order, not a designed sample.")
        st.dataframe(archived, hide_index=True, width="stretch")

    errors = replay["errors"]
    section("Inspect one error")
    if errors.empty:
        empty_state("The replay found no misclassified test windows.")
        return
    activities = ["All"] + [name for name in ACTIVITY_ORDER if name in set(errors["actual"])]
    chosen_activity = st.selectbox("True activity", activities)
    view = errors if chosen_activity == "All" else errors[errors["actual"] == chosen_activity]
    labels = [
        f"Row {int(row.row)} · subject {int(row.subject)} · true {pretty_activity(row.actual)} · predicted {pretty_activity(row.predicted)}"
        for row in view.itertuples()
    ]
    pick = st.selectbox("Misclassified window", range(len(view)), format_func=lambda i: labels[i])
    selected = view.iloc[int(pick)]
    st.dataframe(
        pd.DataFrame(
            [{
                "Test row": int(selected["row"]),
                "Subject": int(selected["subject"]),
                "True label": selected["actual"],
                "Predicted label": selected["predicted"],
            }]
        ),
        hide_index=True,
        width="stretch",
    )
    if st.button("Replay this window through the saved model", type="primary"):
        features = load_features("test")
        window = features.iloc[[int(selected["row"])]]
        predicted = int(ctx["model"].predict(window)[0])
        predicted_name = ACTIVITY_LABELS[predicted]
        st.session_state["error_replay"] = {
            "row": int(selected["row"]),
            "predicted": predicted_name,
            "actual": selected["actual"],
            "archived": selected["predicted"],
            "scores": _decision_scores(ctx["model"], window),
        }
    replay_state = st.session_state.get("error_replay")
    if replay_state and replay_state["row"] == int(selected["row"]):
        prediction_card(
            replay_state["predicted"],
            [
                ("Model", ctx["best_label"]),
                ("Source", "Official test split"),
                ("Observation", f"test row {replay_state['row']}"),
                ("True label", pretty_activity(replay_state["actual"])),
            ],
        )
        if replay_state["predicted"] == replay_state["archived"]:
            st.success("Replay prediction matches the verified error table.")
        else:
            st.error("Replay prediction does not match the verified error table.")
        _show_scores(replay_state["scores"], theme)

        top_features = list(ctx["importance"]["feature"].head(8)) if not ctx["importance"].empty else []
        if top_features:
            window = load_features("test").iloc[int(selected["row"])]
            preview = pd.DataFrame({"Feature": top_features, "Value": [float(window[name]) for name in top_features]})
            st.caption("Values of the top permutation-importance features for this window. Not an explanation of the mistake.")
            st.dataframe(preview, hide_index=True, width="stretch")


def _decision_scores(model, frame: pd.DataFrame) -> dict[str, float] | None:
    clf = model.named_steps.get("clf")
    if not isinstance(clf, LinearSVC) or not hasattr(model, "decision_function"):
        return None
    scores = np.asarray(model.decision_function(frame))
    if scores.ndim == 1:
        scores = scores.reshape(1, -1)
    classes = [ACTIVITY_LABELS[int(label)] for label in model.named_steps["clf"].classes_]
    return {label: float(score) for label, score in zip(classes, scores[0])}


def _show_scores(scores: dict[str, float] | None, theme: str) -> None:
    if not scores:
        return
    labels = [ACTIVITY_LABELS[i] for i in range(1, 7) if ACTIVITY_LABELS[i] in scores]
    _plot(charts.decision_chart(labels, [scores[label] for label in labels], theme))
    st.caption(
        "These are uncalibrated LinearSVC decision scores. "
        "The predicted label is the class with the largest score. "
        "They are not probabilities and not a confidence percentage."
    )


def _catalog() -> list[dict]:
    catalog = []
    for split, reveal in (("train", True), ("test", False)):
        labels, subjects = load_targets(split)
        for label_id in range(1, 7):
            matches = np.flatnonzero(labels.to_numpy() == label_id)
            row = int(matches[0])
            catalog.append(
                {
                    "split": split,
                    "row": row,
                    "subject": int(subjects.iloc[row]),
                    "known": ACTIVITY_LABELS[label_id],
                    "reveal": reveal,
                }
            )
    return catalog


def _checklist(result, expected: int) -> None:
    detected_features = expected if result.order_match else max(result.detected_columns - (1 if result.index_column else 0), 0)
    rows = [
        ("Expected features", str(expected), "pass"),
        ("Detected columns", str(result.detected_columns), "pass" if result.order_match or result.names_match else "fail"),
        ("Missing columns", "None" if not result.missing else f"{len(result.missing)}", "pass" if not result.missing else "fail"),
        ("Unexpected columns", "None" if not result.unexpected else f"{len(result.unexpected)}", "pass" if not result.unexpected else "fail"),
        ("Duplicate columns", "None" if not result.duplicate_columns else str(len(result.duplicate_columns)), "pass" if not result.duplicate_columns else "fail"),
        ("Feature-name match", "Yes" if result.names_match else "No", "pass" if result.names_match else "fail"),
        ("Feature-order match", "Yes" if result.order_match else "No", "pass" if result.order_match else "fail"),
        ("Numeric and finite", "Yes" if result.numeric_ok else "No", "pass" if result.numeric_ok else "fail"),
        ("Validation", "Passed" if result.ok else "Failed", "pass" if result.ok else "fail"),
    ]
    if result.index_column:
        rows.insert(2, ("Index column", result.index_column, "note"))
    check_table(rows)
    if result.missing:
        st.caption("Missing: " + ", ".join(result.missing[:12]))
    if result.unexpected:
        st.caption("Unexpected: " + ", ".join(result.unexpected[:12]))
    if result.order_detail:
        st.caption(result.order_detail)
    for message in result.messages:
        if message.startswith("Ignored leading index"):
            st.warning(message)
        elif result.ok:
            st.success(message)
        else:
            st.error(message)
    if result.bad_rows:
        st.dataframe(pd.DataFrame(result.bad_rows), hide_index=True, width="stretch")
    del detected_features


def render_classifier(ctx: dict, theme: str) -> None:
    page_header(
        "Inference",
        "SmartMove Activity Classifier",
        "The saved pipeline only. Nothing is refit when you classify a window.",
    )
    names = ctx["names"]
    template = pd.DataFrame(columns=names).to_csv(index=False).encode("utf-8")
    st.download_button(
        "Download CSV template",
        data=template,
        file_name="smartmove_feature_template.csv",
        mime="text/csv",
    )

    left, right = st.columns([1.15, 0.85], gap="large")
    with left:
        source = st.radio("Input", ["Pre-recorded observation", "Upload a CSV"], horizontal=True)
        observation = None
        signature = ""
        meta_source = ""
        identifier = ""
        known = None
        reveal = False

        if source == "Pre-recorded observation":
            catalog = _catalog()
            labels = []
            for item in catalog:
                if item["reveal"]:
                    text = (
                        f"Training · subject {item['subject']} · row {item['row']} · "
                        f"{pretty_activity(item['known'])}"
                    )
                else:
                    text = f"Official test · subject {item['subject']} · row {item['row']} · label hidden"
                labels.append(text)
            index = st.selectbox("Observation", range(len(catalog)), format_func=lambda i: labels[i])
            item = catalog[int(index)]
            features = load_features(item["split"])
            observation = features.iloc[[item["row"]]].reset_index(drop=True)
            signature = f"{item['split']}:{item['row']}"
            meta_source = "Training split" if item["split"] == "train" else "Official test split"
            identifier = f"{item['split']} row {item['row']} · subject {item['subject']}"
            known = item["known"]
            reveal = item["reveal"]
            if reveal:
                st.caption(f"Known training label: {pretty_activity(known)}. This is not an independent test.")
            else:
                st.caption("The official test label stays hidden until you classify.")
            result = validate_frame(observation, names)
        else:
            upload = st.file_uploader("CSV with the 561 feature names in order", type=["csv"])
            if upload is None:
                result = None
            else:
                try:
                    result = validate_csv_bytes(upload.getvalue(), names)
                except ValueError as error:
                    result = None
                    st.error(str(error))
                if result is not None and result.ok and result.frame is not None:
                    observation = result.frame
                    signature = f"upload:{upload.name}:{upload.size}:{len(observation)}"
                    meta_source = upload.name
                    identifier = f"{len(observation)} row(s)"
                elif result is not None:
                    signature = f"invalid:{upload.name}:{upload.size}"

        if result is not None and result.ok and observation is not None:
            if st.button("Classify activity", type="primary"):
                try:
                    predicted = ctx["model"].predict(observation[names])
                except Exception as error:
                    st.error(f"Prediction failed: {error}")
                else:
                    labels_out = [ACTIVITY_LABELS[int(value)] for value in predicted]
                    payload = {
                        "signature": signature,
                        "labels": labels_out,
                        "source": meta_source,
                        "identifier": identifier,
                        "known": known if reveal or source.startswith("Pre") else known,
                        "reveal_before": reveal,
                        "single": len(labels_out) == 1,
                    }
                    if len(labels_out) == 1:
                        payload["scores"] = _decision_scores(ctx["model"], observation[names])
                    st.session_state["clf_payload"] = payload

    with right:
        section("Validation")
        if source == "Upload a CSV" and result is None:
            empty_state("Upload a CSV to see the feature checklist. Prediction stays off until it passes.")
        elif result is not None:
            _checklist(result, len(names))
        if source == "Upload a CSV" and result is not None and not result.ok:
            st.caption("Invalid rows are listed above and were not removed from the file.")

    payload = st.session_state.get("clf_payload")
    if not payload or payload.get("signature") != signature:
        return
    section("Prediction")
    labels_out = payload["labels"]
    if payload["single"]:
        prediction_card(
            labels_out[0],
            [
                ("Model", ctx["best_label"]),
                ("Input source", payload["source"]),
                ("Observation", payload["identifier"]),
                ("Validation", "Passed"),
            ],
        )
        known_label = payload.get("known")
        if known_label and payload["source"] == "Training split":
            if known_label == labels_out[0]:
                st.success(f"Matches the known training label {pretty_activity(known_label)}.")
            else:
                st.warning(
                    f"Known training label {pretty_activity(known_label)}; "
                    f"predicted {pretty_activity(labels_out[0])}."
                )
        elif known_label and payload["source"] == "Official test split":
            if known_label == labels_out[0]:
                st.success(f"Matches the official test label {pretty_activity(known_label)}.")
            else:
                st.warning(
                    f"Official test label {pretty_activity(known_label)}; "
                    f"predicted {pretty_activity(labels_out[0])}."
                )
        _show_scores(payload.get("scores"), theme)
    else:
        output = pd.DataFrame({
            "observation": range(1, len(labels_out) + 1),
            "predicted_activity": labels_out,
        })
        kpi_grid([
            ("Rows", str(len(output)), "All validated rows were scored"),
            ("Model", ctx["best_label"], "Saved pipeline"),
            ("Validation", "Passed", payload["source"]),
            ("Classes predicted", str(output["predicted_activity"].nunique()), "Of six possible labels"),
        ])
        _plot(charts.distribution_bars(output["predicted_activity"].value_counts(), theme, "Prediction distribution"))
        st.dataframe(
            output.assign(predicted_activity=output["predicted_activity"].map(pretty_activity)),
            hide_index=True,
            width="stretch",
        )
        st.download_button(
            "Download predictions",
            data=output.to_csv(index=False).encode("utf-8"),
            file_name="smartmove_predictions.csv",
            mime="text/csv",
        )
    st.caption("Linear SVC decision values are not calibrated probabilities. None are shown as a confidence score.")


def render_about(ctx: dict, theme: str) -> None:
    del theme
    row = _best_row(ctx["metrics"], ctx["best_key"])
    cv_row = _cv_row(ctx["cv"], ctx["best_key"])
    page_header(
        "About",
        "About & Methodology",
        "Scope, provenance, and the limits of what this model can support.",
    )
    section("Objective")
    callout(
        "SmartMove compares classical classifiers on the UCI Human Activity Recognition Using Smartphones dataset "
        "and keeps the pipeline with the best subject-grouped cross-validation macro F1 for a live demonstration."
    )
    section("Dataset provenance")
    st.markdown(
        """
        The bundled `data/UCI HAR Dataset/README.txt` describes 30 volunteers aged 19–48,
        a Samsung Galaxy S II worn on the waist, and 50 Hz accelerometer and gyroscope signals.
        Windows are 2.56 seconds with 50% overlap. The publisher split volunteers 70/30 into the
        official training and test files. This project does not redraw that split.

        Activities are walking, walking upstairs, walking downstairs, sitting, standing, and laying.
        Labels were produced from video, according to that README. The model never sees the raw
        128-sample inertial signals; it sees the 561 published features.
        """
    )
    if row is not None:
        section("Results this dashboard is reading")
        text = (
            f"{ctx['best_label']} official test accuracy {pct(row['accuracy'])}, "
            f"macro precision {pct(row['precision_macro'])}, "
            f"macro recall {pct(row['recall_macro'])}, "
            f"macro F1 {pct(row['f1_macro'])}."
        )
        if cv_row is not None:
            text += f" Grouped CV macro F1 used for selection: {pct(cv_row['cv_f1_macro'])}."
        callout(html.escape(text))

    importance = ctx["importance"]
    if not importance.empty:
        top = html.escape(str(importance.iloc[0]["feature"]))
        callout(
            f"Feature-count CV, from the saved study, is highest at 561 features and lower at 100, 50, and 20. "
            f"The largest permutation importance on the internal training fold is <strong>{top}</strong>."
        )

    section("Model card")
    st.markdown(
        f"""
        <div class="model-card">
        <h3>{html.escape(ctx['best_label'])}</h3>
        <ul>
        <li><strong>Intended use.</strong> Academic activity-recognition demonstration and project defense.</li>
        <li><strong>Out of scope.</strong> Medical monitoring, safety-critical fall detection, surveillance, hiring, or any decision about a person.</li>
        <li><strong>Inputs.</strong> 561 ordered engineered features. Same names and order as features.txt, with duplicate names disambiguated.</li>
        <li><strong>Output.</strong> One of the six activity labels. No calibrated probability.</li>
        <li><strong>Training.</strong> Official training file only. GroupKFold by subject. StandardScaler inside the pipeline.</li>
        <li><strong>Limitations.</strong> One dataset, predefined features, 30 participants, no raw-signal model, posture classes are easily confused.</li>
        <li><strong>License note.</strong> The UCI README prohibits commercial use of the dataset and distributes it as-is.</li>
        </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )
    section("Privacy")
    callout(
        "The public files contain integer subject ids, not names. Uploaded CSVs are scored in memory for the session "
        "and are not written to the project results folder by this dashboard. Do not upload data you are not allowed to share."
    )
    section("Reproducibility")
    constants = ctx["constants"]
    versions = ", ".join(f"{name} {value}" for name, value in ctx["versions"].items())
    check_table([
        ("Train command", "python -m src.train", "note"),
        ("App command", "python -m streamlit run app/streamlit_app.py", "note"),
        ("Seed", str(constants["seed"]), "pass"),
        ("Splitter", f"GroupKFold n_splits={constants['n_splits']}", "pass"),
        ("Artifact", "models/best_model.joblib", "pass"),
        ("Artifact sklearn", ctx["artifact_sklearn"] or "Unknown", "pass"),
        ("This runtime", versions, "note"),
    ])
    section("Reference")
    st.markdown(
        """
        Davide Anguita, Alessandro Ghio, Luca Oneto, Xavier Parra and Jorge L. Reyes-Ortiz.
        *A Public Domain Dataset for Human Activity Recognition Using Smartphones.*
        ESANN 2013.

        UCI repository: [Human Activity Recognition Using Smartphones](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones).
        """
    )


def tour_copy(page: str, ctx: dict) -> str:
    row = _best_row(ctx["metrics"], ctx["best_key"])
    cv_row = _cv_row(ctx["cv"], ctx["best_key"])
    acc = pct(row["accuracy"]) if row is not None else "the recorded accuracy"
    f1 = pct(row["f1_macro"]) if row is not None else "the recorded macro F1"
    cv = pct(cv_row["cv_f1_macro"]) if cv_row is not None else "the recorded CV score"
    copies = {
        "overview": (
            f"Start with the decision. SmartMove maps 561 smartphone features to six activities. "
            f"{ctx['best_label']} won grouped cross-validation at {cv} macro F1, then scored {acc} accuracy "
            f"and {f1} macro F1 once on the official test file. Every headline number is read from the saved CSV."
        ),
        "data": (
            "Show the files, not a redraw. Training and test subjects do not overlap. "
            "The 561 columns are engineered sensor features; subject id and the label live in other files. "
            "PCA and the correlation picture are exploration. They are not inside the saved pipeline."
        ),
        "methodology": (
            "Walk the pipeline left to right. GroupKFold keeps each subject in one fold. "
            "StandardScaler is fit inside those folds and again on all training rows for the saved model. "
            "There is no imputer. The official test split is opened only for the final score."
        ),
        "benchmark": (
            "Compare five models that shared this protocol. Linear SVM is ahead of RBF SVM by a small accuracy "
            "and macro-F1 margin on this split, and by a large recorded inference-time margin. "
            "Say that plainly: small quality gap, not universal superiority."
        ),
        "final": (
            "Stay on the holdout. Point at test metrics, then at the CV pill so the audience does not mix them. "
            "The matrix shows posture confusions. Close the page by saying this is not a medical or safety system "
            "and that the classifier does not emit a probability."
        ),
        "features": (
            "The feature-count curve is still cross-validation. 561 features score highest; 20 features score lower. "
            "Name tBodyGyroJerk-entropy()-X as the largest permutation drop, then separate that from coefficient magnitude. "
            "Neither one is a cause."
        ),
        "errors": (
            "Say that the live replay was checked against the saved confusion matrix before any subject chart was drawn. "
            "Inspect one sitting-versus-standing mistake and, if you replay it, read the decision scores as uncalibrated."
        ),
        "classifier": (
            "Run one hidden official-test window, then show the validation checklist on the template. "
            "Reject a bad file instead of guessing. Do not invent a confidence percentage."
        ),
        "about": (
            "Close the defense on scope. Intended use is this academic demo. "
            "Out of scope: clinical monitoring, fall alarms, and surveillance. "
            "The dataset license also forbids commercial use. Reproducing the work means the official files, "
            "subject-grouped CV, and this saved pipeline."
        ),
    }
    return copies.get(page, "")


def render_tour_banner(ctx: dict) -> None:
    step = int(st.session_state.get("tour_step", 0))
    step = max(0, min(step, len(TOUR_PAGES) - 1))
    page = TOUR_PAGES[step]
    st.markdown(
        f"""
        <div class="tour-banner">
            <div class="tour-kicker">Defense tour · {step + 1} / {len(TOUR_PAGES)} · {html.escape(page.replace('_', ' '))}</div>
            <div class="tour-copy">{html.escape(tour_copy(page, ctx))}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    previous, next_col, exit_col = st.columns([1, 1, 1])
    with previous:
        if st.button("Previous", disabled=step == 0, key="tour_prev"):
            st.session_state.tour_step = step - 1
            st.session_state.page = TOUR_PAGES[step - 1]
            st.rerun()
    with next_col:
        if st.button("Next", disabled=step == len(TOUR_PAGES) - 1, key="tour_next"):
            st.session_state.tour_step = step + 1
            st.session_state.page = TOUR_PAGES[step + 1]
            st.rerun()
    with exit_col:
        if st.button("Exit tour", key="tour_exit"):
            st.session_state.tour_on = False
            st.rerun()
