import time

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from .config import ACTIVITY_LABELS, FIG_DIR, RESULTS_DIR


def evaluate_models(models, X_test, y_test, search_results, best_model_name):
    """Evaluate every fitted model once on the official test split."""
    labels = sorted(ACTIVITY_LABELS)
    label_names = [ACTIVITY_LABELS[label] for label in labels]
    metrics = []
    mistakes = []

    for name, model in models.items():
        start = time.perf_counter()
        predictions = model.predict(X_test)
        inference_time = time.perf_counter() - start

        metrics.append({
            "model": name,
            "accuracy": accuracy_score(y_test, predictions),
            "precision_macro": precision_score(
                y_test, predictions, average="macro", zero_division=0
            ),
            "recall_macro": recall_score(
                y_test, predictions, average="macro", zero_division=0
            ),
            "f1_macro": f1_score(y_test, predictions, average="macro"),
            "training_time_s": float(
                search_results.loc[
                    search_results["model"] == name, "training_time_s"
                ].iloc[0]
            ),
            "inference_time_s": inference_time,
        })

        matrix = confusion_matrix(y_test, predictions, labels=labels)
        matrix_frame = pd.DataFrame(
            matrix, index=label_names, columns=label_names
        )
        matrix_frame.to_csv(RESULTS_DIR / f"confusion_{name}.csv")

        plt.figure(figsize=(7, 6))
        sns.heatmap(
            matrix_frame,
            annot=True,
            fmt="d",
            cmap="Blues",
            xticklabels=label_names,
            yticklabels=label_names,
        )
        plt.xlabel("Predicted activity")
        plt.ylabel("True activity")
        plt.title(f"Confusion matrix: {name}")
        plt.tight_layout()
        plt.savefig(FIG_DIR / f"confusion_{name}.png", dpi=160)
        plt.close()

        if name == best_model_name:
            for index in range(len(y_test)):
                if y_test.iloc[index] != predictions[index]:
                    mistakes.append({
                        "row": index,
                        "actual": ACTIVITY_LABELS[int(y_test.iloc[index])],
                        "predicted": ACTIVITY_LABELS[int(predictions[index])],
                    })

    results = pd.DataFrame(metrics)
    results.to_csv(RESULTS_DIR / "test_metrics.csv", index=False)
    pd.DataFrame(mistakes[:10]).to_csv(
        RESULTS_DIR / "misclassified_examples.csv", index=False
    )
    print("\nOfficial test-set results:")
    print(results.to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    print(f"\nMisclassified examples for {best_model_name}:")
    print(pd.DataFrame(mistakes[:10]).to_string(index=False))
    return results
