# Final evaluation and error analysis - owner: Youssef Sheta
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import sparse
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)


def _to_dense(X):
    """OneHotEncoder may return a sparse matrix; Keras needs a dense array."""
    if sparse.issparse(X):
        return X.toarray()
    return np.asarray(X)


def _predict_proba(model, X):
    """Return a 1-D array of positive-class probabilities."""
    return model.predict(_to_dense(X), verbose=0).ravel()


def evaluate_model(model, X, y, threshold=0.5):
    """Accuracy, precision, recall, f1 (positive class) and confusion matrix.

    X must already be preprocessed. Use the TEST set only once, for the final run.
    """
    y_true = np.asarray(y).ravel()
    y_pred = (_predict_proba(model, X) >= threshold).astype(int)
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=[0, 1]),
    }


def plot_confusion_matrix(y_true, y_pred):
    """Plot a 2x2 confusion matrix (rows = actual, columns = predicted)."""
    cm = confusion_matrix(np.asarray(y_true).ravel(), np.asarray(y_pred).ravel(), labels=[0, 1])
    fig, ax = plt.subplots(figsize=(4.5, 4))
    ax.imshow(cm, cmap="Blues")
    labels = ["no (0)", "yes (1)"]
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(labels)
    ax.set_yticklabels(labels)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title("Confusion matrix")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cm[i, j]:,}", ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    plt.tight_layout()
    plt.show()


def error_analysis(model, X, y, threshold=0.5, fp_cost=1.0, fn_cost=5.0):
    """False positives vs false negatives and their business cost.

    fp_cost: cost of calling a customer who will not subscribe (wasted call).
    fn_cost: cost of missing a customer who would subscribe (lost deposit).
    The two costs are assumptions; change them to match the report.
    Returns a DataFrame with one row per outcome type (TN, FP, FN, TP).
    """
    y_true = np.asarray(y).ravel()
    y_pred = (_predict_proba(model, X) >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    total = len(y_true)

    rows = [
        ("True negative", "correctly skipped", tn, 0.0),
        ("False positive", "called, did not subscribe", fp, fp_cost),
        ("False negative", "missed a subscriber", fn, fn_cost),
        ("True positive", "called, subscribed", tp, 0.0),
    ]
    df = pd.DataFrame(rows, columns=["outcome", "meaning", "count", "unit_cost"])
    df["share_of_all"] = df["count"] / total
    df["total_cost"] = df["count"] * df["unit_cost"]
    df.attrs["fp_rate"] = fp / (fp + tn) if (fp + tn) else 0.0   # of real "no"
    df.attrs["fn_rate"] = fn / (fn + tp) if (fn + tp) else 0.0   # of real "yes"
    df.attrs["total_cost"] = df["total_cost"].sum()
    return df


def compare_with_baselines(test_metrics, baseline_csv="results/baseline_results.csv"):
    """Put the NN test metrics in one table next to the baseline results."""
    nn_row = {k: v for k, v in test_metrics.items() if k != "confusion_matrix"}
    nn_row["model"] = "Neural network (test)"
    try:
        base = pd.read_csv(baseline_csv)
        if "model" not in base.columns:
            base = base.rename(columns={base.columns[0]: "model"})
        return pd.concat([base, pd.DataFrame([nn_row])], ignore_index=True)
    except FileNotFoundError:
        return pd.DataFrame([nn_row])
