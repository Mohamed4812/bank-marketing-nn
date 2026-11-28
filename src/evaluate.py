"""Final evaluation and error analysis.

Owner: Person 5 (Evaluation and Deployment Engineer)

Agreed functions (see PROJECT_SETUP_GUIDE.md, Section 5):
    evaluate_model(model, X, y, threshold=0.5)        -> dict
    plot_confusion_matrix(y_true, y_pred)             -> None
    error_analysis(model, X, y, threshold=0.5)        -> pandas.DataFrame

Extra helpers (optional, the notebook may call them):
    find_best_threshold(model, X_val, y_val)          -> (best_threshold, best_f1)
    compare_with_baselines(nn_metrics, ...)           -> pandas.DataFrame

Rules to remember:
    * X must already be preprocessed (the output of preprocessor.transform).
    * The TEST set is used ONCE, for the final evaluation only.
      Choose the threshold on the VALIDATION set, never on the test set.
    * Primary metric: F1-score of the positive class (yes = 1).
"""

import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)


# --------------------------------------------------------------------------
# Internal helpers
# --------------------------------------------------------------------------
def _to_dense(X):
    """Keras needs a dense array. Convert sparse matrices / DataFrames."""
    if sparse.issparse(X):
        return X.toarray()
    if isinstance(X, pd.DataFrame):
        return X.values
    return np.asarray(X)


def _to_labels(y):
    """Return y as a flat integer numpy array of 0/1."""
    return np.asarray(y).ravel().astype(int)


def _predict(model, X, threshold):
    """Return (probabilities, hard 0/1 predictions) for the positive class."""
    probs = model.predict(_to_dense(X), verbose=0).ravel()
    preds = (probs >= threshold).astype(int)
    return probs, preds


# --------------------------------------------------------------------------
# 1. Evaluation
# --------------------------------------------------------------------------
def evaluate_model(model, X, y, threshold=0.5):
    """Evaluate a trained model.

    Returns a dict with: accuracy, precision, recall, f1 (positive class),
    confusion_matrix (2x2 numpy array: [[TN, FP], [FN, TP]]) and threshold.
    """
    y_true = _to_labels(y)
    _, y_pred = _predict(model, X, threshold)

    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=[0, 1]),
        "threshold": threshold,
    }


def plot_confusion_matrix(y_true, y_pred):
    """Plot a labelled 2x2 confusion matrix (counts)."""
    y_true = _to_labels(y_true)
    y_pred = _to_labels(y_pred)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])

    fig, ax = plt.subplots(figsize=(5, 4))
    im = ax.imshow(cm, cmap="Blues")
    fig.colorbar(im, ax=ax)

    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["No (0)", "Yes (1)"])
    ax.set_yticklabels(["No (0)", "Yes (1)"])
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title("Confusion matrix")

    threshold_for_text = cm.max() / 2.0
    for i in range(2):
        for j in range(2):
            ax.text(
                j,
                i,
                f"{cm[i, j]:,}",
                ha="center",
                va="center",
                color="white" if cm[i, j] > threshold_for_text else "black",
            )

    plt.tight_layout()
    plt.show()


# --------------------------------------------------------------------------
# 2. Threshold choice (use the VALIDATION set only)
# --------------------------------------------------------------------------
def find_best_threshold(model, X_val, y_val, thresholds=None):
    """Find the threshold that maximises F1 (positive class) on validation data.

    Call this with the validation set, then pass the returned threshold to
    evaluate_model on the test set. Returns (best_threshold, best_f1).
    """
    if thresholds is None:
        thresholds = np.arange(0.05, 0.96, 0.05)

    y_true = _to_labels(y_val)
    probs = model.predict(_to_dense(X_val), verbose=0).ravel()

    best_t, best_f1 = 0.5, -1.0
    for t in thresholds:
        score = f1_score(y_true, (probs >= t).astype(int), zero_division=0)
        if score > best_f1:
            best_t, best_f1 = float(t), float(score)
    return best_t, best_f1


# --------------------------------------------------------------------------
# 3. Error analysis
# --------------------------------------------------------------------------
def error_analysis(model, X, y, threshold=0.5, cost_fp=1.0, cost_fn=5.0):
    """Break the predictions into TP / TN / FP / FN and attach a business cost.

    Business meaning (term-deposit campaign):
        False Positive: we predicted "will subscribe" but the customer would
            not. Cost = a wasted phone call (cost_fp, default 1 unit).
        False Negative: we predicted "will not subscribe" but the customer
            would have. Cost = a lost deposit (cost_fn, default 5 units).

    The default costs (1 vs 5) are ASSUMPTIONS. Change cost_fp / cost_fn if
    the team agrees on different numbers, and state them in the report.

    Returns a DataFrame with one row per outcome plus a TOTAL COST row.
    """
    y_true = _to_labels(y)
    probs, y_pred = _predict(model, X, threshold)

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    total = len(y_true)

    # Average predicted probability inside each outcome group.
    def avg_prob(mask):
        return float(probs[mask].mean()) if mask.any() else np.nan

    groups = {
        "True Positive": (tp, (y_true == 1) & (y_pred == 1), 0.0,
                          "Correctly found a customer who subscribes."),
        "True Negative": (tn, (y_true == 0) & (y_pred == 0), 0.0,
                          "Correctly skipped a customer who does not subscribe."),
        "False Positive": (fp, (y_true == 0) & (y_pred == 1), cost_fp,
                           "Called a customer who would not subscribe (wasted call)."),
        "False Negative": (fn, (y_true == 1) & (y_pred == 0), cost_fn,
                           "Missed a customer who would subscribe (lost deposit)."),
    }

    rows = []
    for name, (count, mask, unit_cost, meaning) in groups.items():
        rows.append(
            {
                "outcome": name,
                "count": int(count),
                "share_of_all_%": round(100.0 * count / total, 2) if total else 0.0,
                "avg_predicted_prob": avg_prob(mask),
                "cost_per_case": unit_cost,
                "total_cost": float(count * unit_cost),
                "business_meaning": meaning,
            }
        )

    rows.append(
        {
            "outcome": "TOTAL COST",
            "count": int(total),
            "share_of_all_%": 100.0,
            "avg_predicted_prob": float(probs.mean()) if total else np.nan,
            "cost_per_case": np.nan,
            "total_cost": float(fp * cost_fp + fn * cost_fn),
            "business_meaning": f"FP x {cost_fp} + FN x {cost_fn} (assumed unit costs).",
        }
    )
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# 4. Comparison with the baselines
# --------------------------------------------------------------------------
def compare_with_baselines(
    nn_metrics,
    baseline_path="results/baseline_results.csv",
    save_path="results/final_comparison.csv",
):
    """Put the neural network next to the baselines in one table.

    nn_metrics: the dict returned by evaluate_model(...) on the TEST set.
    The baseline file (made by Person 2) is read if it exists. The "split"
    column shows where each number was measured, because the baselines were
    evaluated on the validation set while the network is evaluated on test.
    """
    nn_row = pd.DataFrame(
        [
            {
                "model": "Neural Network (MLP)",
                "split": "test",
                "accuracy": nn_metrics["accuracy"],
                "precision": nn_metrics["precision"],
                "recall": nn_metrics["recall"],
                "f1": nn_metrics["f1"],
            }
        ]
    )

    if os.path.exists(baseline_path):
        baselines = pd.read_csv(baseline_path)
        if "split" not in baselines.columns:
            baselines["split"] = "validation"
        table = pd.concat([baselines, nn_row], ignore_index=True)
    else:
        print(f"Note: {baseline_path} not found, showing the neural network only.")
        table = nn_row

    folder = os.path.dirname(save_path)
    if folder:
        os.makedirs(folder, exist_ok=True)
    table.to_csv(save_path, index=False)
    return table
