# Inference pipeline and demo - owner: Youssef Sheta
import numpy as np
import pandas as pd
from scipy import sparse


def predict_customer(record: dict, model, preprocessor, threshold=0.5):
    """New customer record (dict) in -> (probability, label) out.

    label is 1 (will subscribe) or 0 (will not), same mapping as y (no=0, yes=1).
    The fitted preprocessor expects the 15 training features ('duration' is
    excluded); it is dropped here if present, and missing columns become NaN
    so the imputers handle them.
    """
    df = pd.DataFrame([record]).drop(columns=["duration", "y"], errors="ignore")

    expected = getattr(preprocessor, "feature_names_in_", None)
    if expected is not None:
        df = df.reindex(columns=list(expected))  # right order, NaN for missing

    X = preprocessor.transform(df)
    if sparse.issparse(X):
        X = X.toarray()

    probability = float(model.predict(np.asarray(X), verbose=0).ravel()[0])
    label = int(probability >= threshold)
    return probability, label


def demo(model, preprocessor, threshold=0.5):
    """Run two example customers through the pipeline and print the results."""
    examples = {
        "Customer A": {
            "age": 35, "job": "management", "marital": "married",
            "education": "tertiary", "default": "no", "balance": 2500,
            "housing": "no", "loan": "no", "contact": "cellular",
            "day_of_week": 15, "month": "may", "campaign": 1,
            "pdays": -1, "previous": 0, "poutcome": "unknown",
        },
        "Customer B": {
            "age": 52, "job": "blue-collar", "marital": "single",
            "education": "primary", "default": "yes", "balance": -150,
            "housing": "yes", "loan": "yes", "contact": "unknown",
            "day_of_week": 3, "month": "jun", "campaign": 6,
            "pdays": -1, "previous": 0, "poutcome": "unknown",
        },
    }
    for name, record in examples.items():
        prob, label = predict_customer(record, model, preprocessor, threshold)
        verdict = "WILL subscribe" if label == 1 else "will NOT subscribe"
        print(f"{name}: probability = {prob:.3f} -> {verdict} (threshold {threshold})")
