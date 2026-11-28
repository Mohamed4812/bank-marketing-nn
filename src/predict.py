"""Inference pipeline and demo.

Owner: Person 5 (Evaluation and Deployment Engineer)

Agreed function (see PROJECT_SETUP_GUIDE.md, Section 5):
    predict_customer(record: dict, model, preprocessor, threshold=0.5)
        -> (probability, label)

Extra helpers:
    describe_prediction(probability, label, threshold) -> str
    run_demo(model, preprocessor, threshold=0.5)       -> (probability, label)
    load_model_and_preprocessor(model_path, preprocessor_path)

Notes:
    * `record` is ONE customer as a dict of the 15 input features.
    * The feature "duration" is excluded from the project (data leakage),
      so it is ignored if someone passes it.
    * `preprocessor` is the FITTED ColumnTransformer saved by Person 1.
"""

import numpy as np
import pandas as pd
from scipy import sparse

# One example customer, used by the demo. Column names follow UCI Bank
# Marketing (dataset 222) without "duration".
SAMPLE_CUSTOMER = {
    "age": 41,
    "job": "management",
    "marital": "married",
    "education": "tertiary",
    "default": "no",
    "balance": 1500,
    "housing": "yes",
    "loan": "no",
    "contact": "cellular",
    "day_of_week": 15,
    "month": "may",
    "campaign": 2,
    "pdays": -1,
    "previous": 0,
    "poutcome": "unknown",
}


def predict_customer(record, model, preprocessor, threshold=0.5):
    """Predict whether ONE customer will subscribe to a term deposit.

    Parameters
    ----------
    record : dict
        Feature name -> value for one customer.
    model : keras.Model
        Trained network (sigmoid output = probability of "yes").
    preprocessor : fitted ColumnTransformer
        The same preprocessor that was fitted on the training data.
    threshold : float
        Probability at or above which the label is 1 (yes).

    Returns
    -------
    (probability, label) : (float, int)
        probability is P(subscribes = yes); label is 1 (yes) or 0 (no).
    """
    if not isinstance(record, dict):
        raise TypeError("record must be a dict of {feature_name: value}.")

    # "duration" is known only after the call, so the project never uses it.
    row = {key: value for key, value in record.items() if key != "duration"}
    df = pd.DataFrame([row])

    # Match the exact columns the preprocessor was fitted on. A feature that
    # is missing becomes NaN and is filled by the imputers in the pipeline.
    expected = getattr(preprocessor, "feature_names_in_", None)
    if expected is not None:
        unknown = [col for col in df.columns if col not in expected]
        if unknown:
            raise ValueError(
                f"Unknown feature(s): {unknown}. Expected: {list(expected)}"
            )
        df = df.reindex(columns=list(expected))

    X = preprocessor.transform(df)
    if sparse.issparse(X):
        X = X.toarray()

    probability = float(model.predict(np.asarray(X), verbose=0).ravel()[0])
    label = int(probability >= threshold)
    return probability, label


def describe_prediction(probability, label, threshold=0.5):
    """Return a short human-readable sentence for a prediction."""
    answer = "WILL subscribe (yes)" if label == 1 else "will NOT subscribe (no)"
    return (
        f"Predicted probability of subscribing: {probability:.1%} "
        f"(threshold {threshold:.2f}) -> the customer {answer}."
    )


def run_demo(model, preprocessor, threshold=0.5):
    """Demo: predict for one example customer and print the result."""
    print("Customer record:")
    for key, value in SAMPLE_CUSTOMER.items():
        print(f"  {key}: {value}")

    probability, label = predict_customer(
        SAMPLE_CUSTOMER, model, preprocessor, threshold
    )
    print()
    print(describe_prediction(probability, label, threshold))
    return probability, label


def load_model_and_preprocessor(model_path, preprocessor_path):
    """Load a saved Keras model and a saved (joblib) preprocessor.

    Example:
        model, prep = load_model_and_preprocessor(
            "results/model.keras", "results/preprocessor.joblib")
    """
    import joblib
    from tensorflow import keras

    model = keras.models.load_model(model_path)
    preprocessor = joblib.load(preprocessor_path)
    return model, preprocessor
