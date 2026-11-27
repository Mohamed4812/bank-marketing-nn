# Training and hyperparameter tuning - owner: Ali Mohamed

# Ali Mohamed Salah - Person 4 (Experimentation Engineer)

from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from tensorflow import keras

from .model import build_model


_DEFAULT_CONFIG = {
    "learning_rate": 1e-3,
    "batch_size": 256,
    "hidden_units": (64, 32),
    "dropout": 0.3,
    "l2": 1e-4,
    "epochs": 50,
}
_EXPERIMENT_LOG = Path(__file__).resolve().parents[1] / "results" / "experiment_log.csv"


def _as_features(data):
    """Convert preprocessed features, including sparse one-hot output, to float32."""
    if sparse.issparse(data):
        data = data.toarray()
    return np.asarray(data, dtype=np.float32)


def train_model(model, X_train, y_train, X_val, y_val, class_weight, epochs=50,
                batch_size=256):
    """Fit the compiled model and restore the weights with the lowest validation loss."""
    early_stopping = keras.callbacks.EarlyStopping(
        monitor="val_loss",
        mode="min",
        patience=5,
        restore_best_weights=True,
    )
    return model.fit(
        _as_features(X_train),
        np.asarray(y_train, dtype=np.float32).reshape(-1),
        validation_data=(
            _as_features(X_val),
            np.asarray(y_val, dtype=np.float32).reshape(-1),
        ),
        class_weight=class_weight,
        epochs=epochs,
        batch_size=batch_size,
        callbacks=[early_stopping],
        verbose=0,
    )


def run_experiments(configs, X_train, y_train, X_val, y_val, class_weight):
    """Train one model per configuration and save its validation metrics.

    Each configuration is a dict using any of: name, learning_rate, batch_size,
    hidden_units, dropout, l2, epochs. Omitted settings use the defaults above.
    Compare configurations using the returned val_f1 column.
    """
    X_train = _as_features(X_train)
    X_val = _as_features(X_val)
    y_val = np.asarray(y_val, dtype=np.int64).reshape(-1)
    allowed_settings = _DEFAULT_CONFIG.keys() | {"name"}
    records = []

    for index, config in enumerate(configs, start=1):
        unknown_settings = config.keys() - allowed_settings
        if unknown_settings:
            names = ", ".join(sorted(unknown_settings))
            raise ValueError(f"Unknown settings for experiment {index}: {names}")

        settings = {key: config.get(key, default) for key, default in _DEFAULT_CONFIG.items()}
        settings["hidden_units"] = tuple(settings["hidden_units"])
        model = build_model(
            input_dim=X_train.shape[1],
            hidden_units=settings["hidden_units"],
            dropout=settings["dropout"],
            l2=settings["l2"],
            learning_rate=settings["learning_rate"],
        )
        history = train_model(
            model, X_train, y_train, X_val, y_val, class_weight,
            epochs=settings["epochs"],
            batch_size=settings["batch_size"],
        )
        probabilities = model.predict(X_val, batch_size=settings["batch_size"], verbose=0)
        predictions = (probabilities.reshape(-1) >= 0.5).astype(int)
        validation_loss = history.history["val_loss"]
        best_index = int(np.argmin(validation_loss))

        records.append({
            "experiment": config.get("name", f"experiment_{index}"),
            **settings,
            "epochs_ran": len(validation_loss),
            "best_epoch": best_index + 1,
            "best_val_loss": validation_loss[best_index],
            "val_accuracy": accuracy_score(y_val, predictions),
            "val_precision": precision_score(y_val, predictions, zero_division=0),
            "val_recall": recall_score(y_val, predictions, zero_division=0),
            "val_f1": f1_score(y_val, predictions, pos_label=1, zero_division=0),
        })

    if not records:
        raise ValueError("Provide at least one experiment configuration.")

    results = pd.DataFrame.from_records(records)
    _EXPERIMENT_LOG.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=_EXPERIMENT_LOG.parent) as temp_dir:
        temp_log = Path(temp_dir) / _EXPERIMENT_LOG.name
        results.to_csv(temp_log, index=False)
        temp_log.replace(_EXPERIMENT_LOG)
    return results


def plot_learning_curves(history):
    """Display training and validation curves from a Keras History object."""
    values = history.history
    metrics = [("loss", "Loss")]
    if "accuracy" in values and "val_accuracy" in values:
        metrics.append(("accuracy", "Accuracy"))

    fig, axes = plt.subplots(1, len(metrics), figsize=(5 * len(metrics), 4), squeeze=False)
    epochs = range(1, len(values["loss"]) + 1)
    for axis, (metric, label) in zip(axes[0], metrics):
        axis.plot(epochs, values[metric], label="Training")
        axis.plot(epochs, values[f"val_{metric}"], label="Validation")
        axis.set(xlabel="Epoch", ylabel=label, title=f"Training and validation {label.lower()}")
        axis.legend()

    fig.tight_layout()
    plt.show()
