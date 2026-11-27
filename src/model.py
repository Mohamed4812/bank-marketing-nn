# Neural network architecture - owner: Adham Ahmed
"""MLP for Bank Marketing (term deposit prediction).

Contract (agreed with the team):
    build_model(input_dim, hidden_units=(64, 32), dropout=0.3, l2=1e-4,
                learning_rate=1e-3) -> keras.Model
    compiled, binary cross-entropy loss, sigmoid output.
"""

from tensorflow import keras
from tensorflow.keras import layers, regularizers


def build_model(input_dim, hidden_units=(64, 32), dropout=0.3, l2=1e-4,
                learning_rate=1e-3):
    """Build and compile the MLP.

    Architecture:
        Input(input_dim)
        -> [Dense(units, relu, L2) -> Dropout(dropout)] for each units in hidden_units
        -> Dense(1, sigmoid)

    Args:
        input_dim: number of columns after preprocessing (X_train_p.shape[1]).
        hidden_units: tuple with the number of units in each hidden layer.
        dropout: dropout rate after each hidden layer (0 disables it).
        l2: L2 weight penalty on the hidden Dense kernels (0 disables it).
        learning_rate: learning rate for the Adam optimizer.

    Returns:
        A compiled keras.Model.
    """
    keras.utils.set_random_seed(42)  # reproducibility

    reg = regularizers.l2(l2) if l2 and l2 > 0 else None

    inputs = keras.Input(shape=(input_dim,), name="features")
    x = inputs
    for i, units in enumerate(hidden_units, start=1):
        x = layers.Dense(units, activation="relu", kernel_regularizer=reg,
                         name=f"hidden_{i}")(x)
        if dropout and dropout > 0:
            x = layers.Dropout(dropout, name=f"dropout_{i}")(x)
    outputs = layers.Dense(1, activation="sigmoid", name="output")(x)

    model = keras.Model(inputs=inputs, outputs=outputs, name="bank_marketing_mlp")
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss="binary_crossentropy",
        metrics=[
            "accuracy",
            keras.metrics.Precision(name="precision"),
            keras.metrics.Recall(name="recall"),
        ],
    )
    return model


def count_params_by_hand(input_dim, hidden_units=(64, 32)):
    """Hand parameter count: each Dense layer has (inputs * units) weights + units biases.

    Dropout and the input layer have 0 parameters.
    Returns (total, per_layer_list) so it can be compared with model.summary().
    """
    per_layer = []
    prev = input_dim
    for i, units in enumerate(hidden_units, start=1):
        per_layer.append((f"hidden_{i}", prev * units + units))
        prev = units
    per_layer.append(("output", prev * 1 + 1))
    total = sum(p for _, p in per_layer)
    return total, per_layer


if __name__ == "__main__":
    # Quick check: hand count must equal model.summary()
    d = 51  # example input_dim; use X_train_p.shape[1] in the real run
    m = build_model(d)
    m.summary()
    total, per_layer = count_params_by_hand(d)
    print(per_layer, "hand total =", total, "| keras total =", m.count_params())
    assert total == m.count_params()
