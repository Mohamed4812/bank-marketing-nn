# Data loading, cleaning, splitting, preprocessing - owner: Mohamed Salama
"""Data loading, cleaning, splitting and preprocessing.

Owner: Person 1 (Data Engineer) - Mohamed Salama

Agreed functions (see PROJECT_SETUP_GUIDE.md, Section 5):
    load_data()                    -> pandas.DataFrame
    split_data(df)                 -> X_train, X_val, X_test, y_train, y_val, y_test
    build_preprocessor(X_train)    -> ColumnTransformer (UNFITTED)
    get_class_weights(y_train)     -> {0: w0, 1: w1}

Extra helpers (the notebook may call them):
    preprocess_splits(preprocessor, X_train, X_val, X_test)
                                   -> X_train_p, X_val_p, X_test_p
    save_preprocessor(preprocessor, path)
    load_preprocessor(path)
    sanity_checks(...)             -> dict

Rules to remember:
    * "duration" is excluded (data leakage: known only after the call).
    * Split is 70% train / 15% validation / 15% test, stratified, seed 42.
    * The preprocessor is FITTED ON TRAINING DATA ONLY, then used to
      transform validation and test data.
"""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.utils.class_weight import compute_class_weight

RANDOM_STATE = 42
UCI_DATASET_ID = 222          # UCI Bank Marketing
TARGET = "y"
LEAKAGE_COLUMN = "duration"   # excluded: only known after the call
TARGET_MAP = {"no": 0, "yes": 1}

# Same location that predict.py expects by default.
DEFAULT_PREPROCESSOR_PATH = (
    Path(__file__).resolve().parents[1] / "results" / "preprocessor.joblib"
)


# --------------------------------------------------------------------------
# 1. Loading
# --------------------------------------------------------------------------
def load_data():
    """Fetch UCI Bank Marketing (id 222), join features and target, drop duplicates.

    Returns:
        DataFrame with all 16 input features, plus the target column "y"
        (still "yes"/"no" text at this stage).
    """
    from ucimlrepo import fetch_ucirepo  # imported here so the module loads without it

    bank_marketing = fetch_ucirepo(id=UCI_DATASET_ID)
    X = bank_marketing.data.features
    y = bank_marketing.data.targets

    df = pd.concat([X, y], axis=1)
    df = df.drop_duplicates().reset_index(drop=True)
    return df


# --------------------------------------------------------------------------
# 2. Splitting
# --------------------------------------------------------------------------
def split_data(df):
    """Drop 'duration', map y (no=0, yes=1) and split 70/15/15, stratified.

    Returns:
        X_train, X_val, X_test, y_train, y_val, y_test
    """
    X = df.drop(columns=[TARGET, LEAKAGE_COLUMN], errors="ignore")
    y = df[TARGET].map(TARGET_MAP)

    if y.isnull().any():
        raise ValueError(
            "Target column contains values other than 'yes'/'no'."
        )
    y = y.astype(int)

    # 70% train, 30% temporary
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.30, random_state=RANDOM_STATE, stratify=y
    )
    # temporary 30% -> 15% validation + 15% test
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.50, random_state=RANDOM_STATE, stratify=y_temp
    )
    return X_train, X_val, X_test, y_train, y_val, y_test


# --------------------------------------------------------------------------
# 3. Preprocessing
# --------------------------------------------------------------------------
def build_preprocessor(X_train):
    """Return an UNFITTED ColumnTransformer.

    Numeric     : median imputation + StandardScaler
    Categorical : most-frequent imputation + OneHotEncoder(handle_unknown='ignore')

    Column types are read from X_train only. Call .fit_transform on the
    training set and .transform on validation / test (see preprocess_splits).
    """
    numerical_features = X_train.select_dtypes(include=np.number).columns.tolist()
    # Everything that is not numeric is treated as categorical
    # (works for both 'object' and the newer 'string' dtypes).
    categorical_features = X_train.select_dtypes(exclude=np.number).columns.tolist()

    numerical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore")),
    ])

    return ColumnTransformer([
        ("numerical", numerical_pipeline, numerical_features),
        ("categorical", categorical_pipeline, categorical_features),
    ])


def preprocess_splits(preprocessor, X_train, X_val, X_test):
    """Fit on TRAIN only, then transform train, validation and test.

    Returns:
        X_train_p, X_val_p, X_test_p  (the preprocessor is fitted in place)
    """
    X_train_p = preprocessor.fit_transform(X_train)
    X_val_p = preprocessor.transform(X_val)
    X_test_p = preprocessor.transform(X_test)
    return X_train_p, X_val_p, X_test_p


# --------------------------------------------------------------------------
# 4. Class weights
# --------------------------------------------------------------------------
def get_class_weights(y_train):
    """Balanced class weights from the TRAINING labels only.

    Returns:
        {0: w0, 1: w1}  - ready to pass as class_weight to Keras.
    """
    y_train = np.asarray(y_train).ravel().astype(int)
    classes = np.unique(y_train)
    weights = compute_class_weight(
        class_weight="balanced", classes=classes, y=y_train
    )
    return {int(c): float(w) for c, w in zip(classes, weights)}


# --------------------------------------------------------------------------
# 5. Save / load the fitted preprocessor (needed for inference)
# --------------------------------------------------------------------------
def save_preprocessor(preprocessor, path=DEFAULT_PREPROCESSOR_PATH):
    """Save the FITTED preprocessor with joblib (used by predict.py)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(preprocessor, path)
    print(f"Preprocessor saved to: {path}")
    return path


def load_preprocessor(path=DEFAULT_PREPROCESSOR_PATH):
    """Load a preprocessor saved by save_preprocessor."""
    return joblib.load(Path(path))


# --------------------------------------------------------------------------
# 6. Sanity checks
# --------------------------------------------------------------------------
def _has_nan(M):
    """True if a dense or sparse matrix contains NaN."""
    if sparse.issparse(M):
        return bool(np.isnan(M.data).any())
    return bool(np.isnan(np.asarray(M, dtype=float)).any())


def sanity_checks(X_train, X_val, X_test, y_train, y_val, y_test,
                  X_train_p=None, X_val_p=None, X_test_p=None, verbose=True):
    """Check shapes, leakage, NaNs and class ratios. Raises AssertionError on a problem.

    Pass the processed arrays too (X_*_p) to also check NaNs and column counts.

    Returns:
        dict with split sizes and the share of "yes" (class 1) in each split.
    """
    splits = {
        "train": (X_train, y_train),
        "val": (X_val, y_val),
        "test": (X_test, y_test),
    }

    # --- raw data checks
    for name, (X, y) in splits.items():
        assert len(X) == len(y), f"{name}: X and y have different lengths"
        assert LEAKAGE_COLUMN not in X.columns, f"{name}: 'duration' is still in X"
        assert TARGET not in X.columns, f"{name}: target 'y' is still in X"
        assert set(np.unique(y)) <= {0, 1}, f"{name}: y must contain only 0/1"

    # --- no row appears in two splits
    assert not (set(X_train.index) & set(X_val.index)), "train/val overlap"
    assert not (set(X_train.index) & set(X_test.index)), "train/test overlap"
    assert not (set(X_val.index) & set(X_test.index)), "val/test overlap"

    # --- class ratios must be (almost) equal in all splits (stratified)
    ratios = {n: float(np.mean(y)) for n, (_, y) in splits.items()}
    spread = max(ratios.values()) - min(ratios.values())
    assert spread < 0.01, f"class ratios differ too much across splits: {ratios}"

    report = {
        "sizes": {n: len(y) for n, (_, y) in splits.items()},
        "positive_rate": ratios,
    }

    # --- processed data checks (optional)
    processed = {"train": X_train_p, "val": X_val_p, "test": X_test_p}
    if all(M is not None for M in processed.values()):
        widths = {n: M.shape[1] for n, M in processed.items()}
        assert len(set(widths.values())) == 1, f"column counts differ: {widths}"
        for n, M in processed.items():
            assert M.shape[0] == len(splits[n][1]), f"{n}: processed rows != labels"
            assert not _has_nan(M), f"{n}: processed data contains NaN"
        report["n_features_after_preprocessing"] = widths["train"]

    if verbose:
        print("Sanity checks passed.")
        for n in ("train", "val", "test"):
            print(f"  {n:5s}: {report['sizes'][n]:6d} rows, "
                  f"yes-rate = {report['positive_rate'][n]:.4f}")
        if "n_features_after_preprocessing" in report:
            print(f"  features after preprocessing: "
                  f"{report['n_features_after_preprocessing']}")
    return report
