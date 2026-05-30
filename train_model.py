"""
train_model.py -- MuleDetect: Mule Account Classification Backend
=================================================================
Trains an XGBoost classifier to detect mule (fraudulent) bank accounts
from 18 transaction-behaviour features (16 numeric + 2 categorical).

Real dataset: d:/IIT Hyderabad/DataSet.csv
    - 9,082 rows  |  9,001 Legitimate (0)  81 Mule/Fraud (1) = 0.89% fraud
    - 3,925 columns total; we extract 18 features + 1 target
    - F3889: categorical  ('G365D','L365D','L180D','L90D','L31D','L14D','L7D')
    - F3891: categorical  ('selfemployed','student','salaried','agriculture',
                           'housewife','retired','others')
    - All other 16 features: continuous numeric

Artefacts saved (all in cwd):
    model.pkl         -- trained XGBClassifier
    imputer.pkl       -- fitted MedianImputer (numeric cols only)
    scaler.pkl        -- fitted RobustScaler  (numeric cols only)
    encoder.pkl       -- fitted OrdinalEncoder (categorical cols)
    feature_names.pkl -- canonical ordered list of feature names

Usage:
    python train_model.py
"""

from __future__ import annotations

import warnings
import os

import joblib
import numpy as np
import pandas as pd

from sklearn.impute import SimpleImputer
from sklearn.preprocessing import RobustScaler, OrdinalEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    classification_report,
    roc_auc_score,
    average_precision_score,
    recall_score,
    f1_score,
)
from xgboost import XGBClassifier

# ──────────────────────────────────────────────────────────────────────────────
# CANONICAL FEATURE ORDER — single source of truth shared with app.py
# ──────────────────────────────────────────────────────────────────────────────
FEATURE_NAMES: list[str] = [
    "F115",  "F321",  "F527",  "F531",  "F670",  "F1692",
    "F2082", "F2122", "F2582", "F2678", "F2737", "F2956",
    "F3043", "F3836", "F3887", "F3889", "F3891", "F3894",
]

# F3889 and F3891 are categorical strings -- everything else is numeric
NUMERIC_FEATURES: list[str] = [f for f in FEATURE_NAMES if f not in ("F3889", "F3891")]
CAT_FEATURES: list[str] = ["F3889", "F3891"]

# Known categories (in a fixed order so encoding is stable across runs)
CAT_CATEGORIES: dict[str, list[str]] = {
    "F3889": ["G365D", "L365D", "L180D", "L90D", "L31D", "L14D", "L7D"],
    "F3891": ["selfemployed", "student", "salaried", "agriculture",
               "housewife", "retired", "others"],
}

TARGET: str = "F3924"
RANDOM_STATE: int = 42

# Absolute path to real CSV -- resolved relative to this script so it works
# regardless of the working directory.
_SCRIPT_DIR: str = os.path.dirname(os.path.abspath(__file__))
DEFAULT_CSV: str = os.path.join(
    os.path.dirname(_SCRIPT_DIR), "DataSet.csv"   # d:\IIT Hyderabad\DataSet.csv
)

ARTIFACTS: dict[str, str] = {
    "model":         "model.pkl",
    "imputer":       "imputer.pkl",
    "scaler":        "scaler.pkl",
    "encoder":       "encoder.pkl",
    "feature_names": "feature_names.pkl",
}


# ──────────────────────────────────────────────────────────────────────────────
# 1. DATA LOADING
# ──────────────────────────────────────────────────────────────────────────────
def load_data(path: str = DEFAULT_CSV) -> pd.DataFrame:
    """
    Load CSV from *path* (defaults to real DataSet.csv).

    - Reads only the 19 needed columns from 3,925 (fast I/O via usecols).
    - R-exported 'NA' strings are parsed as NaN.
    - Falls back to synthetic data if file is missing or unreadable.

    Returns a DataFrame with [TARGET] + FEATURE_NAMES columns.
    """
    required_cols = [TARGET] + FEATURE_NAMES

    if os.path.exists(path):
        try:
            df = pd.read_csv(
                path,
                usecols=required_cols,
                na_values=["NA", "NaN", "nan", "NULL", "null", ""],
                keep_default_na=True,
            )
            missing = [c for c in required_cols if c not in df.columns]
            if missing:
                raise ValueError(f"CSV missing columns: {missing}")

            df = df[required_cols].copy()

            # Numeric columns -- coerce non-numeric to NaN (imputer handles it)
            for col in NUMERIC_FEATURES:
                df[col] = pd.to_numeric(df[col], errors="coerce")

            # Categorical columns -- keep as string; NaN stays NaN
            for col in CAT_FEATURES:
                df[col] = df[col].astype("object")

            # Target -- must be 0/1 integer with no NaN
            df[TARGET] = pd.to_numeric(df[TARGET], errors="coerce")
            n_before = len(df)
            df = df.dropna(subset=[TARGET])
            df[TARGET] = df[TARGET].astype(int)
            if n_before != len(df):
                print(f"[INFO] Dropped {n_before - len(df)} rows with NaN target.")

            fraud_n  = int(df[TARGET].sum())
            legit_n  = int((df[TARGET] == 0).sum())
            print(
                f"[INFO] Loaded '{path}': {df.shape}  |  "
                f"Fraud={fraud_n} ({fraud_n/len(df):.2%})  Legit={legit_n}"
            )
            return df

        except Exception as exc:   # noqa: BLE001
            print(f"[WARNING] Could not read '{path}': {exc}")
            print("[WARNING] Falling back to SYNTHETIC data.")
    else:
        print(f"[WARNING] '{path}' not found -- using SYNTHETIC data.")

    return _generate_synthetic_data()


def _generate_synthetic_data(
    n_samples: int = 9_082,
    fraud_rate: float = 0.0089,
) -> pd.DataFrame:
    """
    Generate a synthetic dataset that mirrors DataSet.csv statistics:
        - 0.89% fraud, normalised numeric values, realistic NaN rates,
          and random categorical strings for F3889 / F3891.
    """
    rng = np.random.default_rng(RANDOM_STATE)
    n_fraud = max(int(n_samples * fraud_rate), 1)
    n_legit = n_samples - n_fraud

    legit = rng.uniform(0.0, 1.0, size=(n_legit, len(NUMERIC_FEATURES)))
    mule_loc   = rng.uniform(0.6, 0.95, size=len(NUMERIC_FEATURES))
    mule_scale = rng.uniform(0.05, 0.2,  size=len(NUMERIC_FEATURES))
    mule = np.clip(
        rng.normal(loc=mule_loc, scale=mule_scale, size=(n_fraud, len(NUMERIC_FEATURES))),
        0.0, 1.0,
    )
    X_num = np.vstack([legit, mule])
    y = np.concatenate([np.zeros(n_legit, dtype=int), np.ones(n_fraud, dtype=int)])

    df = pd.DataFrame(X_num, columns=NUMERIC_FEATURES)

    # Synthetic categorical columns
    df["F3889"] = rng.choice(CAT_CATEGORIES["F3889"], size=n_samples)
    df["F3891"] = rng.choice(CAT_CATEGORIES["F3891"], size=n_samples)
    df[TARGET] = y

    # Realistic NaN rates per numeric column
    nan_rates = [0.039, 0.009, 0.087, 0.071, 0.002, 0.001,
                 0.001, 0.000, 0.375, 0.283, 0.012, 0.113,
                 0.641, 0.000, 0.000, 0.000]
    for col, rate in zip(NUMERIC_FEATURES, nan_rates):
        if rate > 0:
            mask = rng.random(len(df)) < rate
            df.loc[mask, col] = np.nan

    print(
        f"[SYNTHETIC] {n_samples:,} rows | "
        f"Fraud={n_fraud} ({n_fraud/n_samples:.2%}) | "
        f"Legit={n_legit} ({n_legit/n_samples:.2%})"
    )
    return df[FEATURE_NAMES + [TARGET]]


# ──────────────────────────────────────────────────────────────────────────────
# 2. PREPROCESSING
# ──────────────────────────────────────────────────────────────────────────────
def build_preprocessors() -> tuple[OrdinalEncoder, SimpleImputer, RobustScaler]:
    """
    Return unfitted (encoder, imputer, scaler).

    Pipeline per sample:
        1. OrdinalEncoder  -- encodes F3889 & F3891 strings to integers
        2. SimpleImputer   -- fills remaining NaN with column median
        3. RobustScaler    -- normalises using median/IQR (outlier-resistant)
    """
    encoder = OrdinalEncoder(
        categories=[CAT_CATEGORIES["F3889"], CAT_CATEGORIES["F3891"]],
        handle_unknown="use_encoded_value",
        unknown_value=-1,          # unseen categories map to -1
        encoded_missing_value=-2,  # NaN categories map to -2
    )
    imputer = SimpleImputer(strategy="median")
    scaler  = RobustScaler()
    return encoder, imputer, scaler


def preprocess_fit_transform(
    encoder: OrdinalEncoder,
    imputer: SimpleImputer,
    scaler:  RobustScaler,
    df_train: pd.DataFrame,
) -> np.ndarray:
    """
    Fit all three preprocessors on training data and return transformed array.
    Order of columns in output matches FEATURE_NAMES exactly.
    """
    # Step 1: encode categoricals (F3889, F3891) -- fit on train only
    cat_train = df_train[CAT_FEATURES].copy()
    cat_encoded = encoder.fit_transform(cat_train)      # shape (n, 2)

    # Step 2: assemble numeric + encoded into canonical FEATURE_NAMES order
    X_train = _assemble(df_train, cat_encoded)          # shape (n, 18)

    # Step 3: impute then scale -- fit on train only
    X_imputed = imputer.fit_transform(X_train)
    X_scaled  = scaler.fit_transform(X_imputed)
    return X_scaled


def preprocess_transform(
    encoder: OrdinalEncoder,
    imputer: SimpleImputer,
    scaler:  RobustScaler,
    df: pd.DataFrame,
) -> np.ndarray:
    """
    Apply already-fitted preprocessors to new data (test / inference).
    """
    cat_encoded = encoder.transform(df[CAT_FEATURES].copy())
    X = _assemble(df, cat_encoded)
    return scaler.transform(imputer.transform(X))


def _assemble(df: pd.DataFrame, cat_encoded: np.ndarray) -> np.ndarray:
    """
    Merge numeric columns and encoded categoricals into a single array
    ordered by FEATURE_NAMES so feature positions never drift.
    """
    rows = len(df)
    out  = np.empty((rows, len(FEATURE_NAMES)), dtype=float)
    cat_idx = 0
    for col_i, col in enumerate(FEATURE_NAMES):
        if col in CAT_FEATURES:
            out[:, col_i] = cat_encoded[:, cat_idx]
            cat_idx += 1
        else:
            out[:, col_i] = pd.to_numeric(df[col], errors="coerce").values
    return out


# ──────────────────────────────────────────────────────────────────────────────
# 3. TRAIN / TEST SPLIT
# ──────────────────────────────────────────────────────────────────────────────
def split_data(
    df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray, np.ndarray]:
    """
    Stratified 80/20 split. Returns raw DataFrames (pre-preprocessing)
    so the imputer/scaler are never accidentally fitted on test data.
    """
    y = df[TARGET].values
    df_X = df[FEATURE_NAMES]

    X_train_df, X_test_df, y_train, y_test = train_test_split(
        df_X, y,
        test_size=0.20,
        stratify=y,
        random_state=RANDOM_STATE,
    )
    print(
        f"[SPLIT] Train={len(y_train):,} (fraud={y_train.sum():,}) | "
        f"Test={len(y_test):,} (fraud={y_test.sum():,})"
    )
    return X_train_df, X_test_df, y_train, y_test


# ──────────────────────────────────────────────────────────────────────────────
# 4. MODEL
# ──────────────────────────────────────────────────────────────────────────────
def build_and_train_model(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val:   np.ndarray,
    y_val:   np.ndarray,
) -> XGBClassifier:
    """
    Build and fit an XGBClassifier tuned for extreme class imbalance.
    scale_pos_weight is computed from training labels automatically.
    """
    n_neg = int((y_train == 0).sum())
    n_pos = int((y_train == 1).sum())
    spw   = n_neg / max(n_pos, 1)
    print(f"[IMBALANCE] scale_pos_weight={spw:.2f}  (neg={n_neg:,}, pos={n_pos:,})")

    model = XGBClassifier(
        n_estimators=500,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_weight=5,
        gamma=1,
        reg_alpha=0.1,
        reg_lambda=1.0,
        scale_pos_weight=spw,
        eval_metric="aucpr",
        early_stopping_rounds=40,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    model.fit(
        X_train, y_train,
        eval_set=[(X_val, y_val)],
        verbose=50,
    )
    print(f"[TRAIN] Best iteration: {model.best_iteration}")
    return model


# ──────────────────────────────────────────────────────────────────────────────
# 5. EVALUATION
# ──────────────────────────────────────────────────────────────────────────────
def evaluate_model(
    model:  XGBClassifier,
    X_test: np.ndarray,
    y_test: np.ndarray,
) -> None:
    """Print a full evaluation report highlighting fraud-class metrics."""
    y_pred  = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    roc_auc = roc_auc_score(y_test, y_proba)
    pr_auc  = average_precision_score(y_test, y_proba)

    sep = "=" * 60
    print(f"\n{sep}\n  MODEL EVALUATION REPORT\n{sep}")
    print(classification_report(
        y_test, y_pred,
        target_names=["Legitimate (0)", "Mule/Fraud (1)"],
        digits=4,
    ))
    print(f"  ROC-AUC : {roc_auc:.4f}")
    print(f"  PR-AUC  : {pr_auc:.4f}")
    print()
    print("  [*] FRAUD CLASS KEY METRICS")
    print(f"      Recall  (catches real fraud) : {recall_score(y_test, y_pred, pos_label=1):.4f}")
    print(f"      F1-Score                     : {f1_score(y_test, y_pred, pos_label=1):.4f}")
    print(f"      [!] Recall is prioritised -- missing fraud is the costlier error.")
    print(sep)


# ──────────────────────────────────────────────────────────────────────────────
# 6. SAVE ARTIFACTS
# ──────────────────────────────────────────────────────────────────────────────
def save_artifacts(
    model:   XGBClassifier,
    imputer: SimpleImputer,
    scaler:  RobustScaler,
    encoder: OrdinalEncoder,
) -> None:
    """Persist all fitted objects and the canonical feature list to disk."""
    joblib.dump(model,         ARTIFACTS["model"])
    joblib.dump(imputer,       ARTIFACTS["imputer"])
    joblib.dump(scaler,        ARTIFACTS["scaler"])
    joblib.dump(encoder,       ARTIFACTS["encoder"])
    joblib.dump(FEATURE_NAMES, ARTIFACTS["feature_names"])

    print("\n[SAVED] Artifacts:")
    for name, path in ARTIFACTS.items():
        kb = os.path.getsize(path) / 1024
        print(f"    {path:25s}  ({kb:6.1f} KB)")


# ──────────────────────────────────────────────────────────────────────────────
# 7. MAIN
# ──────────────────────────────────────────────────────────────────────────────
def main() -> None:
    """End-to-end pipeline: load -> split -> preprocess -> train -> evaluate -> save."""
    warnings.filterwarnings("ignore")
    print("\n" + "=" * 60)
    print("  MuleDetect -- Mule Account Classifier  |  Training Run")
    print("=" * 60)

    df = load_data(DEFAULT_CSV)

    X_train_df, X_test_df, y_train, y_test = split_data(df)

    encoder, imputer, scaler = build_preprocessors()
    X_train = preprocess_fit_transform(encoder, imputer, scaler, X_train_df)
    X_test  = preprocess_transform(encoder, imputer, scaler, X_test_df)

    model = build_and_train_model(X_train, y_train, X_test, y_test)

    evaluate_model(model, X_test, y_test)

    save_artifacts(model, imputer, scaler, encoder)

    print("\n[DONE] Run:  python -m streamlit run app.py\n")


if __name__ == "__main__":
    main()
