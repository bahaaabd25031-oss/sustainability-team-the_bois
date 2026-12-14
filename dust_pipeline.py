"""
dust_pipeline.py
================
Core, reusable logic for **Track 1 – Dust-Storm Forecasting & Vegetation
Degradation in Iraq** (Data & AI Hackathon, University of Baghdad – College of AI).

Every other part of the project imports from this single module, so the
notebook, the command-line trainer (``train.py``) and the Streamlit app
(``app.py``) are guaranteed to clean data and train models *identically*.

Pipeline overview
-----------------
1. **Cleaning** (:func:`clean_dataframe`)
   * unify governorate spellings (case, spaces, underscores, Arabic names)
   * turn physically impossible readings into ``NaN`` (e.g. humidity < 0 %)
   * remove exact duplicate records (training data only)
2. **Feature engineering** (:func:`add_features`)
   * cyclical month encoding (``Month_sin`` / ``Month_cos``) for seasonality
3. **Pre-processing** (:func:`build_preprocessor`) – fitted *inside* each
   model pipeline, so nothing from validation data leaks into training:
   * median imputation + "was-missing" indicator flags
   * ``StandardScaler`` for numeric features
   * ``OneHotEncoder`` for the governorate
4. **Models** (:func:`candidate_models`) – Logistic Regression, KNN,
   Random Forest, Gradient Boosting, and the project's
   :class:`DustStormHybrid` model.
5. **Evaluation** (:func:`run_experiment`) – stratified train/validation
   split, 5-fold cross-validation on the training part, Accuracy / F1 /
   Precision / Recall / ROC-AUC on the untouched validation part.

Why a hybrid model?
-------------------
PM10 (airborne dust concentration) separates the two classes almost
perfectly, so any good model leans on it. But PM10 is *missing* in ~4 % of
records, and once it is imputed with a typical value the main model has to
guess. :class:`DustStormHybrid` therefore routes each record:

* PM10 present  → **Detector** (trained on all features, incl. PM10)
* PM10 missing  → **Early-Warning model** (trained *without* PM10, so it
  learned to read wind, humidity, vegetation, pressure and season instead)

The Early-Warning model is also useful on its own: it estimates storm risk
from weather and vegetation conditions *before* the dust is measured.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# ---------------------------------------------------------------------------
# 0. Constants & configuration
# ---------------------------------------------------------------------------

RANDOM_STATE = 42          # one seed for every random step → reproducible results
TARGET = "Dust_Storm"      # 0 = normal / stable weather, 1 = dust wave / storm
ID_COL = "Record_ID"       # identifier only – never used as a model input

#: Raw numeric measurements supplied in the dataset.
NUMERIC_COLS: List[str] = [
    "Temperature_C",
    "Humidity_Pct",
    "Wind_Speed_kmh",
    "Pressure_hPa",
    "NDVI_Index",
    "PM10_ug_m3",
]

#: Engineered features added by :func:`add_features`.
ENGINEERED_COLS: List[str] = ["Month_sin", "Month_cos"]

CATEGORICAL_COLS: List[str] = ["Governorate"]

#: Features used by the main (detector) model.
FEATURES_FULL: List[str] = NUMERIC_COLS + ENGINEERED_COLS
#: Features used by the early-warning model – everything except PM10.
FEATURES_NO_PM10: List[str] = [c for c in FEATURES_FULL if c != "PM10_ug_m3"]

#: The five canonical governorates in the dataset.
GOVERNORATES: List[str] = ["Anbar", "Baghdad", "Basra", "Dhi Qar", "Nineveh"]

#: Arabic (and other) spellings → canonical English name.
#: English variants (case, spaces, underscores) are handled by
#: :func:`normalize_governorate` before this lookup.
GOVERNORATE_ALIASES: Dict[str, str] = {
    "بغداد": "Baghdad",
    "البصرة": "Basra",
    "البصره": "Basra",
    "الأنبار": "Anbar",
    "الانبار": "Anbar",
    "نينوى": "Nineveh",
    "نينوي": "Nineveh",
    "ذي قار": "Dhi Qar",
    "dhiqar": "Dhi Qar",
    "thi qar": "Dhi Qar",
    "al anbar": "Anbar",
    "basrah": "Basra",
    "ninawa": "Nineveh",
}

#: Physically plausible range for every measurement (inclusive).
#: Anything outside is a sensor/entry error and becomes NaN, to be imputed.
#: Iraq's record high is ~54 °C, so 60 °C is a generous upper bound.
PHYSICAL_LIMITS: Dict[str, Tuple[float, float]] = {
    "Temperature_C": (-15.0, 60.0),    # e.g. 145 °C, 210 °C, −45 °C are errors
    "Humidity_Pct": (0.0, 100.0),      # relative humidity is a percentage
    "Wind_Speed_kmh": (0.0, 150.0),    # 480 / 620 km/h are not surface winds
    "Pressure_hPa": (900.0, 1100.0),   # surface pressure range on Earth
    "NDVI_Index": (0.0, 1.0),          # brief: 0 = barren, 1 = dense cover
    "PM10_ug_m3": (0.0, 10000.0),      # severe storms can exceed 5,000 µg/m³
}

#: Approximate governorate-capital coordinates (for the map in the app).
GOVERNORATE_COORDS: Dict[str, Tuple[float, float]] = {
    "Anbar": (33.42, 43.30),     # Ramadi
    "Baghdad": (33.31, 44.36),
    "Basra": (30.51, 47.78),
    "Dhi Qar": (31.04, 46.26),   # Nasiriyah
    "Nineveh": (36.34, 43.13),   # Mosul
}

#: Human-readable labels for charts and the UI.
FEATURE_LABELS: Dict[str, str] = {
    "Temperature_C": "Temperature (°C)",
    "Humidity_Pct": "Humidity (%)",
    "Wind_Speed_kmh": "Wind speed (km/h)",
    "Pressure_hPa": "Pressure (hPa)",
    "NDVI_Index": "Vegetation (NDVI)",
    "PM10_ug_m3": "PM10 dust (µg/m³)",
    "Month_sin": "Season (sin)",
    "Month_cos": "Season (cos)",
    "Governorate": "Governorate",
    "Date": "Date / season",
}


def find_data_file(filename: str, base_dir=None):
    """Locate a dataset file whether it sits in ``data/`` or in the repo root.

    Returns a ``pathlib.Path`` or ``None`` if the file cannot be found.
    Makes the project robust to repos where the CSVs were uploaded without
    the ``data/`` folder.
    """
    from pathlib import Path

    base = Path(base_dir) if base_dir else Path(__file__).resolve().parent
    for candidate in (base / "data" / filename, base / filename):
        if candidate.is_file():
            return candidate
    matches = sorted(base.rglob(filename))   # anywhere else inside the repo
    return matches[0] if matches else None


# ---------------------------------------------------------------------------
# 1. Data cleaning
# ---------------------------------------------------------------------------

def normalize_governorate(value: object) -> object:
    """Return the canonical spelling of a governorate name.

    Handles the inconsistencies found in the data::

        "BAGHDAD", "baghdad", "Baghdad "  → "Baghdad"
        "Dhi_Qar", "DHI QAR", "dhi qar"   → "Dhi Qar"
        "بغداد", "الأنبار", "ذي قار"        → "Baghdad", "Anbar", "Dhi Qar"

    Unknown names are returned title-cased (the one-hot encoder is set to
    ignore unseen categories, so they cannot crash the model).
    """
    if pd.isna(value):
        return np.nan
    text = str(value).strip()
    text = re.sub(r"[_\-]+", " ", text)      # underscores / dashes → spaces
    text = re.sub(r"\s+", " ", text)         # collapse repeated spaces
    if text in GOVERNORATE_ALIASES:          # Arabic spellings
        return GOVERNORATE_ALIASES[text]
    lowered = text.lower()
    if lowered in GOVERNORATE_ALIASES:       # alternative English spellings
        return GOVERNORATE_ALIASES[lowered]
    for canonical in GOVERNORATES:           # case-insensitive match
        if lowered == canonical.lower():
            return canonical
    return text.title()


@dataclass
class CleaningReport:
    """Everything that was changed during cleaning – shown in the notebook & app."""

    rows_in: int = 0
    rows_out: int = 0
    duplicates_removed: int = 0
    governorate_fixes: Dict[str, str] = field(default_factory=dict)
    governorate_rows_fixed: int = 0
    outliers: Dict[str, int] = field(default_factory=dict)
    outlier_examples: Dict[str, List[float]] = field(default_factory=dict)
    missing_before: Dict[str, int] = field(default_factory=dict)
    missing_after: Dict[str, int] = field(default_factory=dict)

    @property
    def total_outliers(self) -> int:
        return int(sum(self.outliers.values()))


def clean_dataframe(
    df: pd.DataFrame, drop_duplicates: bool = True
) -> Tuple[pd.DataFrame, CleaningReport]:
    """Clean a raw train/test dataframe and report every change made.

    Parameters
    ----------
    df:
        Raw data as read from CSV.
    drop_duplicates:
        ``True`` for training data. Must be ``False`` for the test file,
        because every test ``Record_ID`` needs a prediction.

    Notes
    -----
    Cleaning here is **row-wise and rule-based only** (no statistics are
    learned from the data), so it is safe to apply before the train /
    validation split. Imputation and scaling – which *do* learn statistics –
    happen later, inside the model pipeline, to prevent data leakage.
    """
    report = CleaningReport(rows_in=len(df))
    out = df.copy()

    # Make sure numeric columns really are numeric (stray text → NaN).
    for col in NUMERIC_COLS:
        if col in out.columns:
            out[col] = pd.to_numeric(out[col], errors="coerce")

    # Missing values in the raw file (before we add any of our own NaNs).
    report.missing_before = {
        c: int(out[c].isna().sum()) for c in NUMERIC_COLS if c in out.columns
    }

    # --- 1a. Unify governorate spellings ---------------------------------
    if "Governorate" in out.columns:
        raw = out["Governorate"]
        fixed = raw.map(normalize_governorate)
        changed = raw.astype(str) != fixed.astype(str)
        report.governorate_rows_fixed = int(changed.sum())
        report.governorate_fixes = {
            str(r): str(f)
            for r, f in zip(raw[changed], fixed[changed])
        }
        out["Governorate"] = fixed

    # --- 1b. Physically impossible values → NaN --------------------------
    for col, (low, high) in PHYSICAL_LIMITS.items():
        if col not in out.columns:
            continue
        bad = out[col].notna() & ~out[col].between(low, high)
        report.outliers[col] = int(bad.sum())
        report.outlier_examples[col] = sorted(out.loc[bad, col].unique().tolist())
        out.loc[bad, col] = np.nan

    # --- 1c. Parse dates --------------------------------------------------
    if "Date" in out.columns:
        out["Date"] = pd.to_datetime(out["Date"], errors="coerce")

    # --- 1d. Duplicates ---------------------------------------------------
    # Duplicates are removed *before* the train/validation split; otherwise
    # one copy could land in training and its twin in validation, which
    # inflates the validation score (a classic form of data leakage).
    if drop_duplicates:
        before = len(out)
        out = out.drop_duplicates()
        if ID_COL in out.columns:
            out = out.drop_duplicates(subset=[ID_COL], keep="first")
        report.duplicates_removed = before - len(out)

    out = out.reset_index(drop=True)
    report.rows_out = len(out)
    report.missing_after = {
        c: int(out[c].isna().sum()) for c in NUMERIC_COLS if c in out.columns
    }
    return out, report


# ---------------------------------------------------------------------------
# 2. Feature engineering
# ---------------------------------------------------------------------------

def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add engineered features.

    * ``Month`` – kept for charts only (not a model input).
    * ``Month_sin`` / ``Month_cos`` – cyclical encoding of the month, so the
      model knows December (12) is next to January (1). Dust activity in
      Iraq peaks in spring/summer (the *Shamal* wind season).
    """
    out = df.copy()
    if "Date" in out.columns:
        dates = pd.to_datetime(out["Date"], errors="coerce")
        month = dates.dt.month.astype(float)
    else:
        month = pd.Series(np.nan, index=out.index)
    out["Month"] = month
    out["Month_sin"] = np.sin(2 * np.pi * month / 12.0)
    out["Month_cos"] = np.cos(2 * np.pi * month / 12.0)
    return out


def prepare(df: pd.DataFrame, drop_duplicates: bool = True) -> Tuple[pd.DataFrame, CleaningReport]:
    """Convenience wrapper: :func:`clean_dataframe` then :func:`add_features`."""
    clean, report = clean_dataframe(df, drop_duplicates=drop_duplicates)
    return add_features(clean), report


# ---------------------------------------------------------------------------
# 3. Pre-processing (fitted inside each model → no leakage)
# ---------------------------------------------------------------------------

def build_preprocessor(numeric_features: List[str]) -> ColumnTransformer:
    """Imputation + scaling for numbers, one-hot encoding for the governorate.

    * ``SimpleImputer(strategy="median", add_indicator=True)`` – the median
      is robust to skew, and the indicator columns let the model know a
      value *was* missing (missingness itself can carry information).
    * ``StandardScaler`` – puts every numeric feature on the same scale
      (mean 0, std 1). Essential for distance/weight-based models (KNN,
      Logistic Regression); harmless for tree models.
    * ``OneHotEncoder(handle_unknown="ignore")`` – one binary column per
      governorate; an unseen governorate simply gets all zeros.
    """
    numeric = Pipeline(
        steps=[
            ("impute", SimpleImputer(strategy="median", add_indicator=True)),
            ("scale", StandardScaler()),
        ]
    )
    categorical = Pipeline(
        steps=[
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", numeric, numeric_features),
            ("cat", categorical, CATEGORICAL_COLS),
        ],
        sparse_threshold=0.0,  # always return a dense array
    )


def make_pipeline(model: BaseEstimator, numeric_features: List[str] = FEATURES_FULL) -> Pipeline:
    """Wrap a classifier with the pre-processor into one leak-proof pipeline."""
    return Pipeline(steps=[("prep", build_preprocessor(numeric_features)), ("model", model)])


# ---------------------------------------------------------------------------
# 4. Models
# ---------------------------------------------------------------------------

class DustStormHybrid(BaseEstimator, ClassifierMixin):
    """Missing-data-aware classifier made of two pipelines.

    * ``detector`` – sees every feature (incl. PM10); used when PM10 exists.
    * ``early_warning`` – never sees PM10; used when PM10 is missing.

    Both are trained on the full training set. At prediction time each row
    is routed according to whether its PM10 value is available.
    """

    def __init__(self, detector: Optional[Pipeline] = None, early_warning: Optional[Pipeline] = None):
        self.detector = detector
        self.early_warning = early_warning

    # Default components (used when none are given) ------------------------
    @staticmethod
    def default_detector() -> Pipeline:
        return make_pipeline(
            GradientBoostingClassifier(random_state=RANDOM_STATE), FEATURES_FULL
        )

    @staticmethod
    def default_early_warning() -> Pipeline:
        return make_pipeline(
            RandomForestClassifier(
                n_estimators=300, min_samples_leaf=2, random_state=RANDOM_STATE
            ),
            FEATURES_NO_PM10,
        )

    # scikit-learn API -----------------------------------------------------
    def fit(self, X: pd.DataFrame, y) -> "DustStormHybrid":
        y = np.asarray(y)
        self.detector_ = clone(self.detector or self.default_detector()).fit(X, y)
        self.early_warning_ = clone(self.early_warning or self.default_early_warning()).fit(X, y)
        self.classes_ = self.detector_.classes_
        return self

    def route(self, X: pd.DataFrame) -> np.ndarray:
        """Boolean mask – ``True`` where the early-warning model is used."""
        return X["PM10_ug_m3"].isna().to_numpy()

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        proba = self.detector_.predict_proba(X)
        use_ew = self.route(X)
        if use_ew.any():
            proba[use_ew] = self.early_warning_.predict_proba(X.loc[use_ew])
        return proba

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]


HYBRID_NAME = "Hybrid (GB + RF early-warning)"


def candidate_models() -> Dict[str, BaseEstimator]:
    """All models compared in the experiment (each a full pipeline)."""
    return {
        "Logistic Regression": make_pipeline(
            LogisticRegression(max_iter=2000, random_state=RANDOM_STATE)
        ),
        "KNN (k=7)": make_pipeline(KNeighborsClassifier(n_neighbors=7, weights="distance")),
        "Random Forest": make_pipeline(
            RandomForestClassifier(
                n_estimators=300, min_samples_leaf=1, random_state=RANDOM_STATE
            )
        ),
        "Gradient Boosting": make_pipeline(
            GradientBoostingClassifier(random_state=RANDOM_STATE)
        ),
        HYBRID_NAME: DustStormHybrid(),
    }


def early_warning_model() -> Pipeline:
    """Stand-alone forecasting model that never uses PM10."""
    return DustStormHybrid.default_early_warning()


# ---------------------------------------------------------------------------
# 5. Evaluation
# ---------------------------------------------------------------------------

def metric_row(y_true, y_pred, y_proba) -> Dict[str, float]:
    """Standard binary-classification metrics (positive class = dust storm)."""
    return {
        "Accuracy": accuracy_score(y_true, y_pred),
        "F1": f1_score(y_true, y_pred),
        "Precision": precision_score(y_true, y_pred, zero_division=0),
        "Recall": recall_score(y_true, y_pred, zero_division=0),
        "ROC_AUC": roc_auc_score(y_true, y_proba),
    }


@dataclass
class ExperimentResult:
    """Everything produced by :func:`run_experiment`."""

    train_clean: pd.DataFrame
    report: CleaningReport
    X_train: pd.DataFrame
    X_val: pd.DataFrame
    y_train: np.ndarray
    y_val: np.ndarray
    leaderboard: pd.DataFrame                 # one row per model
    best_name: str
    val_predictions: Dict[str, np.ndarray]    # model → validation P(storm)
    confusion: Dict[str, np.ndarray]          # model → 2×2 confusion matrix
    final_model: DustStormHybrid | BaseEstimator   # refit on ALL training data
    early_warning: Pipeline                   # refit on ALL training data (no PM10)
    early_warning_metrics: Dict[str, float]   # validation metrics of the EW model
    importance: pd.DataFrame                  # permutation importance (both models)


def _model_inputs(df: pd.DataFrame) -> pd.DataFrame:
    """Columns handed to the pipelines (they select what they need)."""
    return df[FEATURES_FULL + CATEGORICAL_COLS]


def run_experiment(
    train_raw: pd.DataFrame,
    val_size: float = 0.2,
    cv_folds: int = 5,
    importance_repeats: int = 10,
) -> ExperimentResult:
    """Clean → split → cross-validate → validate → pick best → refit on all data.

    Model selection uses **cross-validated F1 on the training split only**;
    the validation split is touched once, to report an honest score.
    """
    train_df, report = prepare(train_raw, drop_duplicates=True)
    X = _model_inputs(train_df)
    y = train_df[TARGET].astype(int).to_numpy()

    # Stratified split keeps the storm / no-storm ratio equal in both parts.
    X_tr, X_val, y_tr, y_val = train_test_split(
        X, y, test_size=val_size, stratify=y, random_state=RANDOM_STATE
    )

    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=RANDOM_STATE)
    rows, val_proba, confusion = [], {}, {}
    folds = list(cv.split(X_tr, y_tr))
    pm10_missing = X_tr["PM10_ug_m3"].isna().to_numpy()
    for name, model in candidate_models().items():
        # Manual CV loop: per-fold F1/accuracy + pooled out-of-fold predictions,
        # so we can also score the hard rows where PM10 is missing.
        fold_f1, fold_acc = [], []
        oof = np.zeros_like(y_tr)
        for fit_idx, hold_idx in folds:
            m = clone(model).fit(X_tr.iloc[fit_idx], y_tr[fit_idx])
            p = m.predict(X_tr.iloc[hold_idx])
            oof[hold_idx] = p
            fold_f1.append(f1_score(y_tr[hold_idx], p))
            fold_acc.append(accuracy_score(y_tr[hold_idx], p))
        scores = {
            "test_f1": np.array(fold_f1),
            "test_accuracy": np.array(fold_acc),
            "missing_pm10_acc": accuracy_score(y_tr[pm10_missing], oof[pm10_missing]),
        }
        fitted = clone(model).fit(X_tr, y_tr)
        proba = fitted.predict_proba(X_val)[:, 1]
        pred = (proba >= 0.5).astype(int)
        val_proba[name] = proba
        confusion[name] = confusion_matrix(y_val, pred, labels=[0, 1])
        row = {
            "Model": name,
            "CV_F1_mean": scores["test_f1"].mean(),
            "CV_F1_std": scores["test_f1"].std(),
            "CV_Accuracy_mean": scores["test_accuracy"].mean(),
            "CV_Acc_PM10_missing": scores["missing_pm10_acc"],
        }
        row.update({f"Val_{k}": v for k, v in metric_row(y_val, pred, proba).items()})
        rows.append(row)

    leaderboard = (
        pd.DataFrame(rows)
        .sort_values(["CV_F1_mean", "Val_F1"], ascending=False)
        .reset_index(drop=True)
    )
    best_name = str(leaderboard.loc[0, "Model"])

    # Early-warning model evaluated on its own (what can we forecast without PM10?)
    ew_fitted = early_warning_model().fit(X_tr, y_tr)
    ew_proba = ew_fitted.predict_proba(X_val)[:, 1]
    ew_metrics = metric_row(y_val, (ew_proba >= 0.5).astype(int), ew_proba)

    # Permutation importance on the validation split: how much does F1 drop
    # when one input column is randomly shuffled?
    best_fitted = clone(candidate_models()[best_name]).fit(X_tr, y_tr)
    importance = pd.concat(
        [
            _permutation_table(best_fitted, X_val, y_val, "Final model", importance_repeats),
            _permutation_table(ew_fitted, X_val, y_val, "Early-warning (no PM10)", importance_repeats),
        ],
        ignore_index=True,
    )

    # Final models: refit on ALL cleaned training data for the submission.
    final_model = clone(candidate_models()[best_name]).fit(X, y)
    early_warning = early_warning_model().fit(X, y)

    return ExperimentResult(
        train_clean=train_df,
        report=report,
        X_train=X_tr,
        X_val=X_val,
        y_train=y_tr,
        y_val=y_val,
        leaderboard=leaderboard,
        best_name=best_name,
        val_predictions=val_proba,
        confusion=confusion,
        final_model=final_model,
        early_warning=early_warning,
        early_warning_metrics=ew_metrics,
        importance=importance,
    )


def _permutation_table(model, X_val, y_val, label: str, repeats: int) -> pd.DataFrame:
    """Permutation importance grouped by *original* input column."""
    cols = FEATURES_NO_PM10 + CATEGORICAL_COLS if "no PM10" in label else list(X_val.columns)
    # Month_sin & Month_cos describe one concept (season) → permute together.
    groups = {c: [c] for c in cols if c not in ENGINEERED_COLS}
    groups["Date"] = ENGINEERED_COLS
    rng = np.random.default_rng(RANDOM_STATE)
    base = f1_score(y_val, model.predict(X_val))
    rows = []
    for name, members in groups.items():
        drops = []
        for _ in range(repeats):
            X_perm = X_val.copy()
            perm = rng.permutation(len(X_perm))
            for m in members:
                X_perm[m] = X_perm[m].to_numpy()[perm]
            drops.append(base - f1_score(y_val, model.predict(X_perm)))
        rows.append(
            {"Model": label, "Feature": FEATURE_LABELS.get(name, name),
             "Importance": float(np.mean(drops)), "Std": float(np.std(drops))}
        )
    return pd.DataFrame(rows).sort_values("Importance", ascending=False)


# ---------------------------------------------------------------------------
# 6. Prediction helpers
# ---------------------------------------------------------------------------

def predict_frame(model, raw_df: pd.DataFrame) -> pd.DataFrame:
    """Clean a raw dataframe (keeping every row) and add predictions.

    Returns the cleaned frame plus ``Storm_Probability``, ``Dust_Storm`` and
    (for the hybrid model) ``Model_Used``.
    """
    df, _ = prepare(raw_df, drop_duplicates=False)
    X = _model_inputs(df)
    proba = model.predict_proba(X)[:, 1]
    df["Storm_Probability"] = proba
    df[TARGET] = (proba >= 0.5).astype(int)
    if isinstance(model, DustStormHybrid):
        df["Model_Used"] = np.where(model.route(X), "Early-warning", "Detector")
    return df


def make_submission(model, test_raw: pd.DataFrame) -> pd.DataFrame:
    """Two-column submission exactly as the brief requires: Record_ID, Dust_Storm."""
    preds = predict_frame(model, test_raw)
    sub = pd.DataFrame({ID_COL: test_raw[ID_COL].values, TARGET: preds[TARGET].astype(int).values})
    assert len(sub) == len(test_raw), "submission must contain every test record"
    return sub


def single_record(
    governorate: str,
    date,
    temperature: float,
    humidity: float,
    wind: float,
    pressure: float,
    ndvi: float,
    pm10: Optional[float],
) -> pd.DataFrame:
    """Build a one-row raw dataframe from form inputs (``pm10=None`` → unknown)."""
    return pd.DataFrame(
        [{
            ID_COL: "LIVE-0001",
            "Date": pd.Timestamp(date).strftime("%Y-%m-%d"),
            "Governorate": governorate,
            "Temperature_C": temperature,
            "Humidity_Pct": humidity,
            "Wind_Speed_kmh": wind,
            "Pressure_hPa": pressure,
            "NDVI_Index": ndvi,
            "PM10_ug_m3": np.nan if pm10 is None else pm10,
        }]
    )
