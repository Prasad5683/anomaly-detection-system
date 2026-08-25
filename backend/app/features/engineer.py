"""
app/features/engineer.py
=========================
FeatureEngineer — the main feature engineering class.

Pipeline:
  1. Call domain-specific feature builder (adds engineered columns)
  2. Drop internal/metadata columns (_source_file, _entity_key)
  3. Drop constant-value columns (zero variance) — log each one
  4. Separate numeric vs categorical columns
  5. Label-encode categoricals (simple integer encoding, explainable in viva)
  6. StandardScaler on all numerics
  7. Return feature matrix X (np.ndarray), feature_names, scaler, and
     per-feature train statistics (mean/std/min/max) for explanation use

The 'is_anomaly' column (ground truth) is excluded from feature matrix X
but preserved in the returned stats dict for evaluation.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, LabelEncoder

from app.features.domain_features import (
    build_census_features,
    build_mgnrega_features,
    build_election_features,
    build_generic_features,
)

logger = logging.getLogger(__name__)

# Columns that should never enter the feature matrix
_EXCLUDE_ALWAYS = {
    "is_anomaly",       # ground truth — not a model input
    "_source_file",
    "_entity_key",
    "district_id",      # ID columns — high cardinality, no numeric meaning
    "job_card_id",
    "constituency_id",
    "candidate_name",
    "beneficiary_name",
    "district",         # will be label-encoded only if few unique values
    "state",
    "constituency_name",
    "scheme_code",
    "party",
}


@dataclass
class FeatureEngineerResult:
    X: np.ndarray                           # scaled feature matrix, shape (n_records, n_features)
    feature_names: list[str]                # column names matching X columns
    scaler: StandardScaler                  # fitted scaler (for inverse transform)
    train_stats: dict[str, dict[str, float]]# {feature: {mean, std, min, max}}
    dropped_columns: list[str] = field(default_factory=list)
    encoded_columns: list[str] = field(default_factory=list)
    n_records: int = 0


class FeatureEngineer:
    """
    Builds and scales the feature matrix from a fused DataFrame.

    Parameters
    ----------
    dataset_type : str
        "census" | "mgnrega" | "election" | "generic"
    max_categorical_cardinality : int
        Categorical columns with more unique values than this are dropped
        (too high cardinality to encode usefully). Default: 50.
    """

    def __init__(
        self,
        dataset_type: str = "generic",
        max_categorical_cardinality: int = 50,
    ):
        self.dataset_type = dataset_type.lower()
        self.max_categorical_cardinality = max_categorical_cardinality
        self._scaler: StandardScaler | None = None
        self._label_encoders: dict[str, LabelEncoder] = {}

    # ── Public API ────────────────────────────────────────────────────────────

    def fit_transform(self, df: pd.DataFrame) -> tuple[np.ndarray, list[str], StandardScaler, dict]:
        """
        Build features from df. Returns (X, feature_names, scaler, train_stats).
        """
        result = self._build(df)
        return result.X, result.feature_names, result.scaler, result.train_stats

    def _build(self, df: pd.DataFrame) -> FeatureEngineerResult:
        dropped: list[str] = []
        encoded: list[str] = []

        # ── Step 1: Domain feature construction ──────────────────────────────
        df = self._apply_domain_features(df)

        # ── Step 2: Drop metadata / ID / excluded columns ────────────────────
        cols_to_drop = [c for c in df.columns if c in _EXCLUDE_ALWAYS]
        if cols_to_drop:
            logger.info(f"Dropping excluded columns: {cols_to_drop}")
            df = df.drop(columns=cols_to_drop, errors="ignore")
            dropped.extend(cols_to_drop)

        # ── Step 3: Drop constant columns (zero variance) ────────────────────
        for col in list(df.columns):
            if df[col].nunique(dropna=True) <= 1:
                logger.info(f"Dropping constant column: '{col}'")
                df = df.drop(columns=[col])
                dropped.append(col)

        # ── Step 4: Handle categoricals ──────────────────────────────────────
        cat_cols = df.select_dtypes(exclude=[np.number]).columns.tolist()
        for col in cat_cols:
            n_unique = df[col].nunique()
            if n_unique > self.max_categorical_cardinality:
                logger.info(
                    f"Dropping high-cardinality categorical '{col}' "
                    f"({n_unique} unique values > {self.max_categorical_cardinality})"
                )
                df = df.drop(columns=[col])
                dropped.append(col)
            else:
                le = LabelEncoder()
                df[col] = le.fit_transform(df[col].astype(str))
                self._label_encoders[col] = le
                encoded.append(col)
                logger.info(f"Label-encoded '{col}' ({n_unique} categories)")

        # ── Step 5: Drop any remaining non-numeric columns ────────────────────
        non_numeric = df.select_dtypes(exclude=[np.number]).columns.tolist()
        if non_numeric:
            logger.warning(f"Dropping remaining non-numeric columns: {non_numeric}")
            df = df.drop(columns=non_numeric)
            dropped.extend(non_numeric)

        # ── Step 6: Final null fill (should be minimal after ingestion) ──────
        df = df.fillna(df.median(numeric_only=True))

        feature_names = list(df.columns)
        if not feature_names:
            raise ValueError("No features remain after engineering. Check input data.")

        X_raw = df.values.astype(np.float64)

        # ── Step 7: Compute train stats BEFORE scaling (for explanations) ────
        train_stats: dict[str, dict[str, float]] = {}
        for i, name in enumerate(feature_names):
            col_vals = X_raw[:, i]
            train_stats[name] = {
                "mean": float(np.mean(col_vals)),
                "std": float(np.std(col_vals)) if np.std(col_vals) > 0 else 1.0,
                "min": float(np.min(col_vals)),
                "max": float(np.max(col_vals)),
            }

        # ── Step 8: StandardScaler ────────────────────────────────────────────
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X_raw)
        self._scaler = scaler

        logger.info(
            f"FeatureEngineer: {X_scaled.shape[0]} records × {X_scaled.shape[1]} features | "
            f"dropped={dropped} | encoded={encoded}"
        )

        return FeatureEngineerResult(
            X=X_scaled,
            feature_names=feature_names,
            scaler=scaler,
            train_stats=train_stats,
            dropped_columns=dropped,
            encoded_columns=encoded,
            n_records=len(df),
        )

    def _apply_domain_features(self, df: pd.DataFrame) -> pd.DataFrame:
        builders = {
            "mgnrega": build_mgnrega_features,
            "census": build_census_features,
            "election": build_election_features,
        }
        builder = builders.get(self.dataset_type, build_generic_features)
        return builder(df)

    # ── Utilities ─────────────────────────────────────────────────────────────

    def get_feature_summary(self, feature_names: list[str], train_stats: dict) -> list[dict]:
        """Return a list of feature summary dicts for the API response."""
        return [
            {
                "name": name,
                "mean": round(train_stats[name]["mean"], 4),
                "std": round(train_stats[name]["std"], 4),
                "min": round(train_stats[name]["min"], 4),
                "max": round(train_stats[name]["max"], 4),
            }
            for name in feature_names
            if name in train_stats
        ]
