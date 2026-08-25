"""
app/ingestion/validator.py
==========================
IngestValidator — validates a single uploaded CSV before it enters the pipeline.

Rules (all configurable via Settings):
  1. File must be non-empty and parseable as UTF-8 CSV.
  2. Must have at least one column header row.
  3. Must contain at least one numeric column.
  4. Columns with > missing_value_threshold (default 40%) missing values are
     flagged; they are excluded by default (or imputed if configured).
  5. Completely empty columns (100% missing) are always excluded.

Returns a ValidationResult dataclass; never raises on soft failures —
callers decide whether to abort or continue with warnings.
"""

from __future__ import annotations

import io
import logging
from dataclasses import dataclass, field

import pandas as pd
import numpy as np

from app.core.config import settings

logger = logging.getLogger(__name__)


@dataclass
class ColumnReport:
    name: str
    dtype: str
    missing_count: int
    missing_pct: float
    is_numeric: bool
    is_constant: bool
    action: str  # "keep" | "exclude_missing" | "exclude_constant" | "impute"


@dataclass
class ValidationResult:
    valid: bool
    error: str = ""                          # set when valid=False; human-readable
    warnings: list[str] = field(default_factory=list)
    df: pd.DataFrame | None = None           # cleaned dataframe (None if invalid)
    column_reports: list[ColumnReport] = field(default_factory=list)
    excluded_columns: list[str] = field(default_factory=list)
    imputed_columns: list[str] = field(default_factory=list)
    original_shape: tuple[int, int] = (0, 0)
    final_shape: tuple[int, int] = (0, 0)


class IngestValidator:
    """
    Validates and lightly cleans a single CSV file.

    Parameters
    ----------
    missing_threshold : float
        Fraction of missing values above which a column is acted on.
        Default: settings.missing_value_threshold (0.4)
    missing_action : str
        What to do with high-missing columns: "exclude" (default) or "impute".
    """

    def __init__(
        self,
        missing_threshold: float | None = None,
        missing_action: str = "exclude",
    ):
        self.missing_threshold = (
            missing_threshold
            if missing_threshold is not None
            else settings.missing_value_threshold
        )
        self.missing_action = missing_action  # "exclude" | "impute"

    # ── Public API ────────────────────────────────────────────────────────────

    def validate(self, file_bytes: bytes, filename: str = "upload.csv") -> ValidationResult:
        """
        Validate raw CSV bytes. Returns a ValidationResult.
        Result.valid == False means the file must be rejected.
        """
        result = ValidationResult(valid=False)

        # ── Step 1: Non-empty ────────────────────────────────────────────────
        if not file_bytes or len(file_bytes.strip()) == 0:
            result.error = f"'{filename}': File is empty."
            return result

        # ── Step 2: Parseable as CSV ─────────────────────────────────────────
        try:
            df = pd.read_csv(
                io.BytesIO(file_bytes),
                encoding="utf-8",
                on_bad_lines="warn",
            )
        except Exception as exc:
            result.error = f"'{filename}': Could not parse as CSV — {exc}"
            return result

        if df.empty:
            result.error = f"'{filename}': CSV parsed but contains no data rows."
            return result

        if len(df.columns) == 0:
            result.error = f"'{filename}': CSV has no columns."
            return result

        result.original_shape = df.shape

        # ── Step 3: At least one numeric column ──────────────────────────────
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        if not numeric_cols:
            result.error = (
                f"'{filename}': No numeric columns found. "
                "The pipeline requires at least one numeric column for anomaly detection."
            )
            return result

        # ── Step 4: Analyse each column ──────────────────────────────────────
        col_reports: list[ColumnReport] = []
        excluded: list[str] = []
        imputed: list[str] = []

        for col in df.columns:
            n_missing = int(df[col].isna().sum())
            missing_pct = n_missing / len(df)
            is_numeric = col in numeric_cols
            is_constant = df[col].nunique(dropna=True) <= 1

            action = "keep"

            if missing_pct == 1.0:
                action = "exclude_missing"
                excluded.append(col)
                result.warnings.append(
                    f"Column '{col}' is 100% missing — excluded."
                )
            elif missing_pct > self.missing_threshold:
                if self.missing_action == "impute" and is_numeric:
                    action = "impute"
                    imputed.append(col)
                    result.warnings.append(
                        f"Column '{col}' is {missing_pct:.0%} missing — imputing with median."
                    )
                else:
                    action = "exclude_missing"
                    excluded.append(col)
                    result.warnings.append(
                        f"Column '{col}' is {missing_pct:.0%} missing "
                        f"(>{self.missing_threshold:.0%} threshold) — excluded."
                    )
            elif is_constant:
                action = "exclude_constant"
                excluded.append(col)
                result.warnings.append(
                    f"Column '{col}' has constant value — excluded (zero variance)."
                )

            col_reports.append(ColumnReport(
                name=col,
                dtype=str(df[col].dtype),
                missing_count=n_missing,
                missing_pct=round(missing_pct, 4),
                is_numeric=is_numeric,
                is_constant=is_constant,
                action=action,
            ))

        # ── Step 5: Apply column actions ─────────────────────────────────────
        # Impute before dropping
        for col in imputed:
            median_val = df[col].median()
            df[col] = df[col].fillna(median_val)

        # Drop excluded columns
        cols_to_drop = [r.name for r in col_reports if r.action in ("exclude_missing", "exclude_constant")]
        df = df.drop(columns=cols_to_drop, errors="ignore")

        # Re-check numeric columns after exclusion
        remaining_numeric = df.select_dtypes(include=[np.number]).columns.tolist()
        if not remaining_numeric:
            result.error = (
                f"'{filename}': After excluding high-missing/constant columns, "
                "no numeric columns remain. Cannot proceed."
            )
            return result

        # ── Step 6: Fill remaining missing values (simple imputation) ────────
        for col in df.select_dtypes(include=[np.number]).columns:
            if df[col].isna().any():
                df[col] = df[col].fillna(df[col].median())

        for col in df.select_dtypes(exclude=[np.number]).columns:
            if df[col].isna().any():
                mode_val = df[col].mode()
                fill_val = mode_val.iloc[0] if len(mode_val) > 0 else "unknown"
                df[col] = df[col].fillna(fill_val)

        result.valid = True
        result.df = df.reset_index(drop=True)
        result.column_reports = col_reports
        result.excluded_columns = excluded
        result.imputed_columns = imputed
        result.final_shape = df.shape

        logger.info(
            f"Validated '{filename}': {result.original_shape} → {result.final_shape}, "
            f"excluded={excluded}, imputed={imputed}, warnings={len(result.warnings)}"
        )
        return result
