"""
app/detection/hysteresis.py
=============================
HysteresisDetector — catches sustained or sudden deviations that Isolation
Forest and point-wise z-score might miss.

What is hysteresis-based detection?
  In control theory, a hysteresis comparator avoids "chattering" around a
  threshold. Here we apply it to time-ordered numeric fields:
    - A flag is SET when a value crosses HIGH_THRESHOLD = mean + high_k * std
    - The flag is only CLEARED when the value drops below LOW_THRESHOLD = mean + low_k * std
    - This prevents a record that oscillates near the boundary from generating
      repeated noisy alerts; a genuine spike stays flagged until the series
      truly returns to normal.

Group-level statistics:
  Each group (district, constituency, scheme, etc.) gets its own mean/std
  baseline. The detector tries to identify a "group" column automatically
  from known column name patterns.

Time ordering:
  Sequences are sorted by a "time" column (year, month, election_year, etc.)
  within each group before applying the hysteresis logic.

Output per record (in original row order):
  flags[i]           — True if hysteresis flag was active for this record
  hysteresis_field   — name of the field that triggered the flag (or "")
  flag_details       — dict with context for that record
"""

from __future__ import annotations
import logging
from typing import Any

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# Columns that carry time-series-like values worth monitoring
_TIME_SERIES_CANDIDATES = [
    "votes_polled", "total_wage", "wage_per_day", "days_worked",
    "voter_turnout_pct", "total_population", "attendance_ratio",
    "yoy_vote_change_pct", "monthly_wage_z",
]

# Columns that identify a "group" for regional grouping
_GROUP_CANDIDATES = [
    "district", "constituency_id", "state", "scheme_code",
]

# Time ordering columns
_TIME_CANDIDATES = [
    "month", "year", "election_year",
]


class HysteresisDetector:
    """
    Detects sustained or sudden deviations using a group-level hysteresis
    comparator on selected time-series-like columns.

    Parameters
    ----------
    high_k : float
        Upper threshold multiplier: flag set when |value - mean| > high_k * std.
        Default: 2.5
    low_k : float
        Lower threshold multiplier: flag cleared when |value - mean| < low_k * std.
        Default: 1.5
    min_group_size : int
        Minimum records in a group to compute reliable statistics. Default: 3.
    """

    def __init__(
        self,
        high_k: float = 2.5,
        low_k: float = 1.5,
        min_group_size: int = 3,
    ):
        self.high_k = high_k
        self.low_k = low_k
        self.min_group_size = min_group_size

    def detect(
        self,
        df: pd.DataFrame,
        feature_names: list[str] | None = None,
    ) -> dict:
        """
        Run hysteresis detection on df.

        Returns dict with keys:
          flags            : list[bool] — per original row index
          triggered_field  : list[str]  — which field triggered (or "")
          n_anomalies      : int
        """
        n = len(df)
        if n == 0:
            return {"flags": [], "triggered_field": [], "n_anomalies": 0}

        # Initialise all flags as False
        flags = [False] * n
        triggered_field = [""] * n

        # Identify which columns to monitor
        monitor_cols = [
            c for c in _TIME_SERIES_CANDIDATES
            if c in df.columns
        ]
        # Also include engineered features if present
        if feature_names:
            for fn in feature_names:
                if fn not in monitor_cols and fn in df.columns:
                    monitor_cols.append(fn)

        if not monitor_cols:
            logger.info("Hysteresis: no time-series columns found — skipping")
            return {"flags": flags, "triggered_field": triggered_field, "n_anomalies": 0}

        # Identify group column
        group_col = next(
            (c for c in _GROUP_CANDIDATES if c in df.columns),
            None,
        )

        # Identify time column
        time_col = next(
            (c for c in _TIME_CANDIDATES if c in df.columns),
            None,
        )

        for target_col in monitor_cols:
            col_flags, col_triggered = self._detect_column(
                df, target_col, group_col, time_col
            )
            # Merge: if already flagged, keep; if new flag, set
            for i in range(n):
                if col_flags[i] and not flags[i]:
                    flags[i] = True
                    triggered_field[i] = target_col

        n_anomalies = sum(flags)
        logger.info(
            f"Hysteresis: {n_anomalies}/{n} records flagged "
            f"(high_k={self.high_k}, low_k={self.low_k})"
        )

        return {
            "flags": flags,
            "triggered_field": triggered_field,
            "n_anomalies": n_anomalies,
        }

    def _detect_column(
        self,
        df: pd.DataFrame,
        target_col: str,
        group_col: str | None,
        time_col: str | None,
    ) -> tuple[list[bool], list[str]]:
        """
        Apply hysteresis logic for one column.
        Returns (flags_array, triggered_field_array) both len = len(df).
        """
        n = len(df)
        flags = [False] * n
        triggered = [""] * n

        if df[target_col].dtype not in [np.float64, np.float32, np.int64, np.int32, float, int]:
            try:
                col_vals = pd.to_numeric(df[target_col], errors="coerce")
            except Exception:
                return flags, triggered
        else:
            col_vals = df[target_col]

        working_df = df.copy()
        working_df["_hysteresis_val"] = col_vals.values
        working_df["_orig_index"] = np.arange(n)

        # Define groups
        if group_col and group_col in working_df.columns:
            groups = working_df.groupby(group_col, sort=False)
        else:
            groups = [(None, working_df)]  # single group

        for group_key, group in groups:
            if len(group) < self.min_group_size:
                continue

            # Sort by time within group
            if time_col and time_col in group.columns:
                group = group.sort_values(time_col)

            vals = group["_hysteresis_val"].values
            orig_indices = group["_orig_index"].values

            # Compute group-level baseline (on non-NaN values)
            valid_vals = vals[~np.isnan(vals)]
            if len(valid_vals) < self.min_group_size:
                continue

            group_mean = float(np.mean(valid_vals))
            group_std = float(np.std(valid_vals))

            if group_std < 1e-9:
                continue  # all same value → no deviation possible

            high_thresh = group_mean + self.high_k * group_std
            low_thresh = group_mean + self.low_k * group_std
            # Also check negative side
            high_thresh_neg = group_mean - self.high_k * group_std
            low_thresh_neg = group_mean - self.low_k * group_std

            # Hysteresis state machine
            flag_active = False
            for j, (val, orig_idx) in enumerate(zip(vals, orig_indices)):
                if np.isnan(val):
                    continue

                if not flag_active:
                    # Check if value exceeds high threshold (either direction)
                    if val > high_thresh or val < high_thresh_neg:
                        flag_active = True
                else:
                    # Flag clears only when value returns inside low threshold band
                    if low_thresh_neg <= val <= low_thresh:
                        flag_active = False

                if flag_active:
                    flags[int(orig_idx)] = True
                    triggered[int(orig_idx)] = target_col

        return flags, triggered
