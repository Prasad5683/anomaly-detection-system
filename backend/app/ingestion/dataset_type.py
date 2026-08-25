"""
app/ingestion/dataset_type.py
==============================
Heuristically detects which of the three known dataset schemas a DataFrame
most closely matches, based on column name signatures.
"""

from __future__ import annotations
import pandas as pd

SIGNATURES: dict[str, list[str]] = {
    "mgnrega":  ["job_card_id", "days_worked", "wage_per_day", "attendance_ratio"],
    "census":   ["district_id", "total_population", "literacy_rate", "sex_ratio"],
    "election": ["constituency_id", "votes_polled", "voter_turnout_pct", "booth_count"],
}


def detect_dataset_type(df: pd.DataFrame, hint: str | None = None) -> str:
    """
    Returns "mgnrega", "census", "election", or "generic".
    hint: optional user-supplied value that overrides detection.
    """
    if hint and hint in SIGNATURES:
        return hint

    cols_lower = {c.lower() for c in df.columns}
    scores: dict[str, int] = {}
    for dtype, sig_cols in SIGNATURES.items():
        scores[dtype] = sum(1 for sc in sig_cols if sc.lower() in cols_lower)

    best = max(scores, key=lambda k: scores[k])
    if scores[best] >= 2:
        return best
    return "generic"
