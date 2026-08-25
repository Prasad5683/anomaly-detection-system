"""
app/features/domain_features.py
================================
Domain-specific feature construction for each dataset type.

Each builder function receives the fused DataFrame and returns a new DataFrame
with additional engineered columns appended. Original columns are preserved so
the engineer can later decide what to pass to the model.

Viva explanation for each feature is inline as a comment.
"""

from __future__ import annotations
import logging
import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


# ── MGNREGA Features ──────────────────────────────────────────────────────────

def build_mgnrega_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Build engineered features for MGNREGA wage/attendance records.

    New columns added:
      wage_consistency_flag   — 1 if total_wage ≠ days_worked × wage_per_day (ratio deviation > 5%)
      wage_deviation_ratio    — (total_wage - expected_wage) / expected_wage
      district_wage_mean      — mean wage_per_day for this district (regional baseline)
      wage_vs_district_ratio  — wage_per_day / district mean (how many × above average)
      district_attendance_mean— mean attendance_ratio for this district
      attendance_deviation    — attendance_ratio - district mean
      days_worked_norm        — days_worked / 26 (fraction of full working month)
      monthly_wage_z          — z-score of total_wage within month×district group
    """
    out = df.copy()

    # wage_consistency_flag: total_wage should equal days_worked × wage_per_day
    if all(c in out.columns for c in ["total_wage", "days_worked", "wage_per_day"]):
        expected_wage = out["days_worked"] * out["wage_per_day"]
        # Avoid division by zero
        safe_expected = expected_wage.replace(0, np.nan)
        out["wage_deviation_ratio"] = (
            (out["total_wage"] - expected_wage) / safe_expected.abs()
        ).fillna(0.0)
        out["wage_consistency_flag"] = (out["wage_deviation_ratio"].abs() > 0.05).astype(float)

    # district-level baseline for wage_per_day
    if "district" in out.columns and "wage_per_day" in out.columns:
        district_wage = out.groupby("district")["wage_per_day"].transform("mean")
        out["district_wage_mean"] = district_wage
        safe_mean = district_wage.replace(0, np.nan)
        out["wage_vs_district_ratio"] = (out["wage_per_day"] / safe_mean).fillna(1.0)

    # district-level baseline for attendance_ratio
    if "district" in out.columns and "attendance_ratio" in out.columns:
        dist_att = out.groupby("district")["attendance_ratio"].transform("mean")
        out["district_attendance_mean"] = dist_att
        out["attendance_deviation"] = out["attendance_ratio"] - dist_att

    # days_worked normalised to [0,1] range for a 26-working-day month
    if "days_worked" in out.columns:
        out["days_worked_norm"] = out["days_worked"] / 26.0

    # monthly wage z-score within district×month group
    if all(c in out.columns for c in ["total_wage", "district", "month"]):
        def _zscore_group(series: pd.Series) -> pd.Series:
            std = series.std()
            if std == 0 or pd.isna(std):
                return pd.Series(0.0, index=series.index)
            return (series - series.mean()) / std

        out["monthly_wage_z"] = (
            out.groupby(["district", "month"])["total_wage"]
            .transform(_zscore_group)
            .fillna(0.0)
        )

    logger.info(f"MGNREGA features built: {list(out.columns)}")
    return out


# ── Census Features ───────────────────────────────────────────────────────────

def build_census_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Build engineered features for Census demographic records.

    New columns added:
      urban_rural_consistency — abs(urban+rural - total_pop) / total_pop
      sex_ratio_deviation     — sex_ratio - state mean sex_ratio
      literacy_deviation      — literacy_rate - state mean literacy_rate
      pop_density_proxy       — total_population / household_count
      urban_fraction          — urban_population / total_population
      state_pop_mean          — mean total_population for this state
      pop_vs_state_ratio      — total_pop / state mean (relative size)
    """
    out = df.copy()

    # urban + rural consistency: should sum to total_population
    if all(c in out.columns for c in ["urban_population", "rural_population", "total_population"]):
        sum_ur = out["urban_population"] + out["rural_population"]
        safe_total = out["total_population"].replace(0, np.nan)
        out["urban_rural_consistency"] = (
            (sum_ur - out["total_population"]).abs() / safe_total.abs()
        ).fillna(0.0)

    # state-level sex_ratio baseline
    if "state" in out.columns and "sex_ratio" in out.columns:
        state_sr = out.groupby("state")["sex_ratio"].transform("mean")
        out["sex_ratio_deviation"] = out["sex_ratio"] - state_sr

    # state-level literacy baseline
    if "state" in out.columns and "literacy_rate" in out.columns:
        state_lit = out.groupby("state")["literacy_rate"].transform("mean")
        out["literacy_deviation"] = out["literacy_rate"] - state_lit

    # population density proxy
    if all(c in out.columns for c in ["total_population", "household_count"]):
        safe_hh = out["household_count"].replace(0, np.nan)
        out["pop_density_proxy"] = (out["total_population"] / safe_hh).fillna(0.0)

    # urban fraction
    if all(c in out.columns for c in ["urban_population", "total_population"]):
        safe_total = out["total_population"].replace(0, np.nan)
        out["urban_fraction"] = (out["urban_population"] / safe_total).fillna(0.0)

    # state population baseline
    if "state" in out.columns and "total_population" in out.columns:
        state_pop = out.groupby("state")["total_population"].transform("mean")
        out["state_pop_mean"] = state_pop
        safe_state = state_pop.replace(0, np.nan)
        out["pop_vs_state_ratio"] = (out["total_population"] / safe_state).fillna(1.0)

    logger.info(f"Census features built: {list(out.columns)}")
    return out


# ── Election Features ─────────────────────────────────────────────────────────

def build_election_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Build engineered features for Election voting records.

    New columns added:
      turnout_consistency     — abs(computed_turnout - reported_turnout_pct) / 100
      votes_per_booth         — votes_polled / booth_count (avg votes per booth)
      votes_vs_registered     — votes_polled / total_registered_voters
      state_turnout_mean      — mean voter_turnout_pct for this state
      turnout_deviation       — voter_turnout_pct - state mean
      yoy_vote_change_pct     — % change in votes_polled vs prior election_year for same constituency
    """
    out = df.copy()

    # turnout consistency: votes/registered should match reported turnout_pct
    if all(c in out.columns for c in ["votes_polled", "total_registered_voters", "voter_turnout_pct"]):
        safe_reg = out["total_registered_voters"].replace(0, np.nan)
        computed_turnout = (out["votes_polled"] / safe_reg * 100).fillna(0.0)
        out["votes_vs_registered"] = (out["votes_polled"] / safe_reg).fillna(0.0)
        out["turnout_consistency"] = (
            (computed_turnout - out["voter_turnout_pct"]).abs() / 100.0
        )

    # votes per booth
    if all(c in out.columns for c in ["votes_polled", "booth_count"]):
        safe_booths = out["booth_count"].replace(0, np.nan)
        out["votes_per_booth"] = (out["votes_polled"] / safe_booths).fillna(0.0)

    # state-level turnout baseline
    if "state" in out.columns and "voter_turnout_pct" in out.columns:
        state_turnout = out.groupby("state")["voter_turnout_pct"].transform("mean")
        out["state_turnout_mean"] = state_turnout
        out["turnout_deviation"] = out["voter_turnout_pct"] - state_turnout

    # year-over-year vote change per constituency
    if all(c in out.columns for c in ["constituency_id", "election_year", "votes_polled"]):
        out_sorted = out.sort_values(["constituency_id", "election_year"])
        out_sorted["prev_votes"] = out_sorted.groupby("constituency_id")["votes_polled"].shift(1)
        safe_prev = out_sorted["prev_votes"].replace(0, np.nan)
        out_sorted["yoy_vote_change_pct"] = (
            (out_sorted["votes_polled"] - out_sorted["prev_votes"]) / safe_prev * 100
        ).fillna(0.0)
        # Re-align index
        out["yoy_vote_change_pct"] = out_sorted["yoy_vote_change_pct"].reindex(out.index).fillna(0.0)

    logger.info(f"Election features built: {list(out.columns)}")
    return out


# ── Generic Fallback Features ─────────────────────────────────────────────────

def build_generic_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Generic feature builder for unknown dataset types.
    Adds z-score columns for each numeric column as baseline features.
    """
    out = df.copy()
    numeric_cols = out.select_dtypes(include=[np.number]).columns.tolist()

    for col in numeric_cols:
        std = out[col].std()
        if std > 0:
            out[f"{col}_zscore"] = (out[col] - out[col].mean()) / std
        else:
            out[f"{col}_zscore"] = 0.0

    logger.info(f"Generic features built for {len(numeric_cols)} numeric cols")
    return out
