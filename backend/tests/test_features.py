"""
tests/test_features.py
=======================
Unit tests for the Feature Engineering module.
Run with: pytest tests/test_features.py -v
"""

import numpy as np
import pandas as pd
import pytest

from app.features.engineer import FeatureEngineer
from app.features.domain_features import (
    build_mgnrega_features,
    build_census_features,
    build_election_features,
    build_generic_features,
)


# ── Fixtures ─────────────────────────────────────────────────────────────────

def make_mgnrega_df(n=60) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    districts = rng.choice(["Pune", "Nashik", "Kolhapur"], n)
    months = rng.integers(1, 5, n)
    days = rng.integers(5, 26, n).astype(float)
    wage = rng.uniform(200, 350, n)
    return pd.DataFrame({
        "job_card_id": [f"JC{i:06d}" for i in range(n)],
        "district": districts,
        "state": ["Maharashtra"] * n,
        "year": [2023] * n,
        "month": months,
        "beneficiary_name": [f"Person {i}" for i in range(n)],
        "days_worked": days,
        "wage_per_day": wage,
        "total_wage": days * wage,          # consistent
        "attendance_ratio": (days / 26).round(3),
        "scheme_code": rng.choice(["PMAY", "MGNREGS-A"], n),
        "is_anomaly": [0] * n,
    })


def make_census_df(n=50) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    states = rng.choice(["Maharashtra", "Karnataka"], n)
    total_pop = rng.integers(200_000, 2_000_000, n).astype(float)
    male_pop = (total_pop * rng.uniform(0.50, 0.53, n)).astype(int).astype(float)
    female_pop = total_pop - male_pop
    urban_pop = (total_pop * rng.uniform(0.3, 0.7, n)).astype(int).astype(float)
    rural_pop = total_pop - urban_pop
    return pd.DataFrame({
        "district_id": [f"D{i:04d}" for i in range(n)],
        "district": [f"District_{i}" for i in range(n)],
        "state": states,
        "year": rng.choice([2011, 2021], n),
        "total_population": total_pop,
        "male_population": male_pop,
        "female_population": female_pop,
        "literacy_rate": rng.uniform(55, 90, n),
        "sex_ratio": (female_pop / male_pop * 1000).round(1),
        "household_count": (total_pop / rng.uniform(4, 5.5, n)).astype(int).astype(float),
        "urban_population": urban_pop,
        "rural_population": rural_pop,
        "is_anomaly": [0] * n,
    })


def make_election_df(n=60) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    states = rng.choice(["Maharashtra", "Karnataka"], n)
    registered = rng.integers(80_000, 400_000, n).astype(float)
    turnout = rng.uniform(0.45, 0.80, n)
    votes = (registered * turnout).astype(int).astype(float)
    return pd.DataFrame({
        "constituency_id": [f"C{i:05d}" for i in range(n)],
        "constituency_name": [f"Const_{i}" for i in range(n)],
        "state": states,
        "election_year": rng.choice([2019, 2024], n),
        "candidate_name": [f"Cand_{i}" for i in range(n)],
        "party": rng.choice(["INC", "BJP", "BSP"], n),
        "votes_polled": votes,
        "total_registered_voters": registered,
        "voter_turnout_pct": (turnout * 100).round(2),
        "booth_count": rng.integers(100, 500, n).astype(float),
        "is_anomaly": [0] * n,
    })


# ── Domain feature builder tests ──────────────────────────────────────────────

class TestDomainFeatures:

    def test_mgnrega_adds_wage_consistency(self):
        df = make_mgnrega_df()
        out = build_mgnrega_features(df)
        assert "wage_consistency_flag" in out.columns
        assert "wage_deviation_ratio" in out.columns

    def test_mgnrega_wage_deviation_ratio_zero_for_consistent_rows(self):
        df = make_mgnrega_df()
        out = build_mgnrega_features(df)
        # All rows in fixture are consistent (total_wage = days × wage)
        assert (out["wage_deviation_ratio"].abs() < 0.01).all()
        assert (out["wage_consistency_flag"] == 0).all()

    def test_mgnrega_detects_inconsistent_wage(self):
        df = make_mgnrega_df(10)
        df.loc[3, "total_wage"] = df.loc[3, "total_wage"] * 3  # inject inconsistency
        out = build_mgnrega_features(df)
        assert out.loc[3, "wage_consistency_flag"] == 1.0

    def test_mgnrega_adds_district_wage_ratio(self):
        df = make_mgnrega_df()
        out = build_mgnrega_features(df)
        assert "wage_vs_district_ratio" in out.columns
        # Normal rows should have ratio close to 1.0
        assert out["wage_vs_district_ratio"].between(0.5, 2.0).mean() > 0.9

    def test_mgnrega_monthly_wage_z_is_bounded(self):
        df = make_mgnrega_df()
        out = build_mgnrega_features(df)
        assert "monthly_wage_z" in out.columns
        # Z-scores for normal data should mostly be within ±3
        assert out["monthly_wage_z"].abs().mean() < 3.0

    def test_census_adds_urban_rural_consistency(self):
        df = make_census_df()
        out = build_census_features(df)
        assert "urban_rural_consistency" in out.columns
        # All rows consistent → consistency should be ~0
        assert (out["urban_rural_consistency"] < 0.01).all()

    def test_census_detects_urban_rural_inconsistency(self):
        df = make_census_df(10)
        df.loc[2, "urban_population"] = df.loc[2, "total_population"] + 500_000
        out = build_census_features(df)
        assert out.loc[2, "urban_rural_consistency"] > 0.1

    def test_census_adds_sex_ratio_deviation(self):
        df = make_census_df()
        out = build_census_features(df)
        assert "sex_ratio_deviation" in out.columns

    def test_election_adds_turnout_consistency(self):
        df = make_election_df()
        out = build_election_features(df)
        assert "turnout_consistency" in out.columns

    def test_election_detects_turnout_inconsistency(self):
        df = make_election_df(20)
        df.loc[5, "voter_turnout_pct"] = 95.0  # actual turnout is ~60%
        out = build_election_features(df)
        assert out.loc[5, "turnout_consistency"] > 0.1

    def test_election_adds_votes_per_booth(self):
        df = make_election_df()
        out = build_election_features(df)
        assert "votes_per_booth" in out.columns

    def test_election_yoy_vote_change_computed(self):
        # Need both years for same constituency
        rng = np.random.default_rng(7)
        df = pd.DataFrame({
            "constituency_id": ["C001", "C001", "C002", "C002"],
            "constituency_name": ["A", "A", "B", "B"],
            "state": ["MH", "MH", "KA", "KA"],
            "election_year": [2019, 2024, 2019, 2024],
            "candidate_name": ["X", "X", "Y", "Y"],
            "party": ["INC", "INC", "BJP", "BJP"],
            "votes_polled": [100_000.0, 120_000.0, 80_000.0, 85_000.0],
            "total_registered_voters": [200_000.0] * 4,
            "voter_turnout_pct": [50.0, 60.0, 40.0, 42.5],
            "booth_count": [200.0, 200.0, 150.0, 150.0],
            "is_anomaly": [0] * 4,
        })
        out = build_election_features(df)
        assert "yoy_vote_change_pct" in out.columns
        # C001: 20% increase from 100k→120k
        c001_2024 = out[(out["constituency_id"] == "C001") & (out["election_year"] == 2024)]
        assert abs(c001_2024.iloc[0]["yoy_vote_change_pct"] - 20.0) < 0.1


# ── FeatureEngineer tests ─────────────────────────────────────────────────────

class TestFeatureEngineer:

    def test_output_shape_matches_records(self):
        df = make_mgnrega_df(80)
        eng = FeatureEngineer(dataset_type="mgnrega")
        X, names, scaler, stats = eng.fit_transform(df)
        assert X.shape[0] == 80
        assert X.shape[1] == len(names)

    def test_no_constant_columns_in_output(self):
        df = make_mgnrega_df(80)
        df["constant_col"] = 99.9  # inject constant
        eng = FeatureEngineer(dataset_type="mgnrega")
        X, names, scaler, stats = eng.fit_transform(df)
        # Verify all columns have non-zero variance
        assert all(X[:, i].std() > 0 for i in range(X.shape[1])), \
            "Found constant column in feature matrix"

    def test_is_anomaly_excluded_from_X(self):
        df = make_mgnrega_df(50)
        eng = FeatureEngineer(dataset_type="mgnrega")
        X, names, scaler, stats = eng.fit_transform(df)
        assert "is_anomaly" not in names

    def test_scaling_produces_near_zero_mean(self):
        df = make_census_df(100)
        eng = FeatureEngineer(dataset_type="census")
        X, names, scaler, stats = eng.fit_transform(df)
        # StandardScaler should give ~0 mean, ~1 std per column
        col_means = X.mean(axis=0)
        assert np.allclose(col_means, 0.0, atol=1e-9), \
            f"Column means not near zero: {col_means}"

    def test_scaling_produces_unit_std(self):
        df = make_census_df(100)
        eng = FeatureEngineer(dataset_type="census")
        X, names, scaler, stats = eng.fit_transform(df)
        col_stds = X.std(axis=0)
        # All stds should be ~1 (allow small tolerance for constant-ish cols)
        assert np.allclose(col_stds, 1.0, atol=0.1), \
            f"Column stds not near 1: {col_stds}"

    def test_train_stats_populated(self):
        df = make_census_df(50)
        eng = FeatureEngineer(dataset_type="census")
        X, names, scaler, stats = eng.fit_transform(df)
        for name in names:
            assert name in stats
            assert "mean" in stats[name]
            assert "std" in stats[name]
            assert stats[name]["std"] > 0

    def test_categorical_columns_encoded(self):
        df = make_mgnrega_df(60)
        eng = FeatureEngineer(dataset_type="mgnrega")
        X, names, scaler, stats = eng.fit_transform(df)
        # Feature matrix must be entirely numeric
        assert X.dtype in (np.float32, np.float64), f"Expected float dtype, got {X.dtype}"
        assert not np.isnan(X).any(), "NaN values found in feature matrix"

    def test_election_features_engineered(self):
        df = make_election_df(60)
        eng = FeatureEngineer(dataset_type="election")
        X, names, scaler, stats = eng.fit_transform(df)
        assert "turnout_consistency" in names or "votes_per_booth" in names, \
            f"Expected election-specific features, got: {names}"

    def test_feature_count_greater_than_raw_cols(self):
        """After domain feature building, we should have MORE features than raw numerics."""
        df = make_mgnrega_df(60)
        raw_numeric = len(df.select_dtypes(include=[np.number]).columns) - 1  # -1 for is_anomaly
        eng = FeatureEngineer(dataset_type="mgnrega")
        X, names, scaler, stats = eng.fit_transform(df)
        assert len(names) >= raw_numeric, \
            f"Expected >= {raw_numeric} features, got {len(names)}"

    def test_no_nan_in_output(self):
        df = make_election_df(60)
        # Inject some NaNs
        df.loc[[3, 7, 12], "votes_polled"] = np.nan
        eng = FeatureEngineer(dataset_type="election")
        X, names, scaler, stats = eng.fit_transform(df)
        assert not np.isnan(X).any(), "NaN values in output feature matrix"

    def test_sample_datasets_all_pass(self):
        """Smoke test: run engineer on all 3 sample CSVs without error."""
        import pandas as pd
        import os

        datasets_dir = os.path.join(
            os.path.dirname(__file__), "..", "..", "datasets"
        )
        configs = [
            ("sample_census.csv", "census"),
            ("sample_mgnrega.csv", "mgnrega"),
            ("sample_election.csv", "election"),
        ]
        for fname, dtype in configs:
            path = os.path.join(datasets_dir, fname)
            if not os.path.exists(path):
                pytest.skip(f"Sample dataset not found: {path}")
            df = pd.read_csv(path)
            eng = FeatureEngineer(dataset_type=dtype)
            X, names, scaler, stats = eng.fit_transform(df)
            assert X.shape[0] > 0, f"{fname}: No records in output"
            assert X.shape[1] > 0, f"{fname}: No features in output"
            assert not np.isnan(X).any(), f"{fname}: NaN in feature matrix"
            print(f"  {fname}: {X.shape[0]}×{X.shape[1]} — features: {names[:5]}...")
