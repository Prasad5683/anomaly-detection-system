"""
tests/test_ingestion.py
========================
Unit tests for the ingestion & fusion module.
Run with: pytest tests/test_ingestion.py -v
"""

import io
import json
import pytest
import pandas as pd
import numpy as np

from app.ingestion.validator import IngestValidator
from app.ingestion.conflict_detector import ConflictDetector
from app.ingestion.conflict_resolver import ConflictResolver
from app.ingestion.dataset_type import detect_dataset_type


# ── Fixtures ─────────────────────────────────────────────────────────────────

def make_csv_bytes(df: pd.DataFrame) -> bytes:
    buf = io.BytesIO()
    df.to_csv(buf, index=False)
    return buf.getvalue()


def simple_numeric_df(n=50) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    return pd.DataFrame({
        "id": [f"R{i:04d}" for i in range(n)],
        "value_a": rng.uniform(10, 100, n),
        "value_b": rng.uniform(0, 50, n),
        "category": rng.choice(["X", "Y", "Z"], n),
    })


# ── Validator tests ───────────────────────────────────────────────────────────

class TestIngestValidator:

    def test_valid_csv_is_accepted(self):
        df = simple_numeric_df()
        v = IngestValidator()
        result = v.validate(make_csv_bytes(df), "test.csv")
        assert result.valid is True
        assert result.df is not None
        assert len(result.df) == 50

    def test_empty_bytes_rejected(self):
        v = IngestValidator()
        result = v.validate(b"", "empty.csv")
        assert result.valid is False
        assert "empty" in result.error.lower()

    def test_whitespace_only_rejected(self):
        v = IngestValidator()
        result = v.validate(b"   \n  ", "blank.csv")
        assert result.valid is False

    def test_no_numeric_columns_rejected(self):
        df = pd.DataFrame({"name": ["Alice", "Bob"], "city": ["Pune", "Mumbai"]})
        v = IngestValidator()
        result = v.validate(make_csv_bytes(df), "nocols.csv")
        assert result.valid is False
        assert "numeric" in result.error.lower()

    def test_unparseable_file_rejected(self):
        v = IngestValidator()
        result = v.validate(b"\x00\x01\x02\x03binary_garbage", "bad.csv")
        assert result.valid is False

    def test_high_missing_column_excluded(self):
        rng = np.random.default_rng(1)
        df = pd.DataFrame({
            "id": range(100),
            "good_col": rng.uniform(0, 1, 100),
            "bad_col": [np.nan] * 80 + list(rng.uniform(0, 1, 20)),
        })
        v = IngestValidator(missing_threshold=0.4, missing_action="exclude")
        result = v.validate(make_csv_bytes(df), "missing.csv")
        assert result.valid is True
        assert "bad_col" not in result.df.columns
        assert "bad_col" in result.excluded_columns

    def test_high_missing_column_imputed_when_configured(self):
        rng = np.random.default_rng(2)
        df = pd.DataFrame({
            "id": range(100),
            "good_col": rng.uniform(0, 1, 100),
            "sparse_col": [np.nan] * 60 + list(rng.uniform(0, 1, 40)),
        })
        v = IngestValidator(missing_threshold=0.4, missing_action="impute")
        result = v.validate(make_csv_bytes(df), "impute.csv")
        assert result.valid is True
        # Column should still be present and have no NaNs
        assert "sparse_col" in result.df.columns
        assert result.df["sparse_col"].isna().sum() == 0

    def test_constant_column_excluded(self):
        df = pd.DataFrame({
            "id": range(50),
            "value": np.random.uniform(0, 1, 50),
            "constant": [42] * 50,
        })
        v = IngestValidator()
        result = v.validate(make_csv_bytes(df), "const.csv")
        assert result.valid is True
        assert "constant" not in result.df.columns

    def test_all_columns_become_excluded_returns_error(self):
        """If all numeric cols get excluded, validation should fail."""
        df = pd.DataFrame({
            "text_only": ["a", "b", "c"],
            "sparse_num": [np.nan, np.nan, 1.0],  # 67% missing
        })
        v = IngestValidator(missing_threshold=0.4, missing_action="exclude")
        result = v.validate(make_csv_bytes(df))
        # After excluding sparse_num, no numeric cols remain
        assert result.valid is False

    def test_column_report_populated(self):
        df = simple_numeric_df()
        v = IngestValidator()
        result = v.validate(make_csv_bytes(df))
        assert len(result.column_reports) > 0
        assert all(hasattr(r, "name") for r in result.column_reports)


# ── Dataset type detection tests ──────────────────────────────────────────────

class TestDatasetTypeDetection:

    def test_detects_mgnrega(self):
        df = pd.DataFrame(columns=["job_card_id", "days_worked", "wage_per_day", "attendance_ratio"])
        assert detect_dataset_type(df) == "mgnrega"

    def test_detects_census(self):
        df = pd.DataFrame(columns=["district_id", "total_population", "literacy_rate", "sex_ratio"])
        assert detect_dataset_type(df) == "census"

    def test_detects_election(self):
        df = pd.DataFrame(columns=["constituency_id", "votes_polled", "voter_turnout_pct", "booth_count"])
        assert detect_dataset_type(df) == "election"

    def test_generic_fallback(self):
        df = pd.DataFrame(columns=["col_a", "col_b", "col_c"])
        assert detect_dataset_type(df) == "generic"

    def test_hint_overrides_detection(self):
        df = pd.DataFrame(columns=["col_a", "col_b"])
        assert detect_dataset_type(df, hint="census") == "census"


# ── Conflict detection tests ──────────────────────────────────────────────────

class TestConflictDetector:

    def _make_mgnrega_dfs(self):
        """Two DataFrames sharing a job_card_id with a conflicting name."""
        df_a = pd.DataFrame({
            "job_card_id": ["JC001", "JC002"],
            "beneficiary_name": ["Alice Sharma", "Bob Patel"],
            "days_worked": [15, 20],
            "wage_per_day": [250.0, 260.0],
            "total_wage": [3750.0, 5200.0],
            "attendance_ratio": [0.58, 0.77],
        })
        df_b = pd.DataFrame({
            "job_card_id": ["JC001", "JC003"],
            "beneficiary_name": ["Alice CONFLICT", "Charlie Singh"],
            "days_worked": [15, 10],
            "wage_per_day": [250.0, 230.0],
            "total_wage": [3750.0, 2300.0],
            "attendance_ratio": [0.58, 0.38],
        })
        return df_a, df_b

    def test_detects_name_conflict(self):
        df_a, df_b = self._make_mgnrega_dfs()
        detector = ConflictDetector(dataset_type="mgnrega")
        result = detector.detect({"file_a.csv": df_a, "file_b.csv": df_b})
        assert any(c.field_name == "beneficiary_name" for c in result.conflicts)

    def test_no_conflict_single_file(self):
        df_a, _ = self._make_mgnrega_dfs()
        detector = ConflictDetector(dataset_type="mgnrega")
        result = detector.detect({"file_a.csv": df_a})
        assert len(result.conflicts) == 0

    def test_no_conflict_when_no_shared_keys(self):
        df_a, df_b = self._make_mgnrega_dfs()
        # Remove overlapping key
        df_b = df_b[df_b["job_card_id"] != "JC001"]
        detector = ConflictDetector(dataset_type="mgnrega")
        result = detector.detect({"a": df_a, "b": df_b})
        assert len(result.conflicts) == 0

    def test_fused_df_contains_all_rows(self):
        df_a, df_b = self._make_mgnrega_dfs()
        detector = ConflictDetector(dataset_type="mgnrega")
        result = detector.detect({"a": df_a, "b": df_b})
        # a has 2, b has 2 — combined has 4 (before de-dup)
        assert len(result.fused_df) == 4

    def test_key_columns_detected(self):
        df_a, df_b = self._make_mgnrega_dfs()
        detector = ConflictDetector(dataset_type="mgnrega")
        result = detector.detect({"a": df_a, "b": df_b})
        assert "job_card_id" in result.key_columns


# ── Conflict resolution tests ─────────────────────────────────────────────────

class TestConflictResolver:

    def test_numeric_field_resolved_by_median(self):
        """When a numeric field conflicts, the median value is used."""
        combined = pd.DataFrame({
            "job_card_id": ["JC001", "JC001"],
            "wage_per_day": [200.0, 300.0],
            "_source_file": ["a.csv", "b.csv"],
            "_entity_key": ["JC001", "JC001"],
        })
        from app.ingestion.conflict_detector import ConflictRecord
        conflicts = [ConflictRecord(
            entity_key="JC001",
            field_name="wage_per_day",
            source_a="a.csv", value_a="200.0",
            source_b="b.csv", value_b="300.0",
        )]
        resolver = ConflictResolver(strategy="rule_based")
        fused, resolutions = resolver.resolve(combined, conflicts, ["job_card_id"])
        assert len(fused) == 1
        assert fused.iloc[0]["wage_per_day"] == 250.0
        assert len(resolutions) == 1
        assert resolutions[0]["strategy"] == "median"

    def test_string_field_resolved_by_majority(self):
        combined = pd.DataFrame({
            "job_card_id": ["JC001", "JC001", "JC001"],
            "beneficiary_name": ["Alice", "Alice", "CONFLICT"],
            "_source_file": ["a.csv", "b.csv", "c.csv"],
            "_entity_key": ["JC001", "JC001", "JC001"],
        })
        from app.ingestion.conflict_detector import ConflictRecord
        conflicts = [ConflictRecord(
            entity_key="JC001",
            field_name="beneficiary_name",
            source_a="a.csv", value_a="Alice",
            source_b="c.csv", value_b="CONFLICT",
        )]
        resolver = ConflictResolver(strategy="rule_based")
        fused, resolutions = resolver.resolve(combined, conflicts, ["job_card_id"])
        assert fused.iloc[0]["beneficiary_name"] == "Alice"

    def test_deduplication_produces_one_row_per_key(self):
        rng = np.random.default_rng(5)
        df = pd.DataFrame({
            "job_card_id": ["JC001", "JC001", "JC002"],
            "value": rng.uniform(0, 10, 3),
            "_source_file": ["a.csv", "b.csv", "a.csv"],
            "_entity_key": ["JC001", "JC001", "JC002"],
        })
        resolver = ConflictResolver(strategy="rule_based")
        fused, _ = resolver.resolve(df, [], ["job_card_id"])
        assert len(fused) == 2

    def test_resolution_log_populated(self):
        combined = pd.DataFrame({
            "job_card_id": ["JC001", "JC001"],
            "days_worked": [10.0, 20.0],
            "_source_file": ["a.csv", "b.csv"],
            "_entity_key": ["JC001", "JC001"],
        })
        from app.ingestion.conflict_detector import ConflictRecord
        conflicts = [ConflictRecord(
            entity_key="JC001", field_name="days_worked",
            source_a="a.csv", value_a="10.0",
            source_b="b.csv", value_b="20.0",
        )]
        resolver = ConflictResolver()
        _, resolutions = resolver.resolve(combined, conflicts, ["job_card_id"])
        assert len(resolutions) == 1
        assert "resolved_value" in resolutions[0]
        assert "strategy" in resolutions[0]
