"""
app/ingestion/conflict_detector.py
====================================
ConflictDetector — finds rows that share the same entity key across two or more
DataFrames but have differing field values.

Entity key detection strategy:
  - Known schemas: uses a fixed key list (job_card_id, district_id+year, etc.)
  - Unknown/generic: finds columns with near-unique values (uniqueness > 80%)
    that appear in ALL uploaded files as candidate keys.

A "conflict" is: two rows with the same entity key value that differ in at
least one non-key, non-metadata field.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import pandas as pd

logger = logging.getLogger(__name__)


# Known entity keys per dataset type
ENTITY_KEYS: dict[str, list[str]] = {
    "mgnrega": ["job_card_id"],
    "census":  ["district_id", "year"],
    "election": ["constituency_id", "election_year"],
}


@dataclass
class ConflictRecord:
    entity_key: str          # stringified key value(s)
    field_name: str          # conflicting field
    source_a: str            # filename of first source
    value_a: str             # value in source A
    source_b: str            # filename of second source
    value_b: str             # value in source B


@dataclass
class DetectionResult:
    conflicts: list[ConflictRecord] = field(default_factory=list)
    key_columns: list[str] = field(default_factory=list)
    fused_df: pd.DataFrame | None = None   # merged df with _source_file column


class ConflictDetector:
    """
    Detects field-level conflicts between two (or more) DataFrames that
    describe the same entities.

    Usage:
        detector = ConflictDetector(dataset_type="mgnrega")
        result = detector.detect({"file_a.csv": df_a, "file_b.csv": df_b})
    """

    def __init__(self, dataset_type: str = "generic"):
        self.dataset_type = dataset_type.lower()

    # ── Public API ────────────────────────────────────────────────────────────

    def detect(self, named_dfs: dict[str, pd.DataFrame]) -> DetectionResult:
        """
        named_dfs: {filename: DataFrame}  (one or more files)
        Returns DetectionResult with conflicts list and a combined DataFrame.
        """
        result = DetectionResult()

        if len(named_dfs) == 0:
            return result

        # Tag each df with its source filename
        tagged: list[pd.DataFrame] = []
        for fname, df in named_dfs.items():
            df = df.copy()
            df["_source_file"] = fname
            tagged.append(df)

        # Single file — no conflicts possible, just return tagged
        if len(tagged) == 1:
            result.fused_df = tagged[0].reset_index(drop=True)
            result.key_columns = self._detect_keys(tagged[0])
            return result

        # Detect entity key columns
        key_cols = self._detect_keys(tagged[0])
        result.key_columns = key_cols

        if not key_cols:
            logger.warning("No entity key columns found — concatenating without conflict detection")
            result.fused_df = pd.concat(tagged, ignore_index=True)
            return result

        # Concatenate all files
        combined = pd.concat(tagged, ignore_index=True)

        # Find shared keys
        key_str_series = combined[key_cols].astype(str).agg("|".join, axis=1)
        combined["_entity_key"] = key_str_series

        # Group by entity key — look for groups with >1 distinct source
        for entity_key, group in combined.groupby("_entity_key"):
            sources = group["_source_file"].unique().tolist()
            if len(sources) < 2:
                continue  # same key only in one file — no conflict

            # Compare all pairs of sources for this key
            source_rows = {
                src: group[group["_source_file"] == src].iloc[0]
                for src in sources
            }
            source_list = list(source_rows.keys())

            for i in range(len(source_list)):
                for j in range(i + 1, len(source_list)):
                    src_a, src_b = source_list[i], source_list[j]
                    row_a, row_b = source_rows[src_a], source_rows[src_b]

                    # Compare non-key, non-metadata fields
                    compare_cols = [
                        c for c in combined.columns
                        if c not in key_cols
                        and not c.startswith("_")
                        and c != "is_anomaly"
                    ]
                    for col in compare_cols:
                        val_a = str(row_a.get(col, ""))
                        val_b = str(row_b.get(col, ""))
                        if val_a != val_b and val_a != "nan" and val_b != "nan":
                            result.conflicts.append(ConflictRecord(
                                entity_key=str(entity_key),
                                field_name=col,
                                source_a=src_a,
                                value_a=val_a,
                                source_b=src_b,
                                value_b=val_b,
                            ))

        result.fused_df = combined.reset_index(drop=True)
        logger.info(
            f"Conflict detection: {len(named_dfs)} files, "
            f"keys={key_cols}, conflicts={len(result.conflicts)}"
        )
        return result

    # ── Private helpers ───────────────────────────────────────────────────────

    def _detect_keys(self, df: pd.DataFrame) -> list[str]:
        """Return entity key column names for this dataset type."""
        if self.dataset_type in ENTITY_KEYS:
            candidates = ENTITY_KEYS[self.dataset_type]
            # Only use keys that actually exist in this dataframe
            return [c for c in candidates if c in df.columns]

        # Generic: find columns with high uniqueness ratio (likely IDs)
        key_candidates = []
        for col in df.columns:
            if col.startswith("_"):
                continue
            uniqueness = df[col].nunique() / max(len(df), 1)
            if uniqueness > 0.8 and df[col].dtype == object:
                key_candidates.append(col)

        if key_candidates:
            return [key_candidates[0]]  # use the first high-uniqueness column

        return []
