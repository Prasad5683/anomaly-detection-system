"""
app/ingestion/conflict_resolver.py
====================================
ConflictResolver — applies a resolution strategy to each detected conflict
and returns a single fused DataFrame with one authoritative row per entity.

Resolution strategies:
  rule_based (default):
    - Numeric fields  → median of all source values
    - String fields   → most-frequent value; ties broken by source file order
  llm_assisted:
    - Reserved for Module 9; falls back to rule_based here with a warning.
    - The LLM path is wired in after the validation module is built.

The resolver also de-duplicates by entity key so the output has exactly one
row per unique entity (taking the first occurrence and overwriting conflicting
fields with the resolved value).
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd

from app.ingestion.conflict_detector import ConflictRecord

logger = logging.getLogger(__name__)


class ConflictResolver:
    """
    Resolves conflicts detected by ConflictDetector.

    Parameters
    ----------
    strategy : str
        "rule_based" (default) or "llm_assisted" (falls back to rule_based
        until the LLM module is wired in Module 9).
    source_priority : list[str]
        Ordered list of filenames; earlier = higher priority for tie-breaking.
    """

    def __init__(
        self,
        strategy: str = "rule_based",
        source_priority: list[str] | None = None,
    ):
        self.strategy = strategy
        self.source_priority = source_priority or []

    # ── Public API ────────────────────────────────────────────────────────────

    def resolve(
        self,
        combined_df: pd.DataFrame,
        conflicts: list[ConflictRecord],
        key_columns: list[str],
    ) -> tuple[pd.DataFrame, list[dict]]:
        """
        Resolve conflicts and de-duplicate the combined DataFrame.

        Returns:
            fused_df    — one row per entity, conflicts resolved
            resolutions — list of resolution decision dicts for FusionLogger
        """
        if self.strategy == "llm_assisted":
            logger.warning(
                "LLM-assisted resolution requested but LLM module not yet wired — "
                "falling back to rule_based."
            )

        if not key_columns or combined_df.empty:
            # Nothing to resolve
            return combined_df.drop_duplicates().reset_index(drop=True), []

        resolutions: list[dict] = []

        # Build a lookup: entity_key → list of conflict records for that key
        conflicts_by_key: dict[str, list[ConflictRecord]] = {}
        for c in conflicts:
            conflicts_by_key.setdefault(c.entity_key, []).append(c)

        # Work on a copy
        df = combined_df.copy()

        # De-duplicate: keep one row per entity key, resolving fields
        key_str = df[key_columns].astype(str).agg("|".join, axis=1)
        df["_entity_key"] = key_str

        resolved_rows: list[dict] = []
        seen_keys: set[str] = set()

        for entity_key, group in df.groupby("_entity_key", sort=False):
            if entity_key in seen_keys:
                continue
            seen_keys.add(entity_key)

            # Base row: highest-priority source, or first row
            base_row = self._pick_base_row(group)

            # Apply resolutions for conflicting fields
            key_conflicts = conflicts_by_key.get(str(entity_key), [])
            for conflict in key_conflicts:
                resolved_val, res_record = self._resolve_field(
                    conflict, group, entity_key
                )
                base_row[conflict.field_name] = resolved_val
                resolutions.append(res_record)

            resolved_rows.append(base_row)

        fused_df = pd.DataFrame(resolved_rows)

        # Drop internal helper columns
        drop_cols = [c for c in ["_entity_key"] if c in fused_df.columns]
        fused_df = fused_df.drop(columns=drop_cols, errors="ignore")

        fused_df = fused_df.reset_index(drop=True)
        logger.info(
            f"Resolved {len(resolutions)} conflicts; "
            f"fused shape: {fused_df.shape}"
        )
        return fused_df, resolutions

    # ── Private helpers ───────────────────────────────────────────────────────

    def _pick_base_row(self, group: pd.DataFrame) -> dict:
        """Pick the base row from a group of duplicates."""
        if self.source_priority:
            for src in self.source_priority:
                mask = group["_source_file"] == src
                if mask.any():
                    return group[mask].iloc[0].to_dict()
        return group.iloc[0].to_dict()

    def _resolve_field(
        self,
        conflict: ConflictRecord,
        group: pd.DataFrame,
        entity_key: Any,
    ) -> tuple[Any, dict]:
        """
        Resolve a single conflicting field. Returns (resolved_value, log_dict).
        """
        field = conflict.field_name
        values = group[field].dropna().tolist() if field in group.columns else []

        if not values:
            resolved = conflict.value_a  # fallback to source A
            strategy_used = "fallback_to_a"
        elif self._is_numeric_field(values):
            # Numeric: take median
            try:
                numeric_vals = [float(v) for v in values]
                resolved = float(np.median(numeric_vals))
                strategy_used = "median"
            except (ValueError, TypeError):
                resolved = conflict.value_a
                strategy_used = "fallback_to_a"
        else:
            # Categorical: most frequent; tie → source priority order
            from collections import Counter
            counts = Counter(str(v) for v in values)
            max_count = max(counts.values())
            top_vals = [v for v, c in counts.items() if c == max_count]

            if len(top_vals) == 1:
                resolved = top_vals[0]
                strategy_used = "majority"
            else:
                # Tie-break by source priority
                resolved = conflict.value_a  # default
                strategy_used = "priority_order"
                for src in (self.source_priority or [conflict.source_a]):
                    src_mask = group["_source_file"] == src
                    if src_mask.any() and field in group.columns:
                        src_val = str(group[src_mask].iloc[0][field])
                        if src_val in top_vals:
                            resolved = src_val
                            break

        log_dict = {
            "entity_key": str(entity_key),
            "field_name": field,
            "source_a": conflict.source_a,
            "value_a": conflict.value_a,
            "source_b": conflict.source_b,
            "value_b": conflict.value_b,
            "resolved_value": str(resolved),
            "strategy": strategy_used,
        }
        return resolved, log_dict

    @staticmethod
    def _is_numeric_field(values: list) -> bool:
        try:
            [float(v) for v in values if v is not None]
            return True
        except (ValueError, TypeError):
            return False
