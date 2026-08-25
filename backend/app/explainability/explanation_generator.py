"""
app/explainability/explanation_generator.py
=============================================
ExplanationGenerator — builds a plain-language explanation for a flagged record.

Key requirement (from spec FR-EXP-03, FR-EXP-04):
  Every explanation sentence MUST be constructed from the actual computed
  attribution values (SHAP/DIFFI) for that specific record.
  No canned/templated strings that don't reference actual values.

Algorithm:
  1. Combine SHAP and DIFFI scores to rank features.
     Combined rank = 0.6 * |SHAP_rank| + 0.4 * DIFFI_rank
     Using absolute SHAP (anomaly contribution, not direction from normal).
  2. Take top-N features (configurable, default 3).
  3. For each top feature, build a sentence using:
     - The actual record value (raw, unscaled)
     - The feature's mean and std from train_stats
     - The direction (above / below average)
     - The z-score magnitude
  4. Combine into a paragraph prefixed with context about detector sources.

The explanation deliberately avoids the word "fraud" — it describes statistical
deviations and leaves interpretation to the auditor.
"""

from __future__ import annotations

import logging
import numpy as np

logger = logging.getLogger(__name__)


class ExplanationGenerator:
    """
    Generates plain-language explanations for anomalous records.

    Parameters
    ----------
    train_stats : dict[str, dict]
        Per-feature statistics from FeatureEngineer: {name: {mean, std, min, max}}
        These are pre-scaling values used to make the explanation human-readable.
    feature_names : list[str]
        Feature names matching the model's feature matrix.
    top_n : int
        Number of top features to mention in the explanation. Default: 3.
    """

    def __init__(
        self,
        train_stats: dict[str, dict],
        feature_names: list[str],
        top_n: int = 3,
    ):
        self.train_stats = train_stats
        self.feature_names = feature_names
        self.top_n = top_n

    # ── Public API ────────────────────────────────────────────────────────────

    def top_features(
        self,
        shap_values: dict[str, float],
        diffi_scores: dict[str, float],
    ) -> list[str]:
        """
        Return the top-N feature names ranked by combined SHAP+DIFFI importance.
        """
        return self._rank_features(shap_values, diffi_scores)[: self.top_n]

    def generate(
        self,
        record_index: int,
        record_values: dict,
        shap_values: dict[str, float],
        diffi_scores: dict[str, float],
        flag_sources: list[str] | None = None,
    ) -> str:
        """
        Build a plain-language explanation paragraph for one flagged record.

        Parameters
        ----------
        record_index   : row index (used in header sentence)
        record_values  : raw (unscaled) field values for this record
        shap_values    : {feature_name: shap_contribution}
        diffi_scores   : {feature_name: diffi_importance}
        flag_sources   : which detectors raised the flag

        Returns a multi-sentence string. Every sentence references actual values.
        """
        top_feats = self._rank_features(shap_values, diffi_scores)[: self.top_n]

        if not top_feats:
            return (
                f"Record {record_index} was flagged as anomalous. "
                "Feature attribution data is insufficient to identify specific drivers."
            )

        # Sentence 1: header
        detectors = flag_sources or []
        detector_str = (
            f" by {', '.join(detectors)}" if detectors else ""
        )
        sentences = [
            f"Record {record_index} was flagged as a statistical anomaly{detector_str}."
        ]

        # Sentence 2+: one sentence per top feature
        for feat in top_feats:
            sentence = self._feature_sentence(feat, record_values, shap_values, diffi_scores)
            if sentence:
                sentences.append(sentence)

        # Final sentence: audit reminder
        sentences.append(
            "This record is a review lead for human auditors — "
            "no automated verdict has been made."
        )

        return " ".join(sentences)

    # ── Private helpers ───────────────────────────────────────────────────────

    def _rank_features(
        self,
        shap_values: dict[str, float],
        diffi_scores: dict[str, float],
    ) -> list[str]:
        """
        Rank features by combined SHAP + DIFFI importance.
        Returns feature names in descending importance order.
        """
        all_features = list(
            set(shap_values.keys()) | set(diffi_scores.keys())
        )
        if not all_features:
            return []

        # Normalise SHAP absolute values to [0, 1]
        shap_abs = {k: abs(v) for k, v in shap_values.items()}
        shap_max = max(shap_abs.values(), default=1.0) or 1.0
        shap_norm = {k: v / shap_max for k, v in shap_abs.items()}

        # DIFFI scores are already normalised (sum to 1)
        diffi_max = max(diffi_scores.values(), default=1.0) or 1.0
        diffi_norm = {k: v / diffi_max for k, v in diffi_scores.items()}

        # Combined score: 60% SHAP, 40% DIFFI
        combined: dict[str, float] = {}
        for feat in all_features:
            combined[feat] = (
                0.6 * shap_norm.get(feat, 0.0) +
                0.4 * diffi_norm.get(feat, 0.0)
            )

        return sorted(combined, key=lambda f: combined[f], reverse=True)

    def _feature_sentence(
        self,
        feature_name: str,
        record_values: dict,
        shap_values: dict[str, float],
        diffi_scores: dict[str, float],
    ) -> str:
        """
        Build one plain-language sentence for a feature, using actual values.
        Every number in this sentence comes from real computation.
        """
        stats = self.train_stats.get(feature_name)

        # Try to find the raw record value — check both scaled feature name and
        # original field name (they may differ for engineered features)
        raw_val = record_values.get(feature_name)
        if raw_val is None:
            # Feature might be engineered — try without suffix
            for key in record_values:
                if feature_name.startswith(key) or key.startswith(feature_name):
                    raw_val = record_values[key]
                    break

        if raw_val is None or stats is None:
            # Can't build a meaningful sentence without value or stats
            shap_val = shap_values.get(feature_name, 0.0)
            diffi_val = diffi_scores.get(feature_name, 0.0)
            return (
                f"Feature '{feature_name}' is a key contributor "
                f"(SHAP contribution: {shap_val:+.4f}, DIFFI importance: {diffi_val:.4f})."
            )

        try:
            val = float(raw_val)
        except (ValueError, TypeError):
            return ""

        mean = stats["mean"]
        std = stats["std"] if stats["std"] > 0 else 1.0
        z = (val - mean) / std
        direction = "above" if val > mean else "below"
        abs_z = abs(z)

        shap_val = shap_values.get(feature_name, 0.0)
        diffi_val = diffi_scores.get(feature_name, 0.0)

        # Build human-readable sentence
        # Example: "'wage_per_day' is 1850.00, which is 8.3 standard deviations
        #           above the dataset average of 275.40
        #           (SHAP: +0.0312, DIFFI: 0.2841)."
        sentence = (
            f"'{feature_name}' is {val:.2f}, which is {abs_z:.1f} standard deviation"
            f"{'s' if abs_z != 1.0 else ''} {direction} the dataset average of "
            f"{mean:.2f} (SHAP contribution: {shap_val:+.4f}, "
            f"DIFFI importance: {diffi_val:.4f})."
        )
        return sentence
