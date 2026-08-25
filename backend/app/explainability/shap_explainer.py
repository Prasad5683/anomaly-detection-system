"""
app/explainability/shap_explainer.py
=====================================
SHAPExplainer — SHAP-style feature attribution for Isolation Forest.

Strategy:
  1. Try shap.TreeExplainer (best, requires compiled shap package).
  2. Fall back to a pure-Python permutation-based marginal contribution
     approximation that works without any C compiler.

Permutation approximation (fallback):
  For each feature i:
    contribution[i] = score(record) - score(record_with_feature_i_set_to_mean)

  A positive value means replacing this feature with the population mean
  would IMPROVE the anomaly score (push toward normal) — so this feature
  is CONTRIBUTING to the anomaly. A negative value means the feature
  is pulling the record toward normal.

  This is a simplified Shapley value under the "mean imputation" coalition
  strategy and is fully explainable without any black-box library.
"""

from __future__ import annotations

import logging
import numpy as np
from sklearn.ensemble import IsolationForest

logger = logging.getLogger(__name__)


def _try_import_shap():
    try:
        import shap
        return shap
    except ImportError:
        return None


class SHAPExplainer:
    """
    SHAP-style attributions for a fitted IsolationForest.

    Parameters
    ----------
    model : IsolationForest   — fitted model
    X_train : np.ndarray      — training data, used to compute per-feature means
    feature_names : list[str] — column names matching X_train columns
    """

    def __init__(
        self,
        model: IsolationForest,
        X_train: np.ndarray,
        feature_names: list[str],
    ):
        self.model = model
        self.feature_names = feature_names
        self._baseline_mean = np.mean(X_train, axis=0)  # per-feature mean

        shap_lib = _try_import_shap()
        if shap_lib is not None:
            try:
                self._tree_explainer = shap_lib.TreeExplainer(model)
                self._use_shap = True
                logger.info("SHAPExplainer: using shap.TreeExplainer")
            except Exception as exc:
                logger.warning(f"shap.TreeExplainer init failed ({exc}); using permutation approximation")
                self._use_shap = False
        else:
            self._use_shap = False
            logger.info("SHAPExplainer: shap library not available — using permutation approximation")

    def explain(self, record_vec: np.ndarray) -> dict[str, float]:
        """
        Returns {feature_name: contribution_value}.
        Positive → feature pushes toward anomaly.
        Negative → feature pulls toward normal.
        """
        if self._use_shap:
            return self._explain_shap(record_vec)
        return self._explain_permutation(record_vec)

    # ── shap.TreeExplainer path ───────────────────────────────────────────────

    def _explain_shap(self, record_vec: np.ndarray) -> dict[str, float]:
        import shap
        vec_2d = record_vec.reshape(1, -1)
        try:
            shap_values = self._tree_explainer.shap_values(vec_2d)
            # IsolationForest returns shap_values as a 2-D array (1, n_features)
            if isinstance(shap_values, list):
                vals = np.array(shap_values[0]).flatten()
            else:
                vals = np.array(shap_values).flatten()
        except Exception as exc:
            logger.warning(f"shap.TreeExplainer.shap_values failed: {exc}. Falling back to permutation.")
            return self._explain_permutation(record_vec)

        return {name: float(v) for name, v in zip(self.feature_names, vals)}

    # ── Permutation approximation path ───────────────────────────────────────

    def _explain_permutation(self, record_vec: np.ndarray) -> dict[str, float]:
        """
        Marginal contribution:
          contribution[i] = score(record) - score(record_with_feature_i_set_to_mean)

        decision_function is more positive = more normal.
        So if replacing feature i with the mean INCREASES the score,
        feature i was causing anomalousness → positive contribution.
        """
        baseline_score = float(
            self.model.decision_function(record_vec.reshape(1, -1))[0]
        )
        contributions: dict[str, float] = {}

        for i, name in enumerate(self.feature_names):
            masked = record_vec.copy()
            masked[i] = self._baseline_mean[i]
            masked_score = float(
                self.model.decision_function(masked.reshape(1, -1))[0]
            )
            # Positive = replacing with mean improves score = feature drove anomaly
            contributions[name] = baseline_score - masked_score

        return contributions
