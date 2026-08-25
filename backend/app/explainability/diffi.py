"""
app/explainability/diffi.py
============================
DIFFIExplainer — Depth-based Isolation Forest Feature Importance.

What is DIFFI?
  Original paper: Carletti et al. (2019) "Interpretable Anomaly Detection with
  DIFFI: Depth-based Isolation Forest Feature Importance."

  Core idea: In an Isolation Forest, anomalous records are isolated early
  (shallow depth). At each internal split node in a tree, one feature is used
  to partition the data. If a feature is used at shallower depths for a given
  record, it contributed more to that record's isolation — and therefore more
  to its anomaly score.

  Per-record DIFFI importance for feature f:
    importance[f] = mean over all trees of:
                    sum(1 / depth_of_node) for each node where feature f was used
                    in the path from root to the leaf isolating this record.

  We normalise so that importances sum to 1.0.

Implementation notes:
  sklearn's IsolationForest stores its trees as ExtraTreeRegressor estimators.
  Each tree's decision_path() method returns the node indices visited when
  routing a sample. The tree's tree_ attribute gives feature index and depth
  for each node. We combine these to compute depth-weighted feature usage.

No external DIFFI package needed — this is a clean ~50-line implementation
of the algorithm, explainable step-by-step in a viva.
"""

from __future__ import annotations

import logging
import numpy as np
from sklearn.ensemble import IsolationForest

logger = logging.getLogger(__name__)


class DIFFIExplainer:
    """
    Computes DIFFI feature importance for individual records.

    Parameters
    ----------
    model : IsolationForest
        A fitted sklearn IsolationForest instance.
    """

    def __init__(self, model: IsolationForest):
        if model is None or not hasattr(model, "estimators_"):
            raise ValueError("DIFFIExplainer requires a fitted IsolationForest model")
        self.model = model
        self._n_features = model.n_features_in_

    def explain(self, record_index: int, X: np.ndarray) -> dict[str, float]:
        """
        Compute DIFFI importance for record at X[record_index].

        Returns dict: {feature_index_str: importance_score, ...}
        Keys are integer feature indices as strings — caller should map to names.
        Use explain_named() to get feature-name keyed dict directly.
        """
        record = X[record_index].reshape(1, -1)
        return self._compute_diffi(record)

    def explain_named(
        self,
        record_index: int,
        X: np.ndarray,
        feature_names: list[str],
    ) -> dict[str, float]:
        """
        Compute DIFFI importance and return {feature_name: importance} dict.
        Importances are normalised to sum to 1.0.
        """
        raw = self._compute_diffi(X[record_index].reshape(1, -1))
        named: dict[str, float] = {}
        for idx_str, score in raw.items():
            idx = int(idx_str)
            if idx < len(feature_names):
                named[feature_names[idx]] = score
        return named

    # ── Internal implementation ───────────────────────────────────────────────

    def _compute_diffi(self, record: np.ndarray) -> dict[str, float]:
        """
        Core DIFFI computation over all trees in the forest.

        record shape: (1, n_features)
        Returns {feature_index_str: normalised_importance}
        """
        importance_accumulator = np.zeros(self._n_features, dtype=np.float64)

        for tree_estimator in self.model.estimators_:
            tree = tree_estimator.tree_

            # decision_path returns a sparse indicator matrix of shape (1, n_nodes)
            # Each True entry = this node was visited when routing the record
            node_indicator = tree_estimator.decision_path(record)
            # Convert sparse matrix to list of visited node indices
            visited_nodes = node_indicator.indices.tolist()

            # For each visited node that is an internal (split) node:
            #   feature_idx = tree.feature[node]  (-2 means leaf node)
            #   depth = distance from root = position in the path
            for path_depth, node_id in enumerate(visited_nodes):
                feature_idx = tree.feature[node_id]
                if feature_idx < 0:
                    continue  # leaf node — no split feature
                if feature_idx >= self._n_features:
                    continue  # safety guard

                # Shallower splits get higher weight (1 / (depth + 1))
                # +1 avoids division by zero at root (depth=0)
                weight = 1.0 / (path_depth + 1.0)
                importance_accumulator[feature_idx] += weight

        # Normalise across trees and features so importances sum to 1.0
        total = importance_accumulator.sum()
        if total > 0:
            normalised = importance_accumulator / total
        else:
            # All weights zero — uniform attribution
            normalised = np.ones(self._n_features) / self._n_features

        return {str(i): float(normalised[i]) for i in range(self._n_features)}
