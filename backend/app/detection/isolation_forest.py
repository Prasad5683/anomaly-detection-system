"""
app/detection/isolation_forest.py
===================================
IsolationForestDetector — wraps sklearn's IsolationForest.

Why Isolation Forest?
  - Works without distance metrics (good for mixed/high-dimensional tabular data)
  - contamination parameter is intuitive: "I expect ~5% of records to be anomalous"
  - decision_function output gives a continuous score, not just binary flag
  - n_estimators=100 trees gives stable scores; random_state=42 for reproducibility

Output per record:
  scores[i]  — IF decision_function value (more negative = more anomalous)
  flags[i]   — True if IF predicts this record as anomalous (-1 from predict())
"""

from __future__ import annotations
import logging
import numpy as np
from sklearn.ensemble import IsolationForest

logger = logging.getLogger(__name__)


class IsolationForestDetector:
    """
    Fits an Isolation Forest on a feature matrix and produces anomaly scores.

    Parameters
    ----------
    contamination : float
        Expected fraction of anomalies in the dataset (0.001–0.5).
        Default: 0.05 (5%).
    n_estimators : int
        Number of base estimators (trees). Default: 100.
    random_state : int
        Seed for reproducibility. Default: 42.
    """

    def __init__(
        self,
        contamination: float = 0.05,
        n_estimators: int = 100,
        random_state: int = 42,
    ):
        self.contamination = contamination
        self.n_estimators = n_estimators
        self.random_state = random_state
        self.model: IsolationForest | None = None

    def fit_predict(
        self,
        X: np.ndarray,
        feature_names: list[str] | None = None,
    ) -> dict:
        """
        Fit the model on X and return per-record scores and flags.

        Returns dict with keys:
          scores       : list[float]  — decision_function values
          flags        : list[bool]   — True if anomalous
          n_anomalies  : int
          contamination: float (used)
        """
        if X.shape[0] == 0:
            raise ValueError("Empty feature matrix passed to IsolationForestDetector")

        # Clamp contamination to valid sklearn range
        contamination = max(0.001, min(float(self.contamination), 0.499))

        self.model = IsolationForest(
            n_estimators=self.n_estimators,
            contamination=contamination,
            random_state=self.random_state,
            n_jobs=-1,
        )

        # fit + predict in one shot; sklearn predict returns +1 (normal) / -1 (anomaly)
        predictions = self.model.fit_predict(X)
        scores = self.model.decision_function(X).tolist()
        flags = [bool(p == -1) for p in predictions]

        n_anomalies = sum(flags)
        logger.info(
            f"IsolationForest: {n_anomalies}/{len(flags)} records flagged "
            f"(contamination={contamination:.3f})"
        )

        return {
            "scores": scores,
            "flags": flags,
            "n_anomalies": n_anomalies,
            "contamination": contamination,
        }
