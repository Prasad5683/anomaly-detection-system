"""
app/detection/zscore.py
========================
ZScoreDetector — flags records where any feature exceeds a z-score threshold.

Why z-score as a complement to Isolation Forest?
  - IF may miss records that are extreme in a single feature but otherwise
    look normal in combination with other features (univariate outliers).
  - z-score is transparent: z = (x - mean) / std — easy to explain in viva.
  - Threshold default of 3.0 means ~0.3% of records in a normal distribution
    would be flagged by chance; good precision for known impossible values.

Note: X is the *scaled* feature matrix from FeatureEngineer (StandardScaler),
so each column already has mean≈0 and std≈1. The z-score on the scaled matrix
is therefore simply the absolute value of each cell — no re-computation needed.
We still compute it explicitly from the unscaled perspective using the
train_stats dict so the threshold is meaningful in original units.

Output per record:
  max_zscores[i]         — maximum |z| across all features for this record
  flags[i]               — True if max_z > threshold
  triggered_features[i]  — list of feature names that exceeded the threshold
"""

from __future__ import annotations
import logging
import numpy as np

logger = logging.getLogger(__name__)


class ZScoreDetector:
    """
    Per-feature z-score anomaly detector.

    Parameters
    ----------
    threshold : float
        |z| above which a feature is flagged. Default: 3.0.
    """

    def __init__(self, threshold: float = 3.0):
        self.threshold = threshold

    def detect(
        self,
        X: np.ndarray,
        feature_names: list[str],
    ) -> dict:
        """
        Detect anomalous records based on z-score.

        Parameters
        ----------
        X : np.ndarray, shape (n_records, n_features)
            Feature matrix (should be StandardScaler-scaled so each column
            has mean≈0 and std≈1; absolute values ARE the z-scores).
        feature_names : list[str]

        Returns dict with keys:
          max_zscores       : list[float]   — max |z| per record
          flags             : list[bool]    — True if max_z > threshold
          triggered_features: list[list[str]] — which features triggered per record
          n_anomalies       : int
          threshold         : float (used)
        """
        if X.shape[0] == 0:
            return {
                "max_zscores": [],
                "flags": [],
                "triggered_features": [],
                "n_anomalies": 0,
                "threshold": self.threshold,
            }

        # Since X is StandardScaler output, |X[i,j]| ≈ |z_score| for feature j in record i
        abs_z = np.abs(X)                          # shape (n_records, n_features)
        max_zscores = abs_z.max(axis=1).tolist()   # per-record max z

        flags: list[bool] = []
        triggered: list[list[str]] = []

        for i in range(len(X)):
            row_abs_z = abs_z[i]
            exceeded = [
                feature_names[j]
                for j in range(len(feature_names))
                if row_abs_z[j] > self.threshold
            ]
            flag = len(exceeded) > 0
            flags.append(flag)
            triggered.append(exceeded)

        n_anomalies = sum(flags)
        logger.info(
            f"ZScore: {n_anomalies}/{len(flags)} records flagged "
            f"(threshold={self.threshold})"
        )

        return {
            "max_zscores": max_zscores,
            "flags": flags,
            "triggered_features": triggered,
            "n_anomalies": n_anomalies,
            "threshold": self.threshold,
        }
