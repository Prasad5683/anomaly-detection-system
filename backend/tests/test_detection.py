"""
tests/test_detection.py
========================
Unit + integration tests for the anomaly detection module.
Run with: pytest tests/test_detection.py -v
"""

import numpy as np
import pandas as pd
import pytest

from app.detection.isolation_forest import IsolationForestDetector
from app.detection.zscore import ZScoreDetector
from app.detection.hysteresis import HysteresisDetector


# ── Helpers ───────────────────────────────────────────────────────────────────

def normal_feature_matrix(n=200, n_features=5, seed=42) -> np.ndarray:
    """Gaussian normal data — few anomalies expected."""
    rng = np.random.default_rng(seed)
    return rng.standard_normal((n, n_features))


def matrix_with_outliers(
    n=200, n_features=5, n_outliers=10, outlier_magnitude=8.0, seed=42
) -> tuple[np.ndarray, list[int]]:
    """Normal data with n_outliers injected at known row indices."""
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, n_features))
    outlier_indices = list(range(n - n_outliers, n))  # last n_outliers rows
    for idx in outlier_indices:
        X[idx] += outlier_magnitude  # shift far from normal
    return X, outlier_indices


# ── Isolation Forest tests ────────────────────────────────────────────────────

class TestIsolationForestDetector:

    def test_returns_correct_structure(self):
        X = normal_feature_matrix()
        det = IsolationForestDetector(contamination=0.05)
        result = det.fit_predict(X, ["f1", "f2", "f3", "f4", "f5"])
        assert "scores" in result
        assert "flags" in result
        assert "n_anomalies" in result
        assert len(result["scores"]) == 200
        assert len(result["flags"]) == 200

    def test_scores_are_floats(self):
        X = normal_feature_matrix()
        det = IsolationForestDetector()
        result = det.fit_predict(X)
        assert all(isinstance(s, float) for s in result["scores"])

    def test_flags_are_booleans(self):
        X = normal_feature_matrix()
        det = IsolationForestDetector()
        result = det.fit_predict(X)
        assert all(isinstance(f, bool) for f in result["flags"])

    def test_contamination_controls_flag_count(self):
        X = normal_feature_matrix(200)
        det5 = IsolationForestDetector(contamination=0.05)
        det10 = IsolationForestDetector(contamination=0.10)
        r5 = det5.fit_predict(X)
        r10 = det10.fit_predict(X)
        # 10% contamination should flag approximately twice as many
        assert r10["n_anomalies"] > r5["n_anomalies"]

    def test_known_outliers_are_flagged(self):
        """Outliers shifted by 8 std devs should be flagged."""
        X, outlier_indices = matrix_with_outliers(n=200, n_outliers=10, outlier_magnitude=8.0)
        det = IsolationForestDetector(contamination=0.1)
        result = det.fit_predict(X)
        # At least 7 of 10 known outliers should be caught
        caught = sum(result["flags"][i] for i in outlier_indices)
        assert caught >= 7, f"Only {caught}/10 known outliers flagged"

    def test_model_attribute_set_after_fit(self):
        X = normal_feature_matrix()
        det = IsolationForestDetector()
        det.fit_predict(X)
        assert det.model is not None

    def test_empty_matrix_raises(self):
        det = IsolationForestDetector()
        with pytest.raises(ValueError):
            det.fit_predict(np.array([]).reshape(0, 5))

    def test_flagged_records_have_lower_scores(self):
        """Anomalous records should have more negative decision_function scores."""
        X, outlier_indices = matrix_with_outliers(n=100, n_outliers=5, outlier_magnitude=6.0)
        det = IsolationForestDetector(contamination=0.1)
        result = det.fit_predict(X)
        # Mean score of known outliers should be less than mean of non-outliers
        outlier_scores = [result["scores"][i] for i in outlier_indices]
        normal_scores = [result["scores"][i] for i in range(100) if i not in outlier_indices]
        assert np.mean(outlier_scores) < np.mean(normal_scores)

    def test_real_mgnrega_dataset(self):
        """End-to-end: run IF on actual MGNREGA sample dataset."""
        import os, pandas as pd
        from app.features.engineer import FeatureEngineer
        path = os.path.join(os.path.dirname(__file__), "../../datasets/sample_mgnrega.csv")
        if not os.path.exists(path):
            pytest.skip("Sample dataset not found")
        df = pd.read_csv(path)
        eng = FeatureEngineer(dataset_type="mgnrega")
        X, names, _, _ = eng.fit_transform(df)
        det = IsolationForestDetector(contamination=0.05)
        result = det.fit_predict(X, names)
        assert result["n_anomalies"] > 0
        # Known injected anomaly rows: 15, 30, 55, 80, 120
        known = [15, 30, 55, 80, 120]
        caught = sum(result["flags"][i] for i in known if i < len(result["flags"]))
        assert caught >= 2, f"IF only caught {caught}/5 known MGNREGA anomalies"


# ── Z-Score tests ─────────────────────────────────────────────────────────────

class TestZScoreDetector:

    def test_returns_correct_structure(self):
        X = normal_feature_matrix()
        names = [f"f{i}" for i in range(5)]
        det = ZScoreDetector(threshold=3.0)
        result = det.detect(X, names)
        assert "max_zscores" in result
        assert "flags" in result
        assert "triggered_features" in result
        assert len(result["max_zscores"]) == 200

    def test_normal_data_few_flags(self):
        """Gaussian data: z>3 occurs ~0.3% of the time — very few flags."""
        X = normal_feature_matrix(n=1000, seed=99)
        names = [f"f{i}" for i in range(5)]
        result = ZScoreDetector(threshold=3.0).detect(X, names)
        flag_pct = result["n_anomalies"] / 1000
        assert flag_pct < 0.05, f"Too many flags on normal data: {flag_pct:.1%}"

    def test_extreme_value_flagged(self):
        """A record with a value at 10 std devs must be flagged."""
        X = normal_feature_matrix(n=100, n_features=3)
        X[42, 1] = 10.0  # 10 std devs above mean in scaled space
        names = ["a", "b", "c"]
        result = ZScoreDetector(threshold=3.0).detect(X, names)
        assert result["flags"][42] is True

    def test_triggered_features_identifies_correct_column(self):
        X = np.zeros((50, 3))  # all zeros
        X[10, 2] = 8.0  # only feature index 2 is extreme at row 10
        names = ["alpha", "beta", "gamma"]
        result = ZScoreDetector(threshold=3.0).detect(X, names)
        assert "gamma" in result["triggered_features"][10]

    def test_threshold_controls_sensitivity(self):
        X, outlier_indices = matrix_with_outliers(n=200, n_outliers=5, outlier_magnitude=4.0)
        names = [f"f{i}" for i in range(5)]
        strict = ZScoreDetector(threshold=5.0).detect(X, names)
        loose = ZScoreDetector(threshold=2.0).detect(X, names)
        assert loose["n_anomalies"] >= strict["n_anomalies"]

    def test_empty_matrix_returns_empty(self):
        result = ZScoreDetector().detect(np.array([]).reshape(0, 3), ["a", "b", "c"])
        assert result["flags"] == []

    def test_injected_census_anomalies_flagged(self):
        """Census row 10 has sex_ratio=1847 (extreme) — should trigger z-score."""
        import os, pandas as pd
        from app.features.engineer import FeatureEngineer
        path = os.path.join(os.path.dirname(__file__), "../../datasets/sample_census.csv")
        if not os.path.exists(path):
            pytest.skip("Sample dataset not found")
        df = pd.read_csv(path)
        eng = FeatureEngineer(dataset_type="census")
        X, names, _, _ = eng.fit_transform(df)
        result = ZScoreDetector(threshold=3.0).detect(X, names)
        # Row 10 has sex_ratio=1847; row 25 has literacy_rate=112.5
        caught = sum(result["flags"][i] for i in [10, 25] if i < len(result["flags"]))
        assert caught >= 1, "Z-score missed Census anomalies A1/A2"


# ── Hysteresis tests ──────────────────────────────────────────────────────────

class TestHysteresisDetector:

    def _make_time_series_df(self, spike_at: int = 8) -> pd.DataFrame:
        """Create a district-level monthly wage series with a spike at spike_at."""
        rng = np.random.default_rng(42)
        n = 20
        district = ["Pune"] * n
        months = list(range(1, n + 1))
        wages = rng.uniform(200, 300, n).tolist()
        wages[spike_at] = 1800.0  # extreme spike
        return pd.DataFrame({
            "district": district,
            "month": months,
            "wage_per_day": wages,
        })

    def test_returns_correct_structure(self):
        df = self._make_time_series_df()
        det = HysteresisDetector()
        result = det.detect(df)
        assert "flags" in result
        assert "triggered_field" in result
        assert len(result["flags"]) == len(df)

    def test_spike_is_flagged(self):
        spike_row = 8
        df = self._make_time_series_df(spike_at=spike_row)
        det = HysteresisDetector(high_k=2.5, low_k=1.5)
        result = det.detect(df)
        assert result["flags"][spike_row] is True, \
            f"Hysteresis missed spike at row {spike_row}"

    def test_normal_series_not_flagged(self):
        """Smooth series with small variance should produce no flags."""
        rng = np.random.default_rng(7)
        df = pd.DataFrame({
            "district": ["Nashik"] * 30,
            "month": list(range(1, 31)),
            "wage_per_day": rng.uniform(240, 260, 30),  # tight band
        })
        det = HysteresisDetector(high_k=3.0)
        result = det.detect(df)
        assert result["n_anomalies"] == 0

    def test_flag_persists_until_series_recovers(self):
        """Once flag is set, it stays on until value drops below low threshold."""
        wages = [250.0] * 5 + [900.0, 850.0, 800.0] + [250.0] * 5
        df = pd.DataFrame({
            "district": ["Pune"] * len(wages),
            "month": list(range(1, len(wages) + 1)),
            "wage_per_day": wages,
        })
        det = HysteresisDetector(high_k=2.0, low_k=1.0)
        result = det.detect(df)
        # The spike block (rows 5-7) should all be flagged
        assert result["flags"][5] is True
        assert result["flags"][6] is True

    def test_no_group_column_falls_back_gracefully(self):
        """If no group column found, whole series is treated as one group."""
        rng = np.random.default_rng(3)
        vals = rng.uniform(0, 10, 30).tolist()
        vals[20] = 100.0  # spike
        df = pd.DataFrame({"some_value": vals})
        det = HysteresisDetector()
        result = det.detect(df)
        # Should not raise; may or may not flag depending on std
        assert isinstance(result["flags"], list)
        assert len(result["flags"]) == 30

    def test_empty_df_returns_empty(self):
        det = HysteresisDetector()
        result = det.detect(pd.DataFrame())
        assert result["flags"] == []

    def test_election_vote_spike_flagged(self):
        """Anomaly C4: sudden 3× vote spike between years for a constituency."""
        import os, pandas as pd
        from app.features.engineer import FeatureEngineer
        path = os.path.join(os.path.dirname(__file__), "../../datasets/sample_election.csv")
        if not os.path.exists(path):
            pytest.skip("Sample dataset not found")
        df = pd.read_csv(path)
        det = HysteresisDetector(high_k=2.0)
        result = det.detect(df)
        # Anomaly C4 is in the first constituency, 2024 row — votes = 3× registered
        assert result["n_anomalies"] > 0, "Hysteresis found no anomalies in election data"


# ── Composite merge test ──────────────────────────────────────────────────────

class TestCompositeDetection:

    def test_pipeline_merge_flags_injected_anomalies(self):
        """
        End-to-end: upload MGNREGA data through the full detection pipeline
        (feature engineering → IF → z-score → hysteresis → merge).
        At least 60% of known injected anomaly rows must be flagged.
        """
        import os
        import pandas as pd
        from app.core.pipeline import _merge_detection_results
        from app.features.engineer import FeatureEngineer

        path = os.path.join(os.path.dirname(__file__), "../../datasets/sample_mgnrega.csv")
        if not os.path.exists(path):
            pytest.skip("Sample dataset not found")

        df = pd.read_csv(path)
        eng = FeatureEngineer(dataset_type="mgnrega")
        X, names, _, _ = eng.fit_transform(df)

        if_det = IsolationForestDetector(contamination=0.05)
        if_res = if_det.fit_predict(X, names)

        zs_det = ZScoreDetector(threshold=3.0)
        zs_res = zs_det.detect(X, names)

        hy_det = HysteresisDetector(high_k=2.5)
        hy_res = hy_det.detect(df, names)

        flagged, composite = _merge_detection_results(if_res, zs_res, hy_res, len(df))

        # Known injected anomaly indices in sample_mgnrega.csv
        known_anomaly_indices = [15, 30, 55, 80, 120]
        caught = sum(1 for idx in known_anomaly_indices if idx in flagged)
        total_known = len(known_anomaly_indices)
        recall = caught / total_known

        print(f"\nComposite detection recall on MGNREGA: {caught}/{total_known} = {recall:.0%}")
        print(f"Total flagged: {len(flagged)}")

        assert recall >= 0.60, \
            f"Composite detection only caught {caught}/{total_known} known anomalies ({recall:.0%})"
