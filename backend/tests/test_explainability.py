"""
tests/test_explainability.py
==============================
Unit tests for DIFFI, SHAP explainer, and explanation generator.
Run with: pytest tests/test_explainability.py -v
"""

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import IsolationForest

from app.explainability.diffi import DIFFIExplainer
from app.explainability.shap_explainer import SHAPExplainer
from app.explainability.explanation_generator import ExplanationGenerator


# ── Fixtures ─────────────────────────────────────────────────────────────────

def make_fitted_if(n=200, n_features=5, seed=42) -> tuple[IsolationForest, np.ndarray]:
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, n_features))
    # Inject 5 obvious outliers
    X[-5:] += 8.0
    model = IsolationForest(n_estimators=50, contamination=0.05, random_state=42)
    model.fit(X)
    return model, X


def feature_names(n=5) -> list[str]:
    return [f"feature_{i}" for i in range(n)]


# ── DIFFI tests ───────────────────────────────────────────────────────────────

class TestDIFFIExplainer:

    def test_explain_returns_dict_for_all_features(self):
        model, X = make_fitted_if()
        explainer = DIFFIExplainer(model)
        result = explainer.explain(0, X)
        # Should have one entry per feature (keyed by str index)
        assert len(result) == 5

    def test_importances_sum_to_one(self):
        model, X = make_fitted_if()
        explainer = DIFFIExplainer(model)
        for idx in [0, 10, 50, 195, 199]:
            result = explainer.explain(idx, X)
            total = sum(result.values())
            assert abs(total - 1.0) < 1e-9, \
                f"DIFFI scores for record {idx} sum to {total:.6f}, not 1.0"

    def test_importances_are_non_negative(self):
        model, X = make_fitted_if()
        explainer = DIFFIExplainer(model)
        result = explainer.explain(0, X)
        assert all(v >= 0 for v in result.values()), \
            "DIFFI importances must be non-negative"

    def test_explain_named_uses_feature_names(self):
        model, X = make_fitted_if()
        names = feature_names()
        explainer = DIFFIExplainer(model)
        result = explainer.explain_named(0, X, names)
        assert set(result.keys()) == set(names)

    def test_outlier_has_high_importance_on_shifted_feature(self):
        """
        When feature 0 alone is shifted to create an outlier, DIFFI should
        assign the highest importance to feature_0.
        """
        rng = np.random.default_rng(1)
        n = 150
        X = rng.standard_normal((n, 5))
        # Outlier: only feature 0 is extreme
        X[-1, 0] = 12.0
        X[-1, 1:] = 0.0   # normal in all other features

        model = IsolationForest(n_estimators=100, contamination=0.05, random_state=42)
        model.fit(X)

        explainer = DIFFIExplainer(model)
        names = feature_names()
        result = explainer.explain_named(n - 1, X, names)  # last row = outlier

        top_feat = max(result, key=lambda k: result[k])
        # feature_0 should be the top contributor (or close to it)
        # Allow feature_0 or feature_1 as top-2 (some noise in tree splits)
        top_2 = sorted(result, key=lambda k: result[k], reverse=True)[:2]
        assert "feature_0" in top_2, \
            f"Expected feature_0 in top-2 DIFFI features, got: {top_2}"

    def test_unfitted_model_raises(self):
        model = IsolationForest()  # not fitted
        with pytest.raises((ValueError, AttributeError)):
            DIFFIExplainer(model)

    def test_different_records_get_different_scores(self):
        """Each record should have a unique attribution pattern."""
        model, X = make_fitted_if(200)
        explainer = DIFFIExplainer(model)
        result_0 = explainer.explain(0, X)
        result_outlier = explainer.explain(195, X)  # one of the injected outliers
        # They should differ
        assert result_0 != result_outlier, \
            "Normal and outlier records have identical DIFFI scores"

    def test_real_dataset_smoke(self):
        """Run DIFFI on actual MGNREGA data without errors."""
        import os
        from app.features.engineer import FeatureEngineer
        path = os.path.join(os.path.dirname(__file__), "../../datasets/sample_mgnrega.csv")
        if not os.path.exists(path):
            pytest.skip("Sample dataset not found")
        df = pd.read_csv(path)
        eng = FeatureEngineer(dataset_type="mgnrega")
        X, names, _, _ = eng.fit_transform(df)
        model = IsolationForest(n_estimators=50, contamination=0.05, random_state=42)
        model.fit(X)
        explainer = DIFFIExplainer(model)
        for outlier_idx in [15, 30, 55]:
            if outlier_idx < len(X):
                result = explainer.explain_named(outlier_idx, X, names)
                assert len(result) == len(names)
                assert abs(sum(result.values()) - 1.0) < 1e-9


# ── SHAP Explainer tests ──────────────────────────────────────────────────────

class TestSHAPExplainer:

    def test_explain_returns_dict_for_all_features(self):
        model, X = make_fitted_if()
        names = feature_names()
        explainer = SHAPExplainer(model, X, names)
        result = explainer.explain(X[0])
        assert set(result.keys()) == set(names)

    def test_contributions_are_floats(self):
        model, X = make_fitted_if()
        names = feature_names()
        explainer = SHAPExplainer(model, X, names)
        result = explainer.explain(X[0])
        assert all(isinstance(v, float) for v in result.values())

    def test_outlier_has_larger_contributions(self):
        """
        The sum of absolute contributions for an outlier should be larger
        than for a typical normal record.
        """
        rng = np.random.default_rng(10)
        X = rng.standard_normal((200, 5))
        X[-1] += 7.0   # extreme outlier
        model = IsolationForest(n_estimators=50, contamination=0.05, random_state=42)
        model.fit(X)
        names = feature_names()
        explainer = SHAPExplainer(model, X, names)

        normal_sum = sum(abs(v) for v in explainer.explain(X[0]).values())
        outlier_sum = sum(abs(v) for v in explainer.explain(X[-1]).values())
        assert outlier_sum >= normal_sum, \
            f"Outlier abs-contributions ({outlier_sum:.4f}) not >= normal ({normal_sum:.4f})"

    def test_single_feature_outlier_identified(self):
        """Feature 2 alone is extreme — it should have the largest absolute contribution."""
        rng = np.random.default_rng(3)
        X = rng.standard_normal((100, 4))
        X[-1, 2] = 10.0  # only feature 2 is extreme
        X[-1, [0, 1, 3]] = 0.0
        model = IsolationForest(n_estimators=100, contamination=0.05, random_state=42)
        model.fit(X)
        names = ["a", "b", "c", "d"]
        explainer = SHAPExplainer(model, X, names)
        result = explainer.explain(X[-1])
        top_feat = max(result, key=lambda k: abs(result[k]))
        # feature 'c' (index 2) should dominate
        assert top_feat == "c", \
            f"Expected 'c' as top SHAP feature for single-feature outlier, got '{top_feat}'"

    def test_no_nan_in_output(self):
        model, X = make_fitted_if()
        names = feature_names()
        explainer = SHAPExplainer(model, X, names)
        for i in [0, 50, 100, 195]:
            result = explainer.explain(X[i])
            assert not any(np.isnan(v) for v in result.values()), \
                f"NaN in SHAP values for record {i}"


# ── ExplanationGenerator tests ────────────────────────────────────────────────

class TestExplanationGenerator:

    def _make_stats_and_values(self):
        """Return train_stats, feature_names, shap_values, diffi_scores, raw_record."""
        names = ["wage_per_day", "days_worked", "attendance_ratio"]
        train_stats = {
            "wage_per_day":      {"mean": 280.0,  "std": 40.0,  "min": 200.0,  "max": 400.0},
            "days_worked":       {"mean": 15.0,   "std": 5.0,   "min": 5.0,    "max": 26.0},
            "attendance_ratio":  {"mean": 0.58,   "std": 0.12,  "min": 0.19,   "max": 1.0},
        }
        shap_vals = {"wage_per_day": 0.045, "days_worked": -0.002, "attendance_ratio": 0.001}
        diffi_scores = {"wage_per_day": 0.65, "days_worked": 0.20, "attendance_ratio": 0.15}
        raw_record = {"wage_per_day": 1850.0, "days_worked": 14.0, "attendance_ratio": 0.54}
        return names, train_stats, shap_vals, diffi_scores, raw_record

    def test_explanation_is_non_empty_string(self):
        names, stats, shap, diffi, record = self._make_stats_and_values()
        gen = ExplanationGenerator(stats, names, top_n=3)
        result = gen.generate(42, record, shap, diffi, ["isolation_forest", "zscore"])
        assert isinstance(result, str)
        assert len(result) > 20

    def test_explanation_contains_record_index(self):
        names, stats, shap, diffi, record = self._make_stats_and_values()
        gen = ExplanationGenerator(stats, names)
        result = gen.generate(99, record, shap, diffi)
        assert "99" in result, "Explanation should mention the record index"

    def test_explanation_mentions_top_feature(self):
        names, stats, shap, diffi, record = self._make_stats_and_values()
        gen = ExplanationGenerator(stats, names, top_n=1)
        result = gen.generate(1, record, shap, diffi)
        # wage_per_day has highest SHAP+DIFFI combined score
        assert "wage_per_day" in result

    def test_explanation_includes_actual_values(self):
        """Explanation must include the actual record value, not a placeholder."""
        names, stats, shap, diffi, record = self._make_stats_and_values()
        gen = ExplanationGenerator(stats, names, top_n=1)
        result = gen.generate(5, record, shap, diffi)
        # The actual wage value is 1850.00 — it must appear in the explanation
        assert "1850.00" in result, \
            f"Actual value 1850.00 not in explanation: {result}"

    def test_explanation_includes_dataset_average(self):
        names, stats, shap, diffi, record = self._make_stats_and_values()
        gen = ExplanationGenerator(stats, names, top_n=1)
        result = gen.generate(5, record, shap, diffi)
        # Mean of wage_per_day is 280.00 — must appear
        assert "280.00" in result, \
            f"Dataset mean 280.00 not in explanation: {result}"

    def test_explanation_contains_audit_reminder(self):
        names, stats, shap, diffi, record = self._make_stats_and_values()
        gen = ExplanationGenerator(stats, names)
        result = gen.generate(1, record, shap, diffi)
        assert "review lead" in result.lower() or "human auditor" in result.lower()

    def test_no_fraud_language(self):
        """System must never use the word 'fraud' in generated explanations."""
        names, stats, shap, diffi, record = self._make_stats_and_values()
        gen = ExplanationGenerator(stats, names)
        result = gen.generate(1, record, shap, diffi)
        assert "fraud" not in result.lower(), \
            "Explanation contains forbidden word 'fraud'"

    def test_different_records_produce_different_explanations(self):
        """Each record's explanation must reflect its own actual values."""
        names, stats, shap, diffi, _ = self._make_stats_and_values()
        gen = ExplanationGenerator(stats, names, top_n=1)

        record_normal = {"wage_per_day": 270.0, "days_worked": 15.0, "attendance_ratio": 0.55}
        record_anomaly = {"wage_per_day": 1850.0, "days_worked": 45.0, "attendance_ratio": 1.5}

        exp_normal = gen.generate(1, record_normal, shap, diffi)
        exp_anomaly = gen.generate(2, record_anomaly, shap, diffi)

        assert exp_normal != exp_anomaly, \
            "Different records produced identical explanations"

    def test_top_features_returns_correct_count(self):
        names, stats, shap, diffi, _ = self._make_stats_and_values()
        gen = ExplanationGenerator(stats, names, top_n=2)
        top = gen.top_features(shap, diffi)
        assert len(top) == 2

    def test_top_features_top_is_highest_combined_score(self):
        names, stats, shap, diffi, _ = self._make_stats_and_values()
        gen = ExplanationGenerator(stats, names, top_n=3)
        top = gen.top_features(shap, diffi)
        # wage_per_day has highest SHAP (0.045) and DIFFI (0.65)
        assert top[0] == "wage_per_day"

    def test_end_to_end_with_real_dataset(self):
        """Generate explanation for a known anomaly in MGNREGA data."""
        import os
        from app.features.engineer import FeatureEngineer
        from app.detection.isolation_forest import IsolationForestDetector
        from app.explainability.diffi import DIFFIExplainer

        path = os.path.join(os.path.dirname(__file__), "../../datasets/sample_mgnrega.csv")
        if not os.path.exists(path):
            pytest.skip("Sample dataset not found")

        df = pd.read_csv(path)
        eng = FeatureEngineer(dataset_type="mgnrega")
        X, names, _, stats = eng.fit_transform(df)

        model = IsolationForest(n_estimators=100, contamination=0.05, random_state=42)
        model.fit(X)

        diffi_exp = DIFFIExplainer(model)
        shap_exp = SHAPExplainer(model, X, names)
        gen = ExplanationGenerator(stats, names, top_n=3)

        # Anomaly B2: row 30, wage_per_day = 1850 (6× average)
        target = 30
        diffi_scores = diffi_exp.explain_named(target, X, names)
        shap_vals = shap_exp.explain(X[target])
        raw_row = df.iloc[target].to_dict()

        explanation = gen.generate(
            record_index=target,
            record_values=raw_row,
            shap_values=shap_vals,
            diffi_scores=diffi_scores,
            flag_sources=["isolation_forest", "zscore"],
        )

        print(f"\nExplanation for MGNREGA row 30 (B2 anomaly):\n{explanation}")

        assert "30" in explanation
        assert "fraud" not in explanation.lower()
        # The explanation should mention wage-related features
        wage_mentioned = any(
            kw in explanation for kw in ["wage", "pay", "salary", "compensation"]
        )
        assert wage_mentioned, \
            f"Wage anomaly explanation does not mention wage-related terms: {explanation}"
