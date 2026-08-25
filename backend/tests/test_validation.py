"""Unit tests for LLM validation (mock + JSON extraction)."""

import asyncio

from app.validation.mock_validator import MOCK_PREFIX, MockValidator
from app.validation.llm_agent import VerdictExtractor


def test_mock_validator_is_labelled():
    result = asyncio.run(MockValidator().validate(
        {"job_card_id": "JC1", "wage_per_day": 1850},
        "Wage_Per_Day is 6.2 standard deviations above the mean.",
    ))
    assert result["verdict"] == "mock_mode"
    assert result["confidence"] == 0.0
    assert MOCK_PREFIX in result["reasoning"]
    assert result["mode"] == "offline_mock"


def test_verdict_extractor_accepts_json():
    raw = '{"verdict": "supports_anomaly", "reasoning": "Turnout exceeds 100%.", "confidence": 0.8}'
    out = VerdictExtractor().extract(raw)
    assert out["verdict"] == "supports_anomaly"
    assert out["confidence"] == 0.8
    assert "Turnout" in out["reasoning"]


def test_verdict_extractor_strips_fraud_language():
    raw = '{"verdict": "supports_anomaly", "reasoning": "This is confirmed fraud.", "confidence": 0.9}'
    out = VerdictExtractor().extract(raw)
    assert out["verdict"] == "insufficient_context"
    assert "fraud" not in out["reasoning"].lower() or "prohibited" in out["reasoning"].lower()
