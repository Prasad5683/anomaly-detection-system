"""
app/validation/mock_validator.py
================================
Offline fallback used when no LLM API key is configured.

This module is intentionally loud about being a mock: the verdict is
`mock_mode`, the reasoning starts with a labelled prefix, and the UI
must display that label. It never invents a real-looking LLM assessment.
"""

from __future__ import annotations


MOCK_PREFIX = "[OFFLINE MOCK — no LLM API key configured]"


class MockValidator:
    """Returns a structured placeholder. Never pretends a real call happened."""

    async def validate(self, record: dict, explanation: str) -> dict:
        n_fields = len(record) if isinstance(record, dict) else 0
        snippet = (explanation or "").strip()
        if len(snippet) > 180:
            snippet = snippet[:180] + "…"

        reasoning = (
            f"{MOCK_PREFIX} LLM validation was not executed. "
            f"The record has {n_fields} fields. "
            "A real Anthropic or OpenAI call would assess plausibility using "
            "the explanation below. Configure LLM_PROVIDER plus an API key "
            "to enable live validation. "
            f"Stored explanation preview: {snippet or '(empty)'}"
        )
        return {
            "verdict": "mock_mode",
            "reasoning": reasoning,
            "confidence": 0.0,
            "mode": "offline_mock",
        }
