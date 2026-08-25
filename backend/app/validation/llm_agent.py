"""
app/validation/llm_agent.py
============================
LLM plausibility check for a flagged record.

Two explicit steps (viva-friendly, LangChain-style chain without a
heavy multi-agent framework):

  1. ContextAssembler  — builds a prompt from the record + explanation
  2. VerdictExtractor  — calls the real LLM API and parses JSON

Allowed verdicts only:
  - supports_anomaly
  - plausible_alternative
  - insufficient_context

Never "confirmed fraud" / "fraud detected".
"""

from __future__ import annotations

import json
import logging
import re
from typing import Any

from app.core.config import settings

logger = logging.getLogger(__name__)

ALLOWED_VERDICTS = {
    "supports_anomaly",
    "plausible_alternative",
    "insufficient_context",
}

SYSTEM_INSTRUCTIONS = """You are an audit assistant helping a human reviewer.
You receive one flagged public-dataset record and a statistical explanation.
Assess whether the flag looks statistically/operationally plausible.

You MUST return a single JSON object with keys:
  verdict: one of "supports_anomaly", "plausible_alternative", "insufficient_context"
  reasoning: 2-5 sentences in plain language
  confidence: number between 0 and 1

Rules:
- Do NOT say fraud, scam, or criminal. These are review leads, not verdicts.
- supports_anomaly = the numbers look inconsistent or implausible given the explanation.
- plausible_alternative = a benign operational reason could explain the values.
- insufficient_context = you cannot tell without more domain knowledge.
- Use only the provided record fields and explanation. Do not invent extra facts.
"""


class ContextAssembler:
    """Step 1 — turn record + explanation into a prompt string."""

    def assemble(self, record: dict, explanation: str) -> str:
        safe_record = _json_safe(record)
        return (
            "Flagged record fields (JSON):\n"
            f"{json.dumps(safe_record, indent=2, default=str)}\n\n"
            "Statistical explanation generated from SHAP/DIFFI attribution:\n"
            f"{explanation or '(no explanation provided)'}\n\n"
            "Return only JSON with keys verdict, reasoning, confidence."
        )


class VerdictExtractor:
    """Step 2 — parse model text into a constrained verdict dict."""

    def extract(self, raw_text: str) -> dict:
        payload = _parse_json_object(raw_text)
        verdict = str(payload.get("verdict", "insufficient_context")).strip().lower()
        verdict = verdict.replace(" ", "_").replace("-", "_")
        if verdict not in ALLOWED_VERDICTS:
            # Map common near-misses; never map to fraud language.
            if "plausible" in verdict or "alternative" in verdict:
                verdict = "plausible_alternative"
            elif "support" in verdict or "anomaly" in verdict:
                verdict = "supports_anomaly"
            else:
                verdict = "insufficient_context"

        reasoning = str(payload.get("reasoning", "")).strip()
        if not reasoning:
            reasoning = "The model did not return usable reasoning."

        try:
            confidence = float(payload.get("confidence", 0.0))
        except (TypeError, ValueError):
            confidence = 0.0
        confidence = max(0.0, min(1.0, confidence))

        banned = ("confirmed fraud", "fraud detected", "is fraud")
        lowered = reasoning.lower()
        if any(b in lowered for b in banned):
            reasoning = (
                "Model output contained prohibited verdict language and was rewritten. "
                "Treat this as a review lead only. Original statistical explanation still applies."
            )
            verdict = "insufficient_context"

        return {
            "verdict": verdict,
            "reasoning": reasoning,
            "confidence": confidence,
            "mode": "live_llm",
        }


class LLMValidationAgent:
    """
    Real LLM call (OpenAI or Anthropic) + structured extraction.
    Callers should only instantiate this when a key is configured.
    """

    def __init__(self):
        self.provider = settings.effective_llm_provider
        self.assembler = ContextAssembler()
        self.extractor = VerdictExtractor()

    async def validate(self, record: dict, explanation: str) -> dict:
        prompt = self.assembler.assemble(record or {}, explanation or "")
        raw = await self._invoke_llm(prompt)
        return self.extractor.extract(raw)

    async def _invoke_llm(self, prompt: str) -> str:
        timeout = settings.llm_timeout_seconds
        if self.provider == "openai":
            return await self._invoke_openai(prompt, timeout)
        if self.provider == "anthropic":
            return await self._invoke_anthropic(prompt, timeout)
        raise RuntimeError("LLMValidationAgent requires openai or anthropic provider")

    async def _invoke_openai(self, prompt: str, timeout: int) -> str:
        # Prefer LangChain if installed; fall back to official SDK.
        try:
            from langchain_openai import ChatOpenAI
            from langchain_core.messages import HumanMessage, SystemMessage

            llm = ChatOpenAI(
                model=settings.llm_model_openai,
                api_key=settings.openai_api_key,
                timeout=timeout,
                temperature=0,
            )
            resp = await llm.ainvoke(
                [SystemMessage(content=SYSTEM_INSTRUCTIONS), HumanMessage(content=prompt)]
            )
            return str(resp.content)
        except Exception as exc:
            logger.info("LangChain OpenAI path unused/failed (%s); using openai SDK", exc)

        from openai import AsyncOpenAI

        client = AsyncOpenAI(api_key=settings.openai_api_key, timeout=timeout)
        resp = await client.chat.completions.create(
            model=settings.llm_model_openai,
            temperature=0,
            messages=[
                {"role": "system", "content": SYSTEM_INSTRUCTIONS},
                {"role": "user", "content": prompt},
            ],
        )
        return resp.choices[0].message.content or ""

    async def _invoke_anthropic(self, prompt: str, timeout: int) -> str:
        try:
            from langchain_anthropic import ChatAnthropic
            from langchain_core.messages import HumanMessage, SystemMessage

            llm = ChatAnthropic(
                model=settings.llm_model_anthropic,
                api_key=settings.anthropic_api_key,
                timeout=timeout,
                temperature=0,
            )
            resp = await llm.ainvoke(
                [SystemMessage(content=SYSTEM_INSTRUCTIONS), HumanMessage(content=prompt)]
            )
            return str(resp.content)
        except Exception as exc:
            logger.info("LangChain Anthropic path unused/failed (%s); using anthropic SDK", exc)

        from anthropic import AsyncAnthropic

        client = AsyncAnthropic(api_key=settings.anthropic_api_key, timeout=timeout)
        resp = await client.messages.create(
            model=settings.llm_model_anthropic,
            max_tokens=600,
            temperature=0,
            system=SYSTEM_INSTRUCTIONS,
            messages=[{"role": "user", "content": prompt}],
        )
        parts = []
        for block in resp.content:
            text = getattr(block, "text", None)
            if text:
                parts.append(text)
        return "\n".join(parts)


def _parse_json_object(raw_text: str) -> dict:
    text = (raw_text or "").strip()
    if not text:
        return {}
    try:
        obj = json.loads(text)
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        pass
    match = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if match:
        try:
            obj = json.loads(match.group(0))
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            return {}
    return {}


def _json_safe(record: dict) -> dict[str, Any]:
    out = {}
    for key, value in (record or {}).items():
        if hasattr(value, "item"):
            try:
                out[str(key)] = value.item()
                continue
            except Exception:
                pass
        out[str(key)] = value
    return out
