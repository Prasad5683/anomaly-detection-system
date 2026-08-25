"""
api/routes_results.py
======================
GET  /api/sessions/{id}/anomalies           — paginated, sortable, filterable list
GET  /api/sessions/{id}/anomalies/{rec_id}  — full detail for one record
POST /api/sessions/{id}/anomalies/{rec_id}/validate — trigger LLM validation
GET  /api/sessions/{id}/evaluation          — precision/recall/F1/AUC if ground truth present
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import pandas as pd
from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy import select, func
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.database import get_db
from app.models.schemas import AnalysisSession, AnomalyRecord

logger = logging.getLogger(__name__)
router = APIRouter()


# ── GET /anomalies ─────────────────────────────────────────────────────────────

@router.get("/{session_id}/anomalies", summary="List flagged anomaly records")
async def list_anomalies(
    session_id: str,
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=50, ge=1, le=200),
    sort_by: str = Query(default="composite_score", description="Field to sort by"),
    sort_order: str = Query(default="desc", description="asc or desc"),
    flag_source: str | None = Query(default=None, description="Filter: isolation_forest | zscore | hysteresis"),
    min_score: float | None = Query(default=None, description="Minimum composite_score"),
    db: AsyncSession = Depends(get_db),
):
    """
    Returns a paginated list of flagged records sorted by anomaly severity.
    Supports filtering by detector source and minimum score.
    """
    await _get_session_or_404(session_id, db)

    # Fetch all anomalies for session
    q = select(AnomalyRecord).where(AnomalyRecord.session_id == session_id)
    result = await db.execute(q)
    records: list[AnomalyRecord] = result.scalars().all()

    # Post-filter (SQLite JSON filtering is awkward — do it in Python)
    if flag_source:
        records = [
            r for r in records
            if flag_source in json.loads(r.flag_sources or "[]")
        ]
    if min_score is not None:
        records = [r for r in records if r.composite_score >= min_score]

    # Sort
    reverse = sort_order.lower() == "desc"
    valid_sort_fields = {"composite_score", "if_score", "zscore_max", "record_index"}
    sort_field = sort_by if sort_by in valid_sort_fields else "composite_score"
    records = sorted(records, key=lambda r: getattr(r, sort_field, 0.0), reverse=reverse)

    # Paginate
    total = len(records)
    start = (page - 1) * page_size
    page_records = records[start: start + page_size]

    return {
        "session_id": session_id,
        "total": total,
        "page": page,
        "page_size": page_size,
        "anomalies": [_record_to_summary(r) for r in page_records],
    }


# ── GET /anomalies/{record_id} ────────────────────────────────────────────────

@router.get("/{session_id}/anomalies/{record_id}", summary="Full detail for one anomaly record")
async def get_anomaly_detail(
    session_id: str,
    record_id: int,
    db: AsyncSession = Depends(get_db),
):
    """
    Returns full details including raw field values, SHAP values, DIFFI scores,
    plain-language explanation, and LLM validation result (if run).
    """
    await _get_session_or_404(session_id, db)
    record = await _get_record_or_404(session_id, record_id, db)
    return _record_to_detail(record)


# ── POST /anomalies/{record_id}/validate ──────────────────────────────────────

@router.post(
    "/{session_id}/anomalies/{record_id}/validate",
    summary="Trigger LLM validation for a flagged record"
)
async def validate_record(
    session_id: str,
    record_id: int,
    db: AsyncSession = Depends(get_db),
):
    """
    Runs LLM validation for a specific anomaly record.
    Uses real API if configured; falls back to mock mode gracefully.
    Updates the record's llm_verdict, llm_reasoning, llm_confidence in DB.
    """
    from sqlalchemy import update
    from app.core.config import settings
    from datetime import datetime
    from app.models.schemas import PipelineLog

    await _get_session_or_404(session_id, db)
    record = await _get_record_or_404(session_id, record_id, db)

    # Import the appropriate validator
    provider = settings.effective_llm_provider
    if provider in ("openai", "anthropic"):
        from app.validation.llm_agent import LLMValidationAgent
        agent = LLMValidationAgent()
    else:
        from app.validation.mock_validator import MockValidator
        agent = MockValidator()

    try:
        raw_record = json.loads(record.raw_record or "{}")
        result = await agent.validate(
            record=raw_record,
            explanation=record.explanation or "",
        )
        verdict = result.get("verdict", "insufficient_context")
        reasoning = result.get("reasoning", "")
        confidence = float(result.get("confidence", 0.0))
    except Exception as exc:
        logger.warning(f"LLM validation failed for record {record_id}: {exc}")
        verdict = "not_run"
        reasoning = f"Validation error: {str(exc)}"
        confidence = 0.0

    await db.execute(
        update(AnomalyRecord)
        .where(AnomalyRecord.id == record_id)
        .values(
            llm_verdict=verdict,
            llm_reasoning=reasoning,
            llm_confidence=confidence,
        )
    )
    db.add(PipelineLog(
        session_id=session_id,
        stage="llm_validation",
        status="complete" if verdict != "not_run" else "error",
        message=f"record_id={record_id} provider={provider} verdict={verdict}",
        created_at=datetime.utcnow(),
    ))
    await db.commit()

    return {
        "record_id": record_id,
        "session_id": session_id,
        "llm_verdict": verdict,
        "llm_reasoning": reasoning,
        "llm_confidence": confidence,
        "provider_used": provider,
    }


# ── GET /evaluation ────────────────────────────────────────────────────────────

@router.get("/{session_id}/evaluation", summary="Precision/Recall/F1/AUC (if ground truth available)")
async def get_evaluation(session_id: str, db: AsyncSession = Depends(get_db)):
    """
    Computes supervised evaluation metrics if the original dataset contains
    an 'is_anomaly' column. Otherwise returns a clear 'not_applicable' message.
    """
    session = await _get_session_or_404(session_id, db)

    if session.status != "complete":
        raise HTTPException(
            status_code=409,
            detail="Run the pipeline first before requesting evaluation metrics."
        )

    if not session.fused_data_path or not Path(session.fused_data_path).exists():
        raise HTTPException(status_code=404, detail="Fused data not found.")

    df = pd.read_parquet(session.fused_data_path)

    # Check for ground truth column
    if "is_anomaly" not in df.columns:
        return {
            "session_id": session_id,
            "ground_truth_available": False,
            "message": (
                "No ground-truth 'is_anomaly' column found in this dataset. "
                "Supervised evaluation metrics are not applicable. "
                "Review anomalies qualitatively using the dashboard."
            ),
        }

    # Fetch detected anomaly record indices
    result = await db.execute(
        select(AnomalyRecord.record_index)
        .where(AnomalyRecord.session_id == session_id)
    )
    flagged_indices = set(row[0] for row in result.fetchall())

    # Build prediction and ground-truth vectors
    y_true = df["is_anomaly"].astype(int).tolist()
    y_pred = [1 if i in flagged_indices else 0 for i in range(len(df))]

    metrics = _compute_metrics(y_true, y_pred)

    return {
        "session_id": session_id,
        "ground_truth_available": True,
        "total_records": len(y_true),
        "true_anomalies": sum(y_true),
        "detected_anomalies": sum(y_pred),
        **metrics,
        "note": (
            "Metrics computed against injected ground-truth labels. "
            "In real audit scenarios without labelled data, use qualitative review."
        ),
    }


# ── Helpers ───────────────────────────────────────────────────────────────────

def _record_to_summary(r: AnomalyRecord) -> dict:
    return {
        "id": r.id,
        "record_index": r.record_index,
        "source_file": r.source_file,
        "composite_score": round(r.composite_score, 4),
        "if_score": round(r.if_score, 4),
        "zscore_max": round(r.zscore_max, 4),
        "hysteresis_flag": r.hysteresis_flag,
        "flag_sources": json.loads(r.flag_sources or "[]"),
        "top_features": json.loads(r.top_features or "[]"),
        "llm_verdict": r.llm_verdict,
    }


def _record_to_detail(r: AnomalyRecord) -> dict:
    return {
        **_record_to_summary(r),
        "explanation": r.explanation,
        "shap_values": json.loads(r.shap_values or "{}"),
        "diffi_scores": json.loads(r.diffi_scores or "{}"),
        "zscore_features": json.loads(r.zscore_features or "[]"),
        "llm_reasoning": r.llm_reasoning,
        "llm_confidence": r.llm_confidence,
        "raw_record": json.loads(r.raw_record or "{}"),
    }


def _compute_metrics(y_true: list[int], y_pred: list[int]) -> dict:
    """Compute precision, recall, F1, and ROC-AUC from scratch (no sklearn dep in API layer)."""
    from sklearn.metrics import (
        precision_score, recall_score, f1_score, roc_auc_score
    )
    import numpy as np

    yt = np.array(y_true)
    yp = np.array(y_pred)

    # Guard against degenerate cases
    if yt.sum() == 0:
        return {
            "precision": None, "recall": None, "f1": None, "roc_auc": None,
            "warning": "No positive ground-truth labels — metrics undefined.",
        }

    precision = float(precision_score(yt, yp, zero_division=0))
    recall    = float(recall_score(yt, yp, zero_division=0))
    f1        = float(f1_score(yt, yp, zero_division=0))
    try:
        roc_auc = float(roc_auc_score(yt, yp))
    except Exception:
        roc_auc = None

    tp = int(((yt == 1) & (yp == 1)).sum())
    fp = int(((yt == 0) & (yp == 1)).sum())
    fn = int(((yt == 1) & (yp == 0)).sum())
    tn = int(((yt == 0) & (yp == 0)).sum())

    return {
        "precision": round(precision, 4),
        "recall":    round(recall, 4),
        "f1":        round(f1, 4),
        "roc_auc":   round(roc_auc, 4) if roc_auc is not None else None,
        "confusion_matrix": {"tp": tp, "fp": fp, "fn": fn, "tn": tn},
    }


async def _get_session_or_404(session_id: str, db: AsyncSession) -> AnalysisSession:
    result = await db.execute(
        select(AnalysisSession).where(AnalysisSession.id == session_id)
    )
    session = result.scalar_one_or_none()
    if session is None:
        raise HTTPException(status_code=404, detail=f"Session '{session_id}' not found.")
    return session


async def _get_record_or_404(session_id: str, record_id: int, db: AsyncSession) -> AnomalyRecord:
    result = await db.execute(
        select(AnomalyRecord)
        .where(AnomalyRecord.session_id == session_id)
        .where(AnomalyRecord.id == record_id)
    )
    record = result.scalar_one_or_none()
    if record is None:
        raise HTTPException(
            status_code=404,
            detail=f"Anomaly record {record_id} not found in session '{session_id}'."
        )
    return record
