"""
api/routes_pipeline.py
=======================
POST /api/sessions/{id}/run        — run full pipeline on ingested session
POST /api/sessions/{id}/configure  — update params and re-run detection only
GET  /api/sessions/{id}/status     — pipeline stage progress
GET  /api/sessions/{id}/features/summary — feature table summary
"""

from __future__ import annotations

import json
import logging
from datetime import datetime

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import settings
from app.core.pipeline import run_pipeline
from app.models.database import get_db
from app.models.schemas import AnalysisSession, PipelineLog

logger = logging.getLogger(__name__)
router = APIRouter()


# ── Request bodies ────────────────────────────────────────────────────────────

class RunRequest(BaseModel):
    contamination: float = Field(default=0.05, ge=0.001, le=0.499)
    zscore_threshold: float = Field(default=3.0, ge=1.0, le=10.0)
    top_n_features: int = Field(default=3, ge=1, le=10)
    llm_validation_enabled: bool = False


class ConfigureRequest(BaseModel):
    contamination: float = Field(default=0.05, ge=0.001, le=0.499)
    zscore_threshold: float = Field(default=3.0, ge=1.0, le=10.0)
    top_n_features: int = Field(default=3, ge=1, le=10)


# ── POST /run ─────────────────────────────────────────────────────────────────

@router.post("/{session_id}/run", summary="Run full pipeline (features → detect → explain)")
async def run_session_pipeline(
    session_id: str,
    body: RunRequest = RunRequest(),
    db: AsyncSession = Depends(get_db),
):
    """
    Triggers the full analysis pipeline for an already-ingested session.
    Stages: feature engineering → anomaly detection → explainability.
    LLM validation is triggered separately per-record.
    """
    session = await _get_session_or_404(session_id, db)

    if session.status not in ("ingested", "complete", "error"):
        raise HTTPException(
            status_code=409,
            detail=f"Session is in status '{session.status}' — cannot run pipeline now."
        )

    try:
        result = await run_pipeline(
            session_id=session_id,
            db=db,
            contamination=body.contamination,
            zscore_threshold=body.zscore_threshold,
            top_n_features=body.top_n_features,
        )
        return {
            "session_id": session_id,
            "status": result["status"],
            "anomaly_count": result["anomaly_count"],
            "feature_count": result["feature_count"],
            "message": (
                f"Pipeline complete. {result['anomaly_count']} anomalies detected "
                f"across {result['feature_count']} features."
            ),
        }
    except Exception as exc:
        logger.exception(f"Pipeline failed for session {session_id}: {exc}")
        raise HTTPException(status_code=500, detail=f"Pipeline error: {str(exc)}")


# ── POST /configure ───────────────────────────────────────────────────────────

@router.post("/{session_id}/configure", summary="Update detection params and re-run")
async def configure_and_rerun(
    session_id: str,
    body: ConfigureRequest,
    db: AsyncSession = Depends(get_db),
):
    """
    Update contamination/threshold/top_n and re-run detection + explainability
    without re-uploading or re-running feature engineering.
    """
    session = await _get_session_or_404(session_id, db)

    if session.status not in ("complete", "error"):
        raise HTTPException(
            status_code=409,
            detail=(
                f"Session must be in 'complete' or 'error' status to reconfigure. "
                f"Current: '{session.status}'. Run /run first."
            )
        )

    try:
        result = await run_pipeline(
            session_id=session_id,
            db=db,
            contamination=body.contamination,
            zscore_threshold=body.zscore_threshold,
            top_n_features=body.top_n_features,
        )
        return {
            "session_id": session_id,
            "status": result["status"],
            "anomaly_count": result["anomaly_count"],
            "config_applied": {
                "contamination": body.contamination,
                "zscore_threshold": body.zscore_threshold,
                "top_n_features": body.top_n_features,
            },
        }
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Reconfigure error: {str(exc)}")


# ── GET /status ───────────────────────────────────────────────────────────────

@router.get("/{session_id}/status", summary="Get pipeline stage progress")
async def get_pipeline_status(session_id: str, db: AsyncSession = Depends(get_db)):
    """Returns the latest status of each pipeline stage from the pipeline_log."""
    await _get_session_or_404(session_id, db)

    result = await db.execute(
        select(PipelineLog)
        .where(PipelineLog.session_id == session_id)
        .order_by(PipelineLog.created_at)
    )
    logs = result.scalars().all()

    # Collapse to latest status per stage
    stage_status: dict[str, dict] = {}
    for log in logs:
        stage_status[log.stage] = {
            "stage": log.stage,
            "status": log.status,
            "message": log.message,
            "timestamp": log.created_at.isoformat() if log.created_at else None,
        }

    return {
        "session_id": session_id,
        "stages": list(stage_status.values()),
        "log_entries": len(logs),
    }


# ── GET /features/summary ─────────────────────────────────────────────────────

@router.get("/{session_id}/features/summary", summary="Get engineered feature table summary")
async def get_features_summary(session_id: str, db: AsyncSession = Depends(get_db)):
    """
    Returns feature names and statistics for the engineered feature matrix.
    Requires the pipeline to have been run (status=complete).
    """
    import pandas as pd
    from pathlib import Path
    from app.features.engineer import FeatureEngineer

    session = await _get_session_or_404(session_id, db)

    if not session.fused_data_path or not Path(session.fused_data_path).exists():
        raise HTTPException(status_code=404, detail="Fused dataset not found. Upload first.")

    df = pd.read_parquet(session.fused_data_path)
    eng = FeatureEngineer(dataset_type=session.dataset_type)
    _, feature_names, _, train_stats = eng.fit_transform(df)

    return {
        "session_id": session_id,
        "feature_count": len(feature_names),
        "features": eng.get_feature_summary(feature_names, train_stats),
    }


# ── Helper ────────────────────────────────────────────────────────────────────

async def _get_session_or_404(session_id: str, db: AsyncSession) -> AnalysisSession:
    result = await db.execute(
        select(AnalysisSession).where(AnalysisSession.id == session_id)
    )
    session = result.scalar_one_or_none()
    if session is None:
        raise HTTPException(status_code=404, detail=f"Session '{session_id}' not found.")
    return session
