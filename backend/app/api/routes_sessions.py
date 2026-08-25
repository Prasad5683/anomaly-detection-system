"""
api/routes_sessions.py
=======================
POST /api/sessions/upload   — validate + ingest + fuse uploaded CSV files
GET  /api/sessions/{id}     — session metadata
GET  /api/sessions/{id}/summary  — dataset summary stats
GET  /api/sessions/{id}/fusion-log — conflict resolution log
"""

from __future__ import annotations

import json
import logging
import os
import uuid
from datetime import datetime
from pathlib import Path

import pandas as pd
from fastapi import APIRouter, File, Form, HTTPException, UploadFile, Depends
from fastapi.responses import JSONResponse
from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import settings
from app.ingestion.validator import IngestValidator
from app.ingestion.conflict_detector import ConflictDetector
from app.ingestion.conflict_resolver import ConflictResolver
from app.ingestion.fusion_logger import FusionLogger
from app.ingestion.dataset_type import detect_dataset_type
from app.models.database import get_db
from app.models.schemas import AnalysisSession, PipelineLog

logger = logging.getLogger(__name__)
router = APIRouter()


# ── POST /upload ─────────────────────────────────────────────────────────────

@router.post("/upload", summary="Upload CSV files and start a new analysis session")
async def upload_files(
    files: list[UploadFile] = File(..., description="One or more CSV files"),
    dataset_type_hint: str = Form(default="auto", description="census | mgnrega | election | auto"),
    missing_action: str = Form(default="exclude", description="exclude | impute"),
    db: AsyncSession = Depends(get_db),
):
    """
    Accepts one or more CSV files, validates each, fuses them, and
    returns a session_id for subsequent pipeline calls.

    - If any file fails hard validation, the whole upload is rejected.
    - Column exclusions/imputations are logged as warnings (not errors).
    - Conflict resolution decisions are stored in the fusion_log table.
    """
    if not files:
        raise HTTPException(status_code=400, detail="No files provided.")

    session_id = str(uuid.uuid4())
    validator = IngestValidator(missing_action=missing_action)
    validated_dfs: dict[str, pd.DataFrame] = {}
    all_warnings: list[str] = []
    column_reports_all: list[dict] = []

    # ── Validate each file ───────────────────────────────────────────────────
    for upload in files:
        if upload.filename and not upload.filename.lower().endswith(".csv"):
            raise HTTPException(
                status_code=400,
                detail=f"'{upload.filename}': Only CSV files are accepted."
            )
        raw_bytes = await upload.read()
        result = validator.validate(raw_bytes, filename=upload.filename or "upload.csv")

        if not result.valid:
            raise HTTPException(status_code=422, detail=result.error)

        all_warnings.extend(result.warnings)
        for cr in result.column_reports:
            column_reports_all.append({
                "file": upload.filename,
                "column": cr.name,
                "dtype": cr.dtype,
                "missing_pct": cr.missing_pct,
                "action": cr.action,
            })
        validated_dfs[upload.filename or f"file_{len(validated_dfs)}.csv"] = result.df

    # ── Detect dataset type ──────────────────────────────────────────────────
    first_df = next(iter(validated_dfs.values()))
    hint = dataset_type_hint if dataset_type_hint != "auto" else None
    detected_type = detect_dataset_type(first_df, hint=hint)

    # ── Detect & resolve conflicts ───────────────────────────────────────────
    detector = ConflictDetector(dataset_type=detected_type)
    detection_result = detector.detect(validated_dfs)

    source_order = list(validated_dfs.keys())
    resolver = ConflictResolver(strategy="rule_based", source_priority=source_order)
    fused_df, resolutions = resolver.resolve(
        detection_result.fused_df,
        detection_result.conflicts,
        detection_result.key_columns,
    )

    # ── Persist session record ───────────────────────────────────────────────
    missing_summary = {}
    for col in fused_df.columns:
        pct = fused_df[col].isna().mean()
        if pct > 0:
            missing_summary[col] = round(float(pct), 4)

    cfg = {
        "contamination": settings.default_contamination,
        "zscore_threshold": settings.default_zscore_threshold,
        "top_n_features": settings.default_top_n_features,
        "llm_validation_enabled": False,
        "missing_action": missing_action,
    }

    session_row = AnalysisSession(
        id=session_id,
        created_at=datetime.utcnow(),
        status="ingested",
        file_names=json.dumps(list(validated_dfs.keys())),
        dataset_type=detected_type,
        record_count=len(fused_df),
        feature_count=0,
        anomaly_count=0,
        missing_value_summary=json.dumps(missing_summary),
        config=json.dumps(cfg),
        fused_data_path="",
        error_message="",
    )
    db.add(session_row)

    # Log ingestion stage
    db.add(PipelineLog(
        session_id=session_id,
        stage="ingestion",
        status="complete",
        message=(
            f"Validated {len(validated_dfs)} file(s), "
            f"{len(detection_result.conflicts)} conflicts detected, "
            f"{len(resolutions)} resolved. "
            f"Fused shape: {fused_df.shape}."
        ),
        created_at=datetime.utcnow(),
    ))
    await db.flush()

    # ── Save fused data to parquet ───────────────────────────────────────────
    os.makedirs(settings.upload_dir, exist_ok=True)
    parquet_path = os.path.join(settings.upload_dir, f"{session_id}.parquet")
    fused_df.to_parquet(parquet_path, index=False)

    await db.execute(
        update(AnalysisSession)
        .where(AnalysisSession.id == session_id)
        .values(fused_data_path=parquet_path, updated_at=datetime.utcnow())
    )

    # ── Persist fusion log ───────────────────────────────────────────────────
    fusion_logger = FusionLogger(session_id=session_id, db=db)
    await fusion_logger.log_resolutions(resolutions)

    await db.commit()

    logger.info(f"Session {session_id} created: type={detected_type}, rows={len(fused_df)}")

    return {
        "session_id": session_id,
        "dataset_type": detected_type,
        "record_count": len(fused_df),
        "files_processed": list(validated_dfs.keys()),
        "conflicts_detected": len(detection_result.conflicts),
        "conflicts_resolved": len(resolutions),
        "key_columns": detection_result.key_columns,
        "warnings": all_warnings,
        "column_reports": column_reports_all,
        "next_step": f"POST /api/sessions/{session_id}/run",
    }


# ── GET /{session_id} ─────────────────────────────────────────────────────────

@router.get("/{session_id}", summary="Get session metadata")
async def get_session(session_id: str, db: AsyncSession = Depends(get_db)):
    session = await _get_session_or_404(session_id, db)
    return _session_to_dict(session)


# ── GET /{session_id}/summary ─────────────────────────────────────────────────

@router.get("/{session_id}/summary", summary="Get dataset summary statistics")
async def get_summary(session_id: str, db: AsyncSession = Depends(get_db)):
    session = await _get_session_or_404(session_id, db)

    # Load fused data for column-level stats
    if not session.fused_data_path or not Path(session.fused_data_path).exists():
        raise HTTPException(status_code=404, detail="Fused dataset not found on disk.")

    df = pd.read_parquet(session.fused_data_path)
    numeric_cols = df.select_dtypes(include=["number"]).columns.tolist()
    non_numeric_cols = [c for c in df.columns if c not in numeric_cols]

    col_stats = {}
    for col in numeric_cols:
        col_stats[col] = {
            "mean": round(float(df[col].mean()), 4),
            "std":  round(float(df[col].std()), 4),
            "min":  round(float(df[col].min()), 4),
            "max":  round(float(df[col].max()), 4),
            "missing_pct": round(float(df[col].isna().mean()), 4),
        }

    return {
        "session_id": session_id,
        "dataset_type": session.dataset_type,
        "record_count": len(df),
        "column_count": len(df.columns),
        "numeric_columns": numeric_cols,
        "categorical_columns": non_numeric_cols,
        "anomaly_count": session.anomaly_count,
        "anomaly_pct": round(session.anomaly_count / max(len(df), 1) * 100, 2),
        "missing_value_summary": json.loads(session.missing_value_summary or "{}"),
        "column_statistics": col_stats,
        "status": session.status,
    }


# ── GET /{session_id}/fusion-log ──────────────────────────────────────────────

@router.get("/{session_id}/fusion-log", summary="Get conflict resolution log")
async def get_fusion_log(session_id: str, db: AsyncSession = Depends(get_db)):
    await _get_session_or_404(session_id, db)
    fusion_logger = FusionLogger(session_id=session_id, db=db)
    entries = await fusion_logger.get_log()
    return {
        "session_id": session_id,
        "total_resolutions": len(entries),
        "entries": [
            {
                "id": e.id,
                "entity_key": e.entity_key,
                "field_name": e.field_name,
                "source_a": e.source_a,
                "value_a": e.value_a,
                "source_b": e.source_b,
                "value_b": e.value_b,
                "resolved_value": e.resolved_value,
                "strategy": e.strategy,
            }
            for e in entries
        ],
    }


# ── Helpers ───────────────────────────────────────────────────────────────────

async def _get_session_or_404(session_id: str, db: AsyncSession) -> AnalysisSession:
    result = await db.execute(
        select(AnalysisSession).where(AnalysisSession.id == session_id)
    )
    session = result.scalar_one_or_none()
    if session is None:
        raise HTTPException(status_code=404, detail=f"Session '{session_id}' not found.")
    return session


def _session_to_dict(session: AnalysisSession) -> dict:
    return {
        "session_id": session.id,
        "status": session.status,
        "dataset_type": session.dataset_type,
        "record_count": session.record_count,
        "feature_count": session.feature_count,
        "anomaly_count": session.anomaly_count,
        "file_names": json.loads(session.file_names or "[]"),
        "config": json.loads(session.config or "{}"),
        "created_at": session.created_at.isoformat() if session.created_at else None,
        "error_message": session.error_message,
    }
