"""
app/core/pipeline.py
====================
Pipeline orchestrator — coordinates the six-stage analysis pipeline.
Each stage writes a PipelineLog entry so the frontend can poll progress.

Stage order:
  1. ingestion   (handled in routes_sessions before this is called)
  2. features
  3. detection
  4. explainability
  5. llm_validation  (optional, triggered separately)
"""

import json
import logging
from datetime import datetime
from pathlib import Path

import pandas as pd
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select, update

from app.models.schemas import AnalysisSession, AnomalyRecord, PipelineLog
from app.core.config import settings

logger = logging.getLogger(__name__)


# ── Stage progress helpers ────────────────────────────────────────────────────

async def _log_stage(db: AsyncSession, session_id: str, stage: str, status: str, message: str = ""):
    db.add(PipelineLog(
        session_id=session_id,
        stage=stage,
        status=status,
        message=message,
        created_at=datetime.utcnow(),
    ))
    await db.flush()


async def _update_session_status(db: AsyncSession, session_id: str, status: str, **kwargs):
    values = {"status": status, "updated_at": datetime.utcnow(), **kwargs}
    await db.execute(
        update(AnalysisSession).where(AnalysisSession.id == session_id).values(**values)
    )
    await db.flush()


# ── Main orchestrator ─────────────────────────────────────────────────────────

async def run_pipeline(
    session_id: str,
    db: AsyncSession,
    contamination: float | None = None,
    zscore_threshold: float | None = None,
    top_n_features: int | None = None,
) -> dict:
    """
    Run stages 2–4 (features → detection → explainability) for a session.
    Stage 1 (ingestion/fusion) must already be complete before calling this.

    Returns a summary dict with anomaly_count and status.
    """
    # Load session
    result = await db.execute(select(AnalysisSession).where(AnalysisSession.id == session_id))
    session = result.scalar_one_or_none()
    if session is None:
        raise ValueError(f"Session {session_id} not found")

    if not session.fused_data_path or not Path(session.fused_data_path).exists():
        raise ValueError("Fused dataset not found — run ingestion first")

    # Resolve config — use provided params or fall back to session config or defaults
    cfg = session.get_config()
    contamination = contamination if contamination is not None else cfg.get("contamination", settings.default_contamination)
    zscore_threshold = zscore_threshold if zscore_threshold is not None else cfg.get("zscore_threshold", settings.default_zscore_threshold)
    top_n = top_n_features if top_n_features is not None else cfg.get("top_n_features", settings.default_top_n_features)

    cfg.update({"contamination": contamination, "zscore_threshold": zscore_threshold, "top_n_features": top_n})
    await _update_session_status(db, session_id, "running")
    await db.execute(
        update(AnalysisSession)
        .where(AnalysisSession.id == session_id)
        .values(config=json.dumps(cfg))
    )

    try:
        # ── Load fused data ──────────────────────────────────────────────────
        df = pd.read_parquet(session.fused_data_path)
        logger.info(f"[{session_id}] Loaded fused data: {df.shape}")

        # ── Stage 2: Feature Engineering ────────────────────────────────────
        await _log_stage(db, session_id, "features", "started")
        from app.features.engineer import FeatureEngineer
        engineer = FeatureEngineer(dataset_type=session.dataset_type)
        X, feature_names, scaler, train_stats = engineer.fit_transform(df)
        await _log_stage(db, session_id, "features", "complete",
                         f"{len(feature_names)} features engineered")
        logger.info(f"[{session_id}] Features: {feature_names}")

        # ── Stage 3: Anomaly Detection ───────────────────────────────────────
        await _log_stage(db, session_id, "detection", "started")
        from app.detection.isolation_forest import IsolationForestDetector
        from app.detection.zscore import ZScoreDetector
        from app.detection.hysteresis import HysteresisDetector

        if_detector = IsolationForestDetector(contamination=contamination)
        if_results = if_detector.fit_predict(X, feature_names)

        zs_detector = ZScoreDetector(threshold=zscore_threshold)
        zs_results = zs_detector.detect(X, feature_names)

        hy_detector = HysteresisDetector()
        hy_results = hy_detector.detect(df, feature_names)

        # Merge into composite results
        flagged_indices, composite_scores = _merge_detection_results(
            if_results, zs_results, hy_results, len(df)
        )
        await _log_stage(db, session_id, "detection", "complete",
                         f"{len(flagged_indices)} records flagged")
        logger.info(f"[{session_id}] Detection: {len(flagged_indices)} anomalies")

        # ── Stage 4: Explainability ──────────────────────────────────────────
        await _log_stage(db, session_id, "explainability", "started")
        from app.explainability.diffi import DIFFIExplainer
        from app.explainability.shap_explainer import SHAPExplainer
        from app.explainability.explanation_generator import ExplanationGenerator

        diffi_exp = DIFFIExplainer(if_detector.model)
        shap_exp = SHAPExplainer(if_detector.model, X_train=X, feature_names=feature_names)
        exp_gen = ExplanationGenerator(train_stats, feature_names, top_n=top_n)

        # Clear old anomaly records for this session (re-run scenario)
        from sqlalchemy import delete
        await db.execute(
            delete(AnomalyRecord).where(AnomalyRecord.session_id == session_id)
        )
        await db.flush()

        for rank, idx in enumerate(flagged_indices):
            record_vec = X[idx]
            raw_row = df.iloc[idx].to_dict()

            # DIFFI — explain_named maps feature indices to names
            diffi_scores = diffi_exp.explain_named(idx, X, feature_names)

            # SHAP
            shap_vals = shap_exp.explain(record_vec)

            # Build flag_sources list
            flag_sources = []
            if if_results["flags"][idx]:
                flag_sources.append("isolation_forest")
            if zs_results["flags"][idx]:
                flag_sources.append("zscore")
            if hy_results["flags"][idx]:
                flag_sources.append("hysteresis")

            # Plain-language explanation
            explanation = exp_gen.generate(
                record_index=idx,
                record_values=raw_row,
                shap_values=shap_vals,
                diffi_scores=diffi_scores,
                flag_sources=flag_sources,
            )

            top_feats = exp_gen.top_features(shap_vals, diffi_scores)

            db.add(AnomalyRecord(
                session_id=session_id,
                record_index=int(idx),
                source_file=str(raw_row.get("_source_file", "unknown")),
                if_score=float(if_results["scores"][idx]),
                zscore_max=float(zs_results["max_zscores"][idx]),
                hysteresis_flag=bool(hy_results["flags"][idx]),
                composite_score=float(composite_scores[idx]),
                flag_sources=json.dumps(flag_sources),
                zscore_features=json.dumps(zs_results["triggered_features"][idx]),
                top_features=json.dumps(top_feats),
                shap_values=json.dumps({k: float(v) for k, v in shap_vals.items()}),
                diffi_scores=json.dumps({k: float(v) for k, v in diffi_scores.items()}),
                explanation=explanation,
                llm_verdict="not_run",
                raw_record=json.dumps({str(k): str(v) for k, v in raw_row.items()}),
            ))

        await db.flush()
        await _log_stage(db, session_id, "explainability", "complete",
                         f"Explained {len(flagged_indices)} records")

        # ── Update session summary ───────────────────────────────────────────
        await _update_session_status(
            db, session_id, "complete",
            feature_count=len(feature_names),
            anomaly_count=len(flagged_indices),
        )
        await db.commit()

        return {
            "status": "complete",
            "anomaly_count": len(flagged_indices),
            "feature_count": len(feature_names),
        }

    except Exception as exc:
        logger.exception(f"[{session_id}] Pipeline error: {exc}")
        await _log_stage(db, session_id, "pipeline", "error", str(exc))
        await _update_session_status(db, session_id, "error", error_message=str(exc))
        await db.commit()
        raise


def _merge_detection_results(
    if_results: dict,
    zs_results: dict,
    hy_results: dict,
    n_records: int,
) -> tuple[list[int], list[float]]:
    """
    Combine Isolation Forest, z-score, and hysteresis flags into a composite score.
    composite_score = 0.5 * norm_if_score + 0.3 * norm_zscore + 0.2 * hy_flag
    Returns (flagged_indices sorted by composite score desc, composite_scores array).
    """
    import numpy as np

    if_scores = np.array(if_results["scores"])
    zs_max = np.array(zs_results["max_zscores"])
    hy_flags = np.array(hy_results["flags"], dtype=float)

    # Normalise IF scores: more negative = more anomalous → invert and scale to [0,1]
    if if_scores.std() > 0:
        norm_if = (if_scores.max() - if_scores) / (if_scores.max() - if_scores.min() + 1e-9)
    else:
        norm_if = np.zeros(n_records)

    # Normalise z-scores to [0,1]
    if zs_max.max() > 0:
        norm_zs = zs_max / (zs_max.max() + 1e-9)
    else:
        norm_zs = np.zeros(n_records)

    composite = 0.5 * norm_if + 0.3 * norm_zs + 0.2 * hy_flags

    # Flag = any detector raised an alert
    any_flag = (
        np.array(if_results["flags"]) |
        np.array(zs_results["flags"]) |
        np.array(hy_results["flags"])
    )

    flagged = np.where(any_flag)[0].tolist()
    flagged_sorted = sorted(flagged, key=lambda i: composite[i], reverse=True)

    return flagged_sorted, composite.tolist()
