"""
api/routes_export.py
=====================
GET /api/sessions/{id}/export/csv  — download flagged results as CSV
GET /api/sessions/{id}/export/pdf  — download PDF audit report
"""

from __future__ import annotations

import io
import json
import logging
from datetime import datetime
from pathlib import Path

import pandas as pd
from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import StreamingResponse
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.database import get_db
from app.models.schemas import AnalysisSession, AnomalyRecord

logger = logging.getLogger(__name__)
router = APIRouter()


# ── GET /export/csv ────────────────────────────────────────────────────────────

@router.get("/{session_id}/export/csv", summary="Export flagged anomalies as CSV")
async def export_csv(session_id: str, db: AsyncSession = Depends(get_db)):
    """
    Returns a downloadable CSV of all flagged records for this session,
    including composite score, flag sources, top features, and explanation.
    """
    await _get_session_or_404(session_id, db)

    result = await db.execute(
        select(AnomalyRecord)
        .where(AnomalyRecord.session_id == session_id)
        .order_by(AnomalyRecord.composite_score.desc())
    )
    records = result.scalars().all()

    if not records:
        raise HTTPException(status_code=404, detail="No anomaly records found. Run the pipeline first.")

    rows = []
    for r in records:
        raw = json.loads(r.raw_record or "{}")
        row = {
            "anomaly_id": r.id,
            "record_index": r.record_index,
            "source_file": r.source_file,
            "composite_score": round(r.composite_score, 4),
            "if_score": round(r.if_score, 4),
            "zscore_max": round(r.zscore_max, 4),
            "hysteresis_flag": r.hysteresis_flag,
            "flag_sources": ", ".join(json.loads(r.flag_sources or "[]")),
            "top_features": ", ".join(json.loads(r.top_features or "[]")),
            "llm_verdict": r.llm_verdict or "not_run",
            "explanation": r.explanation or "",
            **{f"raw_{k}": v for k, v in raw.items() if not k.startswith("_")},
        }
        rows.append(row)

    df = pd.DataFrame(rows)
    buf = io.StringIO()
    df.to_csv(buf, index=False)
    buf.seek(0)

    filename = f"anomaly_report_{session_id[:8]}_{datetime.utcnow().strftime('%Y%m%d_%H%M%S')}.csv"
    return StreamingResponse(
        io.BytesIO(buf.getvalue().encode("utf-8")),
        media_type="text/csv",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


# ── GET /export/pdf ────────────────────────────────────────────────────────────

@router.get("/{session_id}/export/pdf", summary="Export flagged anomalies as PDF report")
async def export_pdf(session_id: str, db: AsyncSession = Depends(get_db)):
    """
    Returns a downloadable PDF audit report containing:
    - Session summary
    - Disclaimer banner
    - Table of flagged records
    - Per-record explanation text (top 20 records)
    """
    try:
        from reportlab.lib import colors
        from reportlab.lib.pagesizes import A4
        from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
        from reportlab.lib.units import cm
        from reportlab.platypus import (
            SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak
        )
    except ImportError:
        raise HTTPException(
            status_code=500,
            detail="reportlab is not installed. Install it with: pip install reportlab"
        )

    session = await _get_session_or_404(session_id, db)

    result = await db.execute(
        select(AnomalyRecord)
        .where(AnomalyRecord.session_id == session_id)
        .order_by(AnomalyRecord.composite_score.desc())
    )
    records = result.scalars().all()

    if not records:
        raise HTTPException(status_code=404, detail="No anomaly records found. Run the pipeline first.")

    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4, rightMargin=2*cm, leftMargin=2*cm,
                             topMargin=2*cm, bottomMargin=2*cm)
    styles = getSampleStyleSheet()
    story = []

    # ── Title ────────────────────────────────────────────────────────────────
    story.append(Paragraph(
        "Anomaly Detection System — Audit Report",
        styles["Title"]
    ))
    story.append(Spacer(1, 0.3*cm))

    # ── Disclaimer banner ────────────────────────────────────────────────────
    disclaimer_style = ParagraphStyle(
        "Disclaimer",
        parent=styles["Normal"],
        backColor=colors.lightyellow,
        borderPad=4,
        borderWidth=1,
        borderColor=colors.orange,
        textColor=colors.darkred,
        fontSize=9,
    )
    story.append(Paragraph(
        "<b>IMPORTANT:</b> All outputs in this report are statistical review leads "
        "for human auditors. This system does not produce fraud verdicts or confirm "
        "any wrongdoing. All findings must be independently reviewed.",
        disclaimer_style,
    ))
    story.append(Spacer(1, 0.4*cm))

    # ── Session summary ───────────────────────────────────────────────────────
    story.append(Paragraph("Session Summary", styles["Heading2"]))
    summary_data = [
        ["Session ID", session_id],
        ["Dataset Type", session.dataset_type or "N/A"],
        ["Total Records", str(session.record_count)],
        ["Anomalies Detected", str(session.anomaly_count)],
        ["Report Generated", datetime.utcnow().strftime("%Y-%m-%d %H:%M UTC")],
        ["Status", session.status],
    ]
    summary_table = Table(summary_data, colWidths=[5*cm, 12*cm])
    summary_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (0, -1), colors.lightgrey),
        ("FONTNAME", (0, 0), (-1, -1), "Helvetica"),
        ("FONTSIZE", (0, 0), (-1, -1), 9),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
        ("TOPPADDING", (0, 0), (-1, -1), 3),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
    ]))
    story.append(summary_table)
    story.append(Spacer(1, 0.4*cm))

    # ── Anomaly table ─────────────────────────────────────────────────────────
    story.append(Paragraph("Flagged Records (sorted by severity)", styles["Heading2"]))
    table_headers = ["#", "Rec Idx", "Score", "Detectors", "Top Features", "LLM Verdict"]
    table_data = [table_headers]

    for i, r in enumerate(records[:50], 1):  # max 50 rows in table
        flag_sources = ", ".join(json.loads(r.flag_sources or "[]"))
        top_feats = ", ".join(json.loads(r.top_features or "[]")[:2])
        table_data.append([
            str(i),
            str(r.record_index),
            f"{r.composite_score:.4f}",
            flag_sources[:25],
            top_feats[:30],
            r.llm_verdict or "not_run",
        ])

    anomaly_table = Table(
        table_data,
        colWidths=[0.8*cm, 1.5*cm, 1.8*cm, 3.5*cm, 5.5*cm, 2.5*cm]
    )
    anomaly_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.darkblue),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 7.5),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.lightblue]),
        ("GRID", (0, 0), (-1, -1), 0.3, colors.grey),
        ("TOPPADDING", (0, 0), (-1, -1), 2),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 2),
        ("ALIGN", (2, 1), (2, -1), "RIGHT"),
    ]))
    story.append(anomaly_table)
    story.append(PageBreak())

    # ── Per-record explanations (top 20) ──────────────────────────────────────
    story.append(Paragraph("Detailed Explanations (Top 20 Records)", styles["Heading2"]))
    story.append(Paragraph(
        "Each explanation below is generated from the actual statistical "
        "attribution values computed for that specific record.",
        styles["Normal"],
    ))
    story.append(Spacer(1, 0.3*cm))

    for i, r in enumerate(records[:20], 1):
        story.append(Paragraph(
            f"Record #{i} — Row {r.record_index} | Score: {r.composite_score:.4f} | "
            f"Detectors: {', '.join(json.loads(r.flag_sources or '[]'))}",
            styles["Heading3"],
        ))
        story.append(Paragraph(
            r.explanation or "Explanation not available.",
            styles["Normal"],
        ))
        if r.llm_verdict and r.llm_verdict not in ("not_run",):
            story.append(Paragraph(
                f"<b>LLM Assessment:</b> {r.llm_verdict.replace('_', ' ').title()} — "
                f"{r.llm_reasoning or ''}",
                styles["Normal"],
            ))
        story.append(Spacer(1, 0.2*cm))

    doc.build(story)
    buf.seek(0)

    filename = f"anomaly_report_{session_id[:8]}_{datetime.utcnow().strftime('%Y%m%d_%H%M%S')}.pdf"
    return StreamingResponse(
        buf,
        media_type="application/pdf",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


# ── Helper ─────────────────────────────────────────────────────────────────────

async def _get_session_or_404(session_id: str, db: AsyncSession) -> AnalysisSession:
    result = await db.execute(
        select(AnalysisSession).where(AnalysisSession.id == session_id)
    )
    s = result.scalar_one_or_none()
    if s is None:
        raise HTTPException(status_code=404, detail=f"Session '{session_id}' not found.")
    return s
