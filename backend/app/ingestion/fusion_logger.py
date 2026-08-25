"""
app/ingestion/fusion_logger.py
================================
FusionLogger — persists conflict resolution decisions to the fusion_log table.
Also provides a helper to retrieve the log for a session.
"""

from __future__ import annotations

import logging
from datetime import datetime

from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select

from app.models.schemas import FusionLog

logger = logging.getLogger(__name__)


class FusionLogger:
    """Write and read fusion resolution records for a session."""

    def __init__(self, session_id: str, db: AsyncSession):
        self.session_id = session_id
        self.db = db

    async def log_resolutions(self, resolutions: list[dict]) -> None:
        """Persist a list of resolution decision dicts to the DB."""
        if not resolutions:
            return
        for res in resolutions:
            self.db.add(FusionLog(
                session_id=self.session_id,
                entity_key=res.get("entity_key", ""),
                field_name=res.get("field_name", ""),
                source_a=res.get("source_a", ""),
                value_a=res.get("value_a", ""),
                source_b=res.get("source_b", ""),
                value_b=res.get("value_b", ""),
                resolved_value=res.get("resolved_value", ""),
                strategy=res.get("strategy", "rule_based"),
                created_at=datetime.utcnow(),
            ))
        await self.db.flush()
        logger.info(f"[{self.session_id}] Logged {len(resolutions)} fusion resolutions")

    async def get_log(self) -> list[FusionLog]:
        """Retrieve all fusion log entries for this session."""
        result = await self.db.execute(
            select(FusionLog)
            .where(FusionLog.session_id == self.session_id)
            .order_by(FusionLog.id)
        )
        return result.scalars().all()
