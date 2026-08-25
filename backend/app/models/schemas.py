"""
app/models/schemas.py
=====================
SQLAlchemy ORM table definitions.
All JSON columns are stored as TEXT (JSON-serialised) for SQLite compatibility.
"""

import json
from datetime import datetime
from sqlalchemy import (
    Column, Integer, Float, Text, Boolean, DateTime, ForeignKey, String
)
from sqlalchemy.orm import relationship
from app.models.database import Base


def _now():
    return datetime.utcnow()


class AnalysisSession(Base):
    """One row per user upload+analysis session."""
    __tablename__ = "sessions"

    id = Column(String(36), primary_key=True)          # UUID string
    created_at = Column(DateTime, default=_now)
    updated_at = Column(DateTime, default=_now, onupdate=_now)

    # Status: pending | running | complete | error
    status = Column(String(20), default="pending", nullable=False)

    # JSON array of original uploaded filenames
    file_names = Column(Text, default="[]")

    # Dataset type detected/selected: census | mgnrega | election | generic
    dataset_type = Column(String(20), default="generic")

    record_count = Column(Integer, default=0)
    feature_count = Column(Integer, default=0)
    anomaly_count = Column(Integer, default=0)
    missing_value_summary = Column(Text, default="{}")  # JSON {col: pct}

    # JSON: {"contamination": 0.05, "zscore_threshold": 3.0, "top_n_features": 3,
    #        "llm_validation_enabled": false}
    config = Column(Text, default="{}")

    # Path to the fused/processed parquet file stored server-side
    fused_data_path = Column(Text, default="")

    error_message = Column(Text, default="")

    # Relationships
    fusion_logs = relationship("FusionLog", back_populates="session", cascade="all, delete-orphan")
    anomaly_records = relationship("AnomalyRecord", back_populates="session", cascade="all, delete-orphan")
    pipeline_logs = relationship("PipelineLog", back_populates="session", cascade="all, delete-orphan")

    def get_config(self) -> dict:
        return json.loads(self.config or "{}")

    def set_config(self, cfg: dict):
        self.config = json.dumps(cfg)


class FusionLog(Base):
    """One row per conflict resolved during data fusion."""
    __tablename__ = "fusion_log"

    id = Column(Integer, primary_key=True, autoincrement=True)
    session_id = Column(String(36), ForeignKey("sessions.id"), nullable=False)
    entity_key = Column(Text)           # e.g. "JC000100"
    field_name = Column(Text)           # e.g. "beneficiary_name"
    source_a = Column(Text)             # filename A
    value_a = Column(Text)              # value in file A
    source_b = Column(Text)             # filename B
    value_b = Column(Text)              # value in file B
    resolved_value = Column(Text)       # chosen value
    strategy = Column(Text)             # "rule_based" | "llm_assisted"
    created_at = Column(DateTime, default=_now)

    session = relationship("AnalysisSession", back_populates="fusion_logs")


class AnomalyRecord(Base):
    """One row per flagged anomalous record."""
    __tablename__ = "anomaly_records"

    id = Column(Integer, primary_key=True, autoincrement=True)
    session_id = Column(String(36), ForeignKey("sessions.id"), nullable=False)

    record_index = Column(Integer)       # 0-based row index in original dataset
    source_file = Column(Text)           # which CSV this came from

    # Detection scores
    if_score = Column(Float, default=0.0)           # Isolation Forest decision function
    zscore_max = Column(Float, default=0.0)          # maximum z-score across all features
    hysteresis_flag = Column(Boolean, default=False)
    composite_score = Column(Float, default=0.0)     # weighted composite, used for ranking

    # JSON arrays/objects
    flag_sources = Column(Text, default="[]")        # ["isolation_forest", "zscore"]
    zscore_features = Column(Text, default="[]")     # features that exceeded z threshold
    top_features = Column(Text, default="[]")        # top-3 contributing feature names
    shap_values = Column(Text, default="{}")         # {feature: shap_value}
    diffi_scores = Column(Text, default="{}")        # {feature: diffi_score}

    explanation = Column(Text, default="")           # plain-language explanation string

    # LLM validation fields
    llm_verdict = Column(Text, default="not_run")    # supports_anomaly | plausible_alternative | insufficient_context | not_run | mock_mode
    llm_reasoning = Column(Text, default="")
    llm_confidence = Column(Float, default=0.0)

    raw_record = Column(Text, default="{}")          # JSON of original field values

    created_at = Column(DateTime, default=_now)

    session = relationship("AnalysisSession", back_populates="anomaly_records")

    def get_flag_sources(self) -> list:
        return json.loads(self.flag_sources or "[]")

    def get_top_features(self) -> list:
        return json.loads(self.top_features or "[]")

    def get_shap_values(self) -> dict:
        return json.loads(self.shap_values or "{}")

    def get_diffi_scores(self) -> dict:
        return json.loads(self.diffi_scores or "{}")

    def get_raw_record(self) -> dict:
        return json.loads(self.raw_record or "{}")


class PipelineLog(Base):
    """One row per pipeline stage event — used for progress tracking."""
    __tablename__ = "pipeline_log"

    id = Column(Integer, primary_key=True, autoincrement=True)
    session_id = Column(String(36), ForeignKey("sessions.id"), nullable=False)
    stage = Column(Text)                # ingestion | features | detection | explainability | llm_validation
    status = Column(Text)               # started | complete | error
    message = Column(Text, default="")
    created_at = Column(DateTime, default=_now)

    session = relationship("AnalysisSession", back_populates="pipeline_logs")
