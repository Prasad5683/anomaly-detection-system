# Architecture — Anomaly Detection System

**Team:** Group G30, DYPCET Kolhapur  
This document describes the code as implemented, not a future design.

## Pipeline

```
Sample CSVs (Census / MGNREGA / Election)
        │
        ▼
[1] Ingestion & fusion     validator, conflict detector/resolver, fusion_log
        │
        ▼
[2] Feature engineering    domain aggregates + encode/scale
        │
        ▼
[3] Anomaly detection      Isolation Forest + z-score + hysteresis
        │
        ▼
[4] Explainability         DIFFI + SHAP-style attribution → sentence
        │
        ▼
[5] LLM validation         optional, per record (OpenAI/Anthropic or labelled mock)
        │
        ▼
[6] Dashboard              React + Recharts; CSV/PDF export
```

## Runtime

- **API:** FastAPI (`backend/app/main.py`)
- **DB:** SQLite via SQLAlchemy async (`aiosqlite`). PostgreSQL is the production swap: change `DATABASE_URL`.
- **Session store:** fused frame saved as parquet under `uploads/`; scores and explanations in `anomaly_records`.
- **Frontend:** Vite + React, Axios client in `frontend/src/api/client.js`. No hardcoded anomaly scores in the UI.

## Design choices (viva)

| Choice | Why |
|---|---|
| Synthetic CSVs | Government APIs are not stable student-accessible contracts; synopsis allows simulated case studies |
| Isolation Forest | Unsupervised, works without labels; contamination is auditor-tunable |
| Z-score + hysteresis | Catch extreme single values and sustained/spike time-like series IF can miss |
| Custom DIFFI | Tree-path isolation depth; no extra compiled dependency |
| SHAP with permutation fallback | `shap` needs a C compiler; fallback is mean-imputation contribution, still per-record |
| LLM last and optional | Fragile/networked; detection must work with `LLM_PROVIDER=mock` |
| SQLite for class | Zero-ops demo; report can still discuss PostgreSQL |
| No fraud labels in outputs | Requirement: ranked review leads only |

## Detector merge

`backend/app/core/pipeline.py` builds a **composite score** from Isolation Forest, max z-score, and hysteresis flags, then ranks rows. Flagged rows get DIFFI/SHAP explanations stored on `AnomalyRecord`.
