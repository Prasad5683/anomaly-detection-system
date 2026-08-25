# Implementation Tasks — Anomaly Detection System

**Team:** Group G30, Final-Year B.Tech CSE, DYPCET Kolhapur  
**Version:** 1.0 | **Date:** August 2026

---

## Module 1 — Sample Datasets

- [x] **T1.1** Create `datasets/generate_datasets.py` script that produces all three CSVs deterministically (seeded with `random_state=42`)
- [x] **T1.2** Generate `datasets/sample_census.csv` (~500 rows, 5 injected anomalies, `is_anomaly` column)
- [x] **T1.3** Generate `datasets/sample_mgnrega.csv` (~600 rows, 6 injected anomalies including 2 duplicate job_card_id rows for fusion testing)
- [x] **T1.4** Generate `datasets/sample_election.csv` (~400 rows, 5 injected anomalies)
- [x] **T1.5** Create `datasets/anomaly_manifest.md` documenting every injected anomaly with row index, field, injected value, expected flag

---

## Module 2 — Backend Skeleton

- [x] **T2.1** Create `backend/app/main.py` — FastAPI app instantiation, CORS, lifespan startup
- [x] **T2.2** Create `backend/app/models/database.py` — SQLAlchemy engine, Base, session factory (SQLite)
- [x] **T2.3** Create `backend/app/models/schemas.py` — SQLAlchemy ORM models: Session, FusionLog, AnomalyRecord, PipelineLog
- [x] **T2.4** Create `backend/app/core/config.py` — Pydantic Settings: DB_URL, LLM_PROVIDER, API_KEY env vars, default thresholds
- [x] **T2.5** Create `backend/requirements.txt` — all pinned dependencies
- [x] **T2.6** Create `backend/Dockerfile`
- [x] **T2.7** Verify: `uvicorn app.main:app --reload` starts without errors and `/docs` loads

---

## Module 3 — Ingestion & Fusion

- [x] **T3.1** Create `backend/app/ingestion/validator.py` — `IngestValidator` class: checks non-empty, parseable, has numeric cols, column missing-value thresholds
- [x] **T3.2** Create `backend/app/ingestion/conflict_detector.py` — `ConflictDetector`: finds rows sharing entity_key with differing field values across DataFrames
- [x] **T3.3** Create `backend/app/ingestion/conflict_resolver.py` — `ConflictResolver`: rule-based (median/majority) and LLM-assisted resolution
- [x] **T3.4** Create `backend/app/ingestion/fusion_logger.py` — `FusionLogger`: writes resolution decisions to `fusion_log` table
- [x] **T3.5** Create `backend/app/api/routes_sessions.py` — `POST /api/sessions/upload` endpoint; saves files, creates session row, runs ingestion, returns session_id
- [x] **T3.6** Write `backend/tests/test_ingestion.py` — tests: valid upload, empty file, no numeric cols, missing value threshold, conflict detection, conflict resolution
- [x] **T3.7** Verify: upload `sample_mgnrega.csv` (has duplicate job_card_ids), confirm fusion log entries created

---

## Module 4 — Feature Engineering

- [x] **T4.1** Create `backend/app/features/domain_features.py` — `build_census_features()`, `build_mgnrega_features()`, `build_election_features()`, `build_generic_features()` functions
- [x] **T4.2** Create `backend/app/features/engineer.py` — `FeatureEngineer` class: detects dataset type, calls appropriate domain function, drops constants, encodes, scales
- [x] **T4.3** Add `GET /api/sessions/{session_id}/features/summary` endpoint to `routes_pipeline.py`
- [x] **T4.4** Write `backend/tests/test_features.py` — tests: feature output shape, no constant columns, scaling range, categorical encoding
- [x] **T4.5** Verify: run feature engineering on all three sample CSVs; print feature table summary and confirm expected engineered columns exist

---

## Module 5 — Anomaly Detection

- [x] **T5.1** Create `backend/app/detection/isolation_forest.py` — `IsolationForestDetector`: fit, score, flag; returns per-record `if_score` and `if_flag`
- [x] **T5.2** Create `backend/app/detection/zscore.py` — `ZScoreDetector`: per-feature z-score, flag if any exceeds threshold; returns `zscore_max`, `zscore_flag`, `zscore_features`
- [x] **T5.3** Create `backend/app/detection/hysteresis.py` — `HysteresisDetector`: time-sorted group-wise deviation with high/low thresholds; returns `hysteresis_flag`, `hysteresis_field`
- [x] **T5.4** Update `backend/app/core/pipeline.py` — `run_detection()` merges all three detectors into unified `composite_score`, ranks records
- [x] **T5.5** Add `POST /api/sessions/{session_id}/run` and `POST /api/sessions/{session_id}/configure` endpoints
- [x] **T5.6** Write `backend/tests/test_detection.py` — tests: injected anomaly rows are flagged, contamination param changes output count, hysteresis fires on spike, z-score flags impossible value
- [x] **T5.7** Verify: run detection on all three sample CSVs; confirm at least 80% of known injected anomalies are flagged

---

## Module 6 — Explainability

- [x] **T6.1** Create `backend/app/explainability/diffi.py` — `DIFFIExplainer`: custom tree-path traversal; returns per-feature importance dict
- [x] **T6.2** Create `backend/app/explainability/shap_explainer.py` — `SHAPExplainer`: wraps `shap.TreeExplainer` on the fitted IF model; returns shap_values per record
- [x] **T6.3** Create `backend/app/explainability/explanation_generator.py` — `ExplanationGenerator`: generates plain-language sentence per top feature using actual z-score and direction relative to mean
- [x] **T6.4** Wire explainability into `pipeline.py` — run for each flagged record; persist `shap_values`, `diffi_scores`, `explanation` to `anomaly_records` table
- [x] **T6.5** Add `GET /api/sessions/{session_id}/anomalies/{record_id}` endpoint returning full explanation
- [x] **T6.6** Write `backend/tests/test_explainability.py` — tests: explanation references actual feature names, DIFFI scores sum to ~1.0, explanation is different for different records
- [x] **T6.7** Verify: for a known injected anomaly, confirm explanation names the correct anomalous field

---

## Module 7 — Dashboard Backend API

- [x] **T7.1** Create `backend/app/api/routes_results.py` — `GET /api/sessions/{session_id}/anomalies` with pagination, sort, filter query params
- [x] **T7.2** Add `GET /api/sessions/{session_id}/summary` returning dataset summary stats
- [x] **T7.3** Add `GET /api/sessions/{session_id}/evaluation` — computes precision/recall/F1/AUC if `is_anomaly` column present
- [x] **T7.4** Create `backend/app/api/routes_export.py` — `GET /api/sessions/{session_id}/export/csv` and `/export/pdf`
- [x] **T7.5** Add `GET /api/sessions/{session_id}/status` — returns pipeline stage progress from `pipeline_log`
- [x] **T7.6** Write `backend/tests/test_api.py` — integration tests for all major endpoints using `httpx` test client
- [x] **T7.7** Verify: complete end-to-end backend API run — upload → run → get anomalies → get explanation → export CSV

---

## Module 8 — React Frontend

- [x] **T8.1** Scaffold Vite + React project in `frontend/`; install Recharts, React Router, Axios
- [x] **T8.2** Create `frontend/src/api/client.js` — Axios instance with base URL, error interceptor
- [x] **T8.3** Build `UploadPage.jsx` — drag-and-drop multi-file uploader, dataset type selector, validation error display, "Run Analysis" button
- [x] **T8.4** Build `DashboardPage.jsx` — summary panel, evaluation panel, config panel, disclaimer banner
- [x] **T8.5** Build `ResultsPage.jsx` — sortable/filterable AnomalyTable, Export buttons
- [x] **T8.6** Build `ExplanationDrawer.jsx` — raw record fields, ShapChart, DiffiChart, plain-language explanation, LLM validation card
- [x] **T8.7** Build `ShapChart.jsx` and `DiffiChart.jsx` using Recharts BarChart
- [x] **T8.8** Build `DisclaimerBanner.jsx` — persistent "review leads, not verdicts" message
- [x] **T8.9** Build `Tooltip.jsx` — accessible tooltips explaining "anomaly score", "SHAP value", "DIFFI importance"
- [x] **T8.10** Wire all pages to real backend API via `client.js`; no mock data in UI
- [x] **T8.11** Verify: complete browser walkthrough — upload CSV → see dashboard → view anomaly table → click record → see explanation

---

## Module 9 — LLM Validation

- [x] **T9.1** Create `backend/app/validation/llm_agent.py` — `LLMValidationAgent` using LangChain: 2-step chain (ContextAssembler → VerdictExtractor)
- [x] **T9.2** Create `backend/app/validation/mock_validator.py` — `MockValidator` that returns labeled mock verdict when no API key is configured
- [x] **T9.3** Add `POST /api/sessions/{session_id}/anomalies/{record_id}/validate` endpoint
- [x] **T9.4** Implement graceful fallback: APIKeyMissing → mock mode; RateLimit/Timeout → "not_run"; malformed JSON → retry once → "insufficient_context"
- [x] **T9.5** Wire LLM validation status into the frontend `ExplanationDrawer.jsx` (verdict badge + reasoning)
- [x] **T9.6** Verify: with no API key → mock mode returned with clear label; with valid key → real call logged in `pipeline_log`

---

## Module 10 — Testing, Evaluation, Docker, README

- [x] **T10.1** Complete `backend/tests/` suite — ensure all test files pass with `pytest`
- [x] **T10.2** Create `docker-compose.yml` — backend + frontend services, volumes, env file reference
- [x] **T10.3** Create `frontend/Dockerfile`
- [x] **T10.4** Create `README.md` — local setup, Docker setup, env vars, sample dataset instructions, module overview
- [x] **T10.5** Create `docs/api_reference.md` — all endpoints, request/response schemas, example curl commands
- [x] **T10.6** Create `docs/architecture.md` — system diagram (ASCII), module descriptions, design decisions
- [x] **T10.7** Create `datasets/anomaly_manifest.md` — document every injected anomaly for demo/viva
- [x] **T10.8** Final end-to-end verification: `docker-compose up` → upload all 3 sample CSVs → run pipeline → view results → export PDF
