# Design — Intelligent System for Detecting Statistical Anomalies in Public Datasets

**Team:** Group G30, Final-Year B.Tech CSE, DYPCET Kolhapur  
**Version:** 1.0 | **Date:** August 2026

---

## 1. System Architecture Overview

```
┌──────────────────────────────────────────────────────────────────┐
│                        React Frontend (Vite)                     │
│  ┌──────────┐  ┌──────────┐  ┌─────────────┐  ┌─────────────┐  │
│  │  Upload  │  │Dashboard │  │   Results   │  │ Explanation │  │
│  │   Page   │  │  Page    │  │    Page     │  │    Panel    │  │
│  └────┬─────┘  └────┬─────┘  └──────┬──────┘  └──────┬──────┘  │
│       └─────────────┴────────────────┴─────────────────┘        │
│                        Axios HTTP Client                         │
└─────────────────────────────┬────────────────────────────────────┘
                              │ REST API (HTTP/JSON)
┌─────────────────────────────▼────────────────────────────────────┐
│                     FastAPI Backend (Python 3.11)                │
│                                                                  │
│  ┌───────────┐  ┌──────────────┐  ┌────────────────────────┐   │
│  │  /ingest  │  │ /features    │  │ /detect                │   │
│  │  /upload  │  │ /summary     │  │ /configure             │   │
│  └─────┬─────┘  └──────┬───────┘  └───────────┬────────────┘   │
│        │               │                       │                │
│  ┌─────▼───────────────▼───────────────────────▼────────────┐  │
│  │              Pipeline Orchestrator (session-based)        │  │
│  └────────────────────────────────────────────────────────────┘  │
│                                                                  │
│  ┌──────────┐  ┌──────────┐  ┌──────────┐  ┌──────────────┐   │
│  │Ingestion │  │ Feature  │  │Anomaly   │  │Explainability│   │
│  │& Fusion  │  │Engineer  │  │Detection │  │  Module      │   │
│  └──────────┘  └──────────┘  └──────────┘  └──────────────┘   │
│                                                                  │
│  ┌──────────────────────────┐  ┌──────────────────────────────┐ │
│  │   LLM Validation Agent   │  │     SQLite (SQLAlchemy)      │ │
│  │   (LangChain + Claude    │  │  sessions / results / logs   │ │
│  │    or OpenAI, fallback)  │  │                              │ │
│  └──────────────────────────┘  └──────────────────────────────┘ │
└──────────────────────────────────────────────────────────────────┘
```

The system follows a **stateful session model**: when a user uploads files, the backend creates a `session_id` (UUID). All subsequent operations (feature engineering, detection, explanation, LLM validation) reference that session ID. Results are persisted in SQLite so the frontend can reload without re-running the pipeline.

---

## 2. Module Designs

### 2.1 Data Ingestion & Fusion (`backend/app/ingestion/`)

**Responsibilities:**
- Accept one or more CSV files via multipart upload
- Validate each file (non-empty, parseable, has numeric columns)
- Impute or exclude columns with >40% missing values
- Detect conflicting field values when multiple files share entity keys
- Resolve conflicts and log every decision

**Key classes:**

```
IngestValidator       — validates a single DataFrame on load
ConflictDetector      — finds rows sharing the same entity_key with differing field values
ConflictResolver      — applies rule-based (most-recent / majority) or LLM-assisted resolution
FusionLogger          — writes resolution decisions to the session log table
```

**Conflict resolution strategy:**
- Rule-based (default): For numeric fields, take the median; for string fields, take the most-frequent value. If tied, take the value from the file listed first (user-controlled priority).
- LLM-assisted (optional): Pass conflicting values to the LLM validation agent with a "resolve" prompt; use its suggestion if confidence > threshold, otherwise fall back to rule-based.

**Entity key detection:**
- MGNREGA: `job_card_id`
- Census: `district_id` + `year`
- Election: `constituency_id` + `election_year`
- Generic: user can specify or system infers by finding columns with near-unique values

### 2.2 Feature Engineering (`backend/app/features/`)

**Responsibilities:**
- Build aggregate features per region/time/scheme from the fused DataFrame
- Encode categoricals, scale numerics
- Drop constant columns, log dropped columns

**Feature construction per dataset type:**

| Dataset | Engineered Features |
|---------|-------------------|
| MGNREGA | `wage_deviation_from_district_mean`, `wage_total_consistency_flag`, `days_worked_z`, `attendance_ratio_deviation`, `monthly_wage_trend` |
| Census | `sex_ratio_deviation`, `literacy_deviation`, `pop_growth_rate`, `urban_rural_consistency_flag`, `household_density` |
| Election | `turnout_consistency_flag`, `votes_per_booth`, `turnout_deviation_from_state_mean`, `yoy_vote_change_pct` |

**Pipeline:**
```
raw DataFrame
  → drop constant columns (log each)
  → impute remaining missing values (median for numeric, mode for categorical)
  → construct domain-specific aggregate features
  → LabelEncode categoricals
  → StandardScaler on all numerics
  → output: X (feature matrix), feature_names, scaler (saved for inverse-transform)
```

### 2.3 Anomaly Detection (`backend/app/detection/`)

**Responsibilities:**
- Fit Isolation Forest on feature matrix X
- Run z-score analysis per numeric feature
- Run hysteresis detection on time-series fields
- Merge all flags into a ranked unified result

**Isolation Forest:**
- `contamination` parameter: configurable (default 0.05)
- `n_estimators`: 100
- `random_state`: 42 (reproducibility)
- Output per record: `if_score` (decision function), `if_flag` (boolean)

**Z-Score:**
- Compute z-score for each numeric feature across all records
- Flag record if any feature |z| > threshold (default 3.0)
- Output per record: `zscore_max`, `zscore_flag`, `zscore_features` (list of features that exceeded threshold)

**Hysteresis:**
- For time-ordered fields (identified by column name patterns: `*_count`, `*_votes`, `*_wage`, `*_trend`):
  - Sort records by time dimension
  - Track running mean and std within each group (district/constituency/scheme)
  - `high_threshold` = mean + 2.5*std, `low_threshold` = mean + 1.5*std
  - Flag is set when value > high_threshold, only cleared when value < low_threshold
- Output per record: `hysteresis_flag`, `hysteresis_field`

**Composite score:**
```python
composite_score = (
    0.5 * normalized_if_score +
    0.3 * zscore_normalized +
    0.2 * hysteresis_flag
)
```

Records are ranked descending by `composite_score`.

### 2.4 Explainability (`backend/app/explainability/`)

**Responsibilities:**
- Compute DIFFI feature importance for each flagged record
- Compute SHAP values for each flagged record
- Generate plain-language explanation

**DIFFI (Depth-based Isolation Forest Feature Importance):**
- For each tree in the Isolation Forest, traverse the isolation path for the target record
- At each split node, record which feature was used and the depth of the split
- Aggregate across all trees: `importance[feature] = mean(1 / depth_of_splits_using_feature)`
- Normalize to sum to 1.0
- Implementation: custom Python (no external DIFFI package required; the algorithm is straightforward to implement from the original paper)

**SHAP:**
- Use `shap.TreeExplainer` with the fitted `IsolationForest` model
- Compute `shap_values` for the flagged record
- `shap_values[i]` = contribution of feature i to the anomaly score relative to model baseline
- For Isolation Forest, SHAP values are in the isolation score space

**Plain-language explanation generator:**
```python
def generate_explanation(record, shap_values, diffi_scores, feature_names, X_train_stats):
    top_features = get_top_n_features(shap_values, diffi_scores, n=3)
    sentences = []
    for feat in top_features:
        val = record[feat]
        mean = X_train_stats[feat]['mean']
        std  = X_train_stats[feat]['std']
        direction = "above" if val > mean else "below"
        z = abs((val - mean) / std)
        sentences.append(
            f"'{feat}' is {val:.2f}, which is {z:.1f} standard deviations {direction} "
            f"the dataset average of {mean:.2f}."
        )
    return f"Record was flagged mainly because: " + " ".join(sentences)
```

No templating — every sentence is constructed from actual computed values for that specific record.

### 2.5 LLM Multi-Agent Validation (`backend/app/validation/`)

**Responsibilities:**
- Accept a flagged record + its explanation
- Call LLM API with a structured prompt
- Parse structured JSON verdict
- Handle failures gracefully

**LangChain agent structure (2 steps):**

```
Step 1: ContextAssemblerAgent
  Input:  raw record fields, engineered features, plain-language explanation
  Output: formatted context string passed to LLM prompt

Step 2: VerdictExtractorAgent  
  Input:  LLM response text
  Output: { "verdict": "supports_anomaly"|"plausible_alternative"|"insufficient_context",
            "reasoning": "...",
            "confidence": 0.0–1.0 }
```

**LLM Prompt template:**
```
You are an audit assistant helping government auditors review potentially anomalous records.
You must NOT conclude fraud. Your role is to assess plausibility.

RECORD DATA:
{record_context}

STATISTICAL ANALYSIS:
{explanation}

Based on the above, respond ONLY with valid JSON:
{
  "verdict": "<supports_anomaly|plausible_alternative|insufficient_context>",
  "reasoning": "<one to three sentences>",
  "confidence": <0.0 to 1.0>
}
```

**Fallback behavior:**
- `APIKeyMissingError` → mock mode: return `{"verdict": "mock_mode", "reasoning": "No API key configured.", "confidence": 0.0}`
- `RateLimitError` / `TimeoutError` → `{"verdict": "not_run", "reasoning": "LLM API unavailable.", "confidence": 0.0}`
- Malformed JSON from LLM → retry once with stricter prompt; if still malformed → `"insufficient_context"`

### 2.6 Dashboard API (`backend/app/api/`)

All endpoints are REST/JSON. FastAPI auto-generates OpenAPI docs at `/docs`.

**Sessions:**
- `POST /api/sessions/upload` — upload files, create session, run ingestion
- `GET /api/sessions/{session_id}` — get session metadata and status
- `GET /api/sessions/{session_id}/summary` — dataset summary stats

**Pipeline:**
- `POST /api/sessions/{session_id}/run` — run full pipeline (features → detect → explain)
- `POST /api/sessions/{session_id}/configure` — update params and re-run detection only
- `GET /api/sessions/{session_id}/status` — pipeline stage progress

**Results:**
- `GET /api/sessions/{session_id}/anomalies` — paginated, sortable/filterable list of flagged records
- `GET /api/sessions/{session_id}/anomalies/{record_id}` — full detail for one flagged record
- `POST /api/sessions/{session_id}/anomalies/{record_id}/validate` — trigger LLM validation for one record

**Export:**
- `GET /api/sessions/{session_id}/export/csv` — download flagged results CSV
- `GET /api/sessions/{session_id}/export/pdf` — download PDF audit report

**Evaluation:**
- `GET /api/sessions/{session_id}/evaluation` — precision/recall/F1/AUC if ground truth present

---

## 3. Database Schema (SQLite / SQLAlchemy)

```sql
-- One row per user upload session
CREATE TABLE sessions (
    id          TEXT PRIMARY KEY,       -- UUID
    created_at  TIMESTAMP,
    status      TEXT,                   -- pending / running / complete / error
    file_names  TEXT,                   -- JSON array of uploaded filenames
    record_count INTEGER,
    feature_count INTEGER,
    anomaly_count INTEGER,
    config      TEXT                    -- JSON: contamination, zscore_threshold, top_n_features
);

-- One row per fusion conflict resolved
CREATE TABLE fusion_log (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id  TEXT REFERENCES sessions(id),
    entity_key  TEXT,
    field_name  TEXT,
    source_a    TEXT,
    value_a     TEXT,
    source_b    TEXT,
    value_b     TEXT,
    resolved_value TEXT,
    strategy    TEXT                    -- rule_based / llm_assisted
);

-- One row per flagged record
CREATE TABLE anomaly_records (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id      TEXT REFERENCES sessions(id),
    record_index    INTEGER,
    source_file     TEXT,
    if_score        REAL,
    zscore_max      REAL,
    hysteresis_flag INTEGER,
    composite_score REAL,
    flag_sources    TEXT,               -- JSON array: ["isolation_forest", "zscore"]
    top_features    TEXT,               -- JSON array of top-3 feature names
    explanation     TEXT,               -- plain-language string
    shap_values     TEXT,               -- JSON object: {feature: shap_value}
    diffi_scores    TEXT,               -- JSON object: {feature: diffi_score}
    llm_verdict     TEXT,               -- supports_anomaly / plausible_alternative / etc.
    llm_reasoning   TEXT,
    llm_confidence  REAL,
    raw_record      TEXT                -- JSON of original field values
);

-- Pipeline stage progress log
CREATE TABLE pipeline_log (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id  TEXT REFERENCES sessions(id),
    stage       TEXT,
    status      TEXT,
    message     TEXT,
    timestamp   TIMESTAMP
);
```

---

## 4. Frontend Page Designs

### 4.1 Upload Page (`/`)
- Drag-and-drop or click-to-upload area (accepts multiple CSV files)
- Dataset type selector (Census / MGNREGA / Election / Auto-detect)
- Validation error display (per-file)
- "Run Analysis" button → navigates to Dashboard with `session_id`

### 4.2 Dashboard Page (`/dashboard/:sessionId`)
- **Summary Panel:** record count, feature count, missing values, anomaly count/%, run time
- **Evaluation Panel:** precision/recall/F1/AUC (shown only when ground truth present, otherwise: "No ground truth labels — supervised metrics not applicable")
- **Configuration Panel:** contamination slider, z-score threshold input, top-N features selector, LLM validation toggle
- **Disclaimer banner:** "All outputs are review leads for human auditors. This system does not produce fraud verdicts."

### 4.3 Results Page (`/dashboard/:sessionId/results`)
- Sortable/filterable table: Record ID | Source | Score | Detectors | Top Features | LLM Status
- Clicking a row opens the Explanation Panel
- Export buttons: CSV / PDF

### 4.4 Explanation Panel (right-side drawer or modal)
- Record field values (raw)
- SHAP feature importance bar chart (Recharts)
- DIFFI feature importance bar chart (Recharts)
- Plain-language explanation paragraph
- LLM Validation card: verdict badge + reasoning text

---

## 5. Folder Structure

```
anomaly-detection-system/
├── backend/
│   ├── app/
│   │   ├── api/
│   │   │   ├── __init__.py
│   │   │   ├── routes_sessions.py
│   │   │   ├── routes_pipeline.py
│   │   │   ├── routes_results.py
│   │   │   └── routes_export.py
│   │   ├── ingestion/
│   │   │   ├── __init__.py
│   │   │   ├── validator.py
│   │   │   ├── conflict_detector.py
│   │   │   ├── conflict_resolver.py
│   │   │   └── fusion_logger.py
│   │   ├── features/
│   │   │   ├── __init__.py
│   │   │   ├── engineer.py
│   │   │   └── domain_features.py
│   │   ├── detection/
│   │   │   ├── __init__.py
│   │   │   ├── isolation_forest.py
│   │   │   ├── zscore.py
│   │   │   └── hysteresis.py
│   │   ├── explainability/
│   │   │   ├── __init__.py
│   │   │   ├── diffi.py
│   │   │   ├── shap_explainer.py
│   │   │   └── explanation_generator.py
│   │   ├── validation/
│   │   │   ├── __init__.py
│   │   │   ├── llm_agent.py
│   │   │   └── mock_validator.py
│   │   ├── models/
│   │   │   ├── __init__.py
│   │   │   ├── database.py
│   │   │   └── schemas.py
│   │   ├── core/
│   │   │   ├── config.py
│   │   │   └── pipeline.py
│   │   └── main.py
│   ├── tests/
│   │   ├── test_ingestion.py
│   │   ├── test_features.py
│   │   ├── test_detection.py
│   │   ├── test_explainability.py
│   │   └── test_api.py
│   ├── requirements.txt
│   └── Dockerfile
├── frontend/
│   ├── src/
│   │   ├── pages/
│   │   │   ├── UploadPage.jsx
│   │   │   ├── DashboardPage.jsx
│   │   │   ├── ResultsPage.jsx
│   │   │   └── NotFound.jsx
│   │   ├── components/
│   │   │   ├── FileUploader.jsx
│   │   │   ├── SummaryPanel.jsx
│   │   │   ├── ConfigPanel.jsx
│   │   │   ├── AnomalyTable.jsx
│   │   │   ├── ExplanationDrawer.jsx
│   │   │   ├── ShapChart.jsx
│   │   │   ├── DiffiChart.jsx
│   │   │   ├── EvaluationPanel.jsx
│   │   │   ├── DisclaimerBanner.jsx
│   │   │   └── Tooltip.jsx
│   │   ├── api/
│   │   │   └── client.js
│   │   ├── App.jsx
│   │   └── main.jsx
│   ├── index.html
│   ├── package.json
│   └── vite.config.js
├── datasets/
│   ├── sample_census.csv
│   ├── sample_mgnrega.csv
│   ├── sample_election.csv
│   └── anomaly_manifest.md
├── docs/
│   ├── architecture.md
│   └── api_reference.md
├── docker-compose.yml
└── README.md
```

---

## 6. Key Design Decisions & Viva Justifications

| Decision | Justification |
|----------|--------------|
| Isolation Forest over LOF/DBSCAN | Works without distance metrics; efficient on high-dimensional tabular data; contamination param is intuitive for auditors |
| DIFFI over pure SHAP for IF | DIFFI is specifically designed for Isolation Forest's path-based anomaly score; SHAP TreeExplainer also works on IF but DIFFI gives depth-based intuition that maps directly to why IF isolated the record |
| Z-score + hysteresis as complements | IF may miss sustained gradual drift; z-score catches statistical extremes; hysteresis prevents false alarm storms on borderline records that oscillate around the threshold |
| LangChain over raw API calls | Provides a clean chain abstraction with retry/fallback logic; the 2-step chain is demonstrable as "multi-agent" in the viva without overengineering |
| SQLite for demo | Zero-config, file-based, perfect for single-node academic demo; PostgreSQL is documented as the production upgrade path |
| Session-based stateful API | Allows frontend to reload/refresh without re-running the pipeline; supports incremental re-configuration |
| React + Recharts over Streamlit | Better UI/UX for auditors; more portfolio-worthy; Recharts charts integrate natively with React state for interactive filtering |
