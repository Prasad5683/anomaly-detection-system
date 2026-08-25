# Requirements — Intelligent System for Detecting Statistical Anomalies in Public Datasets

**Team:** Group G30, Final-Year B.Tech CSE, DYPCET Kolhapur (5 members)  
**Version:** 1.0 | **Date:** August 2026

---

## 1. Introduction

### 1.1 Purpose
This document captures the complete functional and non-functional requirements for a capstone project that builds an end-to-end anomaly detection pipeline for public-sector datasets. The system ingests multi-source CSV files (Census, MGNREGA, Election), fuses conflicting records, detects statistical anomalies, explains every flag in plain language, optionally validates findings with an LLM, and presents results on an auditor-facing dashboard.

### 1.2 Problem Statement
Government datasets are large, multi-source, and routinely contain:
- Duplicate beneficiary records across schemes
- Implausible wage or attendance entries (MGNREGA)
- Sudden vote-count spikes or demographic inconsistencies (Election/Census)

Manual auditing does not scale. Existing automated tools flag anomalies without explanation, making them unusable for non-technical auditors.

### 1.3 Solution Summary
A six-stage pipeline:
1. **Data Ingestion & Fusion** — validates uploads, resolves cross-source conflicts
2. **Feature Engineering** — constructs region/time/scheme aggregates, encodes and scales
3. **Anomaly Detection** — Isolation Forest + z-score/hysteresis analysis
4. **Explainability** — DIFFI + SHAP-style attribution with plain-language output
5. **LLM Multi-Agent Validation** — contextual plausibility check (real API, graceful fallback)
6. **Dashboard & Human Review** — ranked, explained, exportable anomaly leads

### 1.4 Scope Constraints (Non-Negotiable)
- **No live API scraping.** All data comes from realistic synthetic/sample CSVs that mimic Census, MGNREGA, and Election schemas with documented injected anomalies.
- **Real LLM calls only.** When validation is enabled, the system calls a real LLM API (Anthropic Claude or OpenAI). If no key is configured, a clearly-labeled offline mock returns a structured placeholder — it never silently pretends a real call happened.
- **No fabricated results.** Anomaly scores, SHAP/DIFFI values, and precision/recall numbers must come from actually running the algorithms on the actual uploaded data in the session. No hardcoded demo outputs in the UI.
- **No verdict language.** The system never produces a "fraud confirmed" or "fraud detected" output. Every output is a ranked, explained lead for human review.
- **Tech stack fixed** — see Section 5.
- **Build order fixed** — see Section 7. No module may be skipped or re-ordered.

---

## 2. Stakeholders & Users

| Role | Description | Primary Interaction |
|------|-------------|---------------------|
| Government Auditor | Primary user; needs to triage large datasets quickly | Dashboard, export |
| Policy Researcher | Needs reproducible audit trails and statistical evidence | Pipeline results, report |
| Journalist (data) | Investigates public-interest anomalies | Dashboard, CSV export |
| System Administrator | Deploys and maintains the system | Docker, env config |
| Academic Evaluator | Assesses the project | Demo, viva, report |

---

## 3. Functional Requirements

### 3.1 Data Ingestion & Fusion

**FR-ING-01** WHEN a user uploads a CSV file, THE SYSTEM SHALL validate:
- File is non-empty and parseable as CSV
- At least one numeric column exists
- Column headers are present
If validation fails, the system SHALL reject the file with a specific, human-readable error message identifying the failure reason.

**FR-ING-02** IF a column has more than 40% missing values, THE SYSTEM SHALL flag that column, log the decision, and either exclude it or impute it according to a configurable rule (default: exclude). The threshold shall be configurable.

**FR-ING-03** WHEN multiple CSV files describing the same entities are uploaded together, THE SYSTEM SHALL detect conflicting field values for shared entity keys and resolve them using a documented strategy (rule-based majority/most-recent or LLM-assisted). Every resolution decision SHALL be logged with source, field, conflict value, and chosen value.

**FR-ING-04** IF an uploaded file is empty, has no numeric columns, or is not parseable, THE SYSTEM SHALL reject it and display a specific error. It SHALL NOT partially process the file.

**FR-ING-05** THE SYSTEM SHALL support uploading one or more CSV files per analysis session. Each session produces one fused dataset.

### 3.2 Feature Engineering

**FR-FE-01** THE SYSTEM SHALL construct region-level, time-period-level, and scheme-level aggregate features from the fused dataset, including but not limited to: counts, ratios, wage statistics, attendance statistics, and demographic ratios — as applicable to the dataset type (Census / MGNREGA / Election).

**FR-FE-02** THE SYSTEM SHALL automatically detect numeric versus categorical columns and apply appropriate encoding (label/one-hot for categoricals) and scaling (StandardScaler or MinMaxScaler for numerics) before passing data to the detection module.

**FR-FE-03** THE SYSTEM SHALL detect and exclude constant-value columns (zero variance). It SHALL log which columns were dropped and the reason.

**FR-FE-04** THE SYSTEM SHALL output a summary of the engineered feature table (column names, dtypes, null counts, sample statistics) accessible via the API and visible in the dashboard.

### 3.3 Anomaly Detection

**FR-DET-01** THE SYSTEM SHALL fit an Isolation Forest model on the engineered feature matrix and produce a per-record anomaly score (float, range −1 to 1 where more negative = more anomalous) and a binary flag (anomalous / normal) for each record.

**FR-DET-02** THE SYSTEM SHALL additionally run z-score analysis on numeric columns. Records where any feature exceeds a configurable z-score threshold (default: 3.0) SHALL be flagged.

**FR-DET-03** THE SYSTEM SHALL run hysteresis-based deviation detection on time-series-like fields (e.g., vote counts per district per time period, wage disbursement trends). A hysteresis flag is raised when a value crosses an upper threshold and only cleared once it drops below a lower threshold, preventing noisy repeated flags on borderline values.

**FR-DET-04** THE SYSTEM SHALL allow the user to configure the Isolation Forest contamination parameter (default: 0.05) and the z-score threshold and re-run detection on the already-fused/engineered dataset without re-uploading files.

**FR-DET-05** THE SYSTEM SHALL merge Isolation Forest, z-score, and hysteresis flags into a unified ranked list of anomalous records sorted by composite anomaly severity.

**FR-DET-06** THE SYSTEM SHALL output detection results including: record ID, data source, anomaly score, flag sources (which detector(s) raised the flag), and rank.

### 3.4 Explainability

**FR-EXP-01** WHEN a record is flagged as anomalous, THE SYSTEM SHALL compute DIFFI-based feature importance for that record showing which features most contributed to its isolation path depth.

**FR-EXP-02** THE SYSTEM SHALL compute SHAP-style (TreeSHAP or approximated SHAP) attributions for flagged records, producing a per-feature contribution value relative to the model's baseline output.

**FR-EXP-03** THE SYSTEM SHALL generate a plain-language explanation for each flagged record, naming the top N contributing features (configurable, default: 3) and describing how each deviates from the normal distribution of that feature (e.g., mean ± std context). The explanation SHALL be derived entirely from computed attribution values — no canned templates.

**FR-EXP-04** THE SYSTEM SHALL NEVER present a templated explanation that is not derived from the actual computed attribution values for that specific record.

**FR-EXP-05** THE SYSTEM SHALL expose explanations via API and display them in the dashboard when a record is selected.

### 3.5 LLM Multi-Agent Validation

**FR-LLM-01** WHEN a record is flagged AND LLM validation is enabled by the user, THE SYSTEM SHALL pass the record's raw field values, its engineered features, and its plain-language explanation to an LLM (Anthropic Claude or OpenAI, based on the configured API key).

**FR-LLM-02** The LLM prompt SHALL instruct the model to return a structured JSON verdict with exactly three possible values: `"supports_anomaly"`, `"plausible_alternative"`, or `"insufficient_context"`. The verdict SHALL never include language suggesting confirmed fraud or definitive wrongdoing.

**FR-LLM-03** THE SYSTEM SHALL log the full LLM prompt, response, verdict, and reasoning alongside the record for auditor review.

**FR-LLM-04** IF the LLM API is unavailable (network error, missing key, rate limit), THE SYSTEM SHALL degrade gracefully: mark validation status as `"not_run"` with a reason, and continue displaying the anomaly record without blocking. It SHALL NOT silently return a fake verdict.

**FR-LLM-05** The LLM validation module SHALL be implemented as a LangChain-based agent with at least two steps: (a) context assembly and (b) verdict extraction/parsing, so that the multi-agent structure is demonstrable.

**FR-LLM-06** IF no API key is configured at build/runtime, the module SHALL operate in offline mock mode: returning a clearly labeled `"mock_mode"` verdict with a placeholder reasoning string, and logging a warning that real validation was not performed.

### 3.6 Dashboard & Human Review

**FR-DASH-01** THE SYSTEM SHALL display a dataset summary panel after each pipeline run showing: total record count, feature count, missing value counts/percentages, anomaly count, and anomaly percentage.

**FR-DASH-02** THE SYSTEM SHALL display a sortable and filterable table of flagged records with columns: Record ID, Source, Anomaly Score, Flag Source(s), Top Contributing Features, and LLM Validation Status.

**FR-DASH-03** WHEN an auditor selects a flagged record in the table, THE SYSTEM SHALL display a detail panel showing: full record field values, SHAP/DIFFI feature importance chart (bar chart), plain-language explanation, and the LLM validation note (if run).

**FR-DASH-04** THE SYSTEM SHALL allow exporting flagged results as CSV and as a structured PDF report containing the flagged record table and per-record explanations.

**FR-DASH-05** THE SYSTEM SHALL display a persistent disclaimer in the UI: *"All outputs are review leads for human auditors. This system does not produce fraud verdicts."*

**FR-DASH-06** THE SYSTEM SHALL display a configuration panel allowing the user to adjust contamination threshold, z-score threshold, top-N explanation features, and LLM validation toggle — and re-run without re-uploading.

### 3.7 Evaluation

**FR-EVAL-01** WHERE a dataset includes injected/known ground-truth anomaly labels (a boolean `is_anomaly` column or equivalent), THE SYSTEM SHALL compute precision, recall, F1 score, and ROC-AUC against those labels and display them in the dashboard.

**FR-EVAL-02** WHERE no ground-truth labels exist, THE SYSTEM SHALL clearly state in both the UI and any generated report that supervised evaluation metrics are not applicable, and that review should proceed qualitatively.

**FR-EVAL-03** THE SYSTEM SHALL generate a downloadable evaluation summary for demo/report purposes when ground truth is available.

---

## 4. Non-Functional Requirements

### 4.1 Performance
- **NFR-PERF-01** The pipeline (ingestion through detection) SHALL complete within 60 seconds for a dataset of up to 50,000 records on a standard laptop (i5/i7, 8 GB RAM).
- **NFR-PERF-02** SHAP/DIFFI computation for up to 500 flagged records SHALL complete within 30 seconds.

### 4.2 Reliability
- **NFR-REL-01** If any single pipeline stage fails, THE SYSTEM SHALL return a structured error response identifying the stage and reason. It SHALL NOT crash silently.
- **NFR-REL-02** LLM unavailability SHALL NOT cause the pipeline to fail. See FR-LLM-04.

### 4.3 Usability
- **NFR-USE-01** A non-technical auditor with no ML background SHALL be able to upload a file, run the pipeline, view flagged records and explanations, and export results — with no CLI interaction required.
- **NFR-USE-02** Every ML concept shown in the UI (anomaly score, SHAP value, DIFFI importance) SHALL have an accessible tooltip or side-panel explanation.

### 4.4 Maintainability
- **NFR-MAIN-01** Every module SHALL have a corresponding test file. Unit tests must cover at least: input validation, feature engineering correctness, detection flag logic, and explanation generation.
- **NFR-MAIN-02** All algorithmic choices (Isolation Forest hyperparameters, z-score threshold, DIFFI configuration) SHALL be documented with plain-language justification in the codebase and in the report.

### 4.5 Portability
- **NFR-PORT-01** The entire system SHALL be launchable with `docker-compose up` on any machine with Docker installed, without manual dependency installation.
- **NFR-PORT-02** A local non-Docker development setup SHALL also be supported and documented in the README.

### 4.6 Security
- **NFR-SEC-01** LLM API keys SHALL be read from environment variables only. They SHALL NOT be committed to the repository.
- **NFR-SEC-02** Uploaded files SHALL be validated and sandboxed; arbitrary code execution via malformed CSV SHALL not be possible.

### 4.7 Academic Integrity
- **NFR-ACAD-01** All algorithms run on actual data during the session. No results shall be pre-computed or hardcoded into the frontend or API response fixtures.
- **NFR-ACAD-02** The system SHALL be explainable in a viva. No "magic" black-box wrappers that the team cannot describe step-by-step.

---

## 5. Technology Stack

| Layer | Technology | Notes |
|-------|-----------|-------|
| Backend / ML | Python 3.11+, FastAPI | REST API |
| Data processing | Pandas, NumPy | Core ETL |
| ML | Scikit-learn (Isolation Forest, StandardScaler, LabelEncoder) | |
| Explainability | `shap` library + custom DIFFI implementation | |
| LLM orchestration | LangChain + Anthropic Claude API or OpenAI API | |
| Database | SQLite (dev/demo), PostgreSQL (production option) | SQLAlchemy ORM |
| Frontend | React 18 + Vite + Recharts | |
| Export | `reportlab` (PDF), pandas CSV export | |
| Containerization | Docker + docker-compose | |
| Version control | Git / GitHub | |
| Testing | pytest (backend), Vitest (frontend) | |

**Do not add:** Kubernetes, microservices, GraphQL, mobile apps, Redis, Celery, or any technology not listed above.

---

## 6. Sample Datasets

Three synthetic CSV datasets shall be created, each mimicking the schema of the real-world public dataset it represents:

### 6.1 `sample_census.csv`
Columns: `district_id`, `state`, `year`, `total_population`, `male_population`, `female_population`, `literacy_rate`, `sex_ratio`, `household_count`, `urban_population`, `rural_population`, `is_anomaly`

Injected anomalies:
- Sex ratio value outside plausible range (e.g., 1800 females per 1000 males)
- Literacy rate > 100%
- Urban + Rural population does not sum to total population
- Sudden population drop between consecutive years for a district

### 6.2 `sample_mgnrega.csv`
Columns: `job_card_id`, `district`, `state`, `year`, `month`, `beneficiary_name`, `days_worked`, `wage_per_day`, `total_wage`, `attendance_ratio`, `scheme_code`, `is_anomaly`

Injected anomalies:
- Duplicate job_card_id with conflicting names (fusion test case)
- `total_wage` ≠ `days_worked × wage_per_day`
- `days_worked` > 31 (impossible for a month)
- `wage_per_day` 5× the district average
- `attendance_ratio` > 1.0

### 6.3 `sample_election.csv`
Columns: `constituency_id`, `constituency_name`, `state`, `election_year`, `candidate_name`, `party`, `votes_polled`, `total_registered_voters`, `voter_turnout_pct`, `booth_count`, `is_anomaly`

Injected anomalies:
- `votes_polled` > `total_registered_voters`
- `voter_turnout_pct` inconsistent with `votes_polled / total_registered_voters`
- Sudden vote spike in one constituency between years (hysteresis test case)
- Booth count = 0 with non-zero votes polled

---

## 7. Build Order

Modules shall be built and verified in this exact sequence. No module may be started until the previous one is verified working.

1. **Sample Datasets** — generate all three CSVs with documented injected anomalies
2. **Ingestion & Fusion Module** — upload endpoint, validation, conflict resolution, error handling
3. **Feature Engineering Module** — verify output feature table is sane before modeling
4. **Anomaly Detection Module** — Isolation Forest + z-score + hysteresis; test against known anomalies
5. **Explainability Module** — DIFFI + SHAP attribution + plain-language generator
6. **Dashboard (backend API + frontend)** — wire real pipeline outputs; no mock data in UI
7. **LLM Validation Module** — add last; system must work end-to-end without it
8. **Testing, Evaluation, Report/Demo Material**

---

## 8. Deliverables

| # | Deliverable | Description |
|---|-------------|-------------|
| 1 | Working local system | Backend + frontend + ML pipeline fully functional |
| 2 | Sample datasets | Three CSVs with documented injected anomalies |
| 3 | README | Exact install and run instructions, local and Docker |
| 4 | API documentation | All endpoints with request/response schemas |
| 5 | Test suite | Unit + API + ML sanity checks |
| 6 | Architecture documentation | Matches what is actually implemented |
| 7 | Evaluation report | Metrics run on actual demo data |

**The final report/docs must describe only features that exist in the code.**
