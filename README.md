# An Intelligent System for Detecting Statistical Anomalies in Public Datasets

**Team:** Group G30, Final-year B.Tech CSE, DYPCET Kolhapur  
**Stack:** Python 3 / FastAPI / scikit-learn / React / Recharts / SQLite (PostgreSQL-ready)

This system ingests sample Census, MGNREGA, and Election CSVs, fuses conflicting rows, scores anomalies with Isolation Forest plus z-score/hysteresis checks, explains each flag with DIFFI and SHAP-style attribution, optionally asks an LLM for a *plausibility* note, and shows ranked **review leads** on a dashboard.

It does **not** scrape data.gov.in, MGNREGA MIS, or ECI APIs. It does **not** output a fraud verdict.

---

## 1. Local setup (recommended for viva/demo)

### Prerequisites
- Python 3.11+
- Node.js 18+
- Git

### Backend

```bash
cd backend
python -m venv venv
# Windows:
venv\Scripts\activate
# macOS/Linux:
# source venv/bin/activate

pip install -r requirements.txt
copy .env.example .env   # Windows; use `cp` on Unix
uvicorn app.main:app --reload --port 8000
```

API docs: http://localhost:8000/docs  
Health: http://localhost:8000/health

### Frontend

```bash
cd frontend
npm install
npm run dev
```

UI: http://localhost:5173

### Sample datasets

Files live in `datasets/`. Documented injected anomalies: `datasets/anomaly_manifest.md`.

Regenerate (deterministic, seed 42):

```bash
cd datasets
python generate_datasets.py
```

Demo path: upload `sample_mgnrega.csv` → Run analysis → open flagged records → click a row.

---

## 2. Tests

```bash
cd backend
pytest -q
```

---

## 3. Docker

```bash
docker compose up --build
```

- Frontend: http://localhost:5173  
- Backend: http://localhost:8000  

LLM stays in mock mode unless you set `OPENAI_API_KEY` / `ANTHROPIC_API_KEY` and `LLM_PROVIDER` on the backend service.

---

## 4. Environment variables

See `backend/.env.example`.

| Variable | Purpose |
|---|---|
| `DATABASE_URL` | Default SQLite. Production option: PostgreSQL async URL |
| `LLM_PROVIDER` | `mock` (default), `openai`, or `anthropic` |
| `OPENAI_API_KEY` / `ANTHROPIC_API_KEY` | Required only for live LLM validation |
| `DEFAULT_CONTAMINATION` | Isolation Forest contamination (default 0.05) |

If no API key is set, validation returns a labelled **offline mock**. It never pretends a live call succeeded.

---

## 5. Modules (what is actually implemented)

1. **Ingestion & fusion** — CSV validation, missing-column handling, conflict detect/resolve, fusion log  
2. **Feature engineering** — domain aggregates, encoding, scaling, drop constants  
3. **Detection** — Isolation Forest + z-score + hysteresis, ranked composite score  
4. **Explainability** — DIFFI + SHAP (or permutation fallback if `shap` is not installed) + generated sentences from those values  
5. **LLM validation** — optional per-record; real API or labelled mock  
6. **Dashboard** — React UI + CSV/PDF export  

Architecture notes: `docs/architecture.md`  
API reference: `docs/api_reference.md`  
Kiro specs: `.kiro/specs/anomaly-detection-system/`
