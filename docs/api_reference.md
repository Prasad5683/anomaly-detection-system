# API reference

Base URL (local): `http://localhost:8000`  
Interactive docs: `http://localhost:8000/docs`

All anomaly scores and explanations are computed from the uploaded session data. The API never returns canned demo rows.

---

## Health

`GET /health`

```bash
curl http://localhost:8000/health
```

---

## Sessions

### Upload CSVs

`POST /api/sessions/upload`  
`multipart/form-data`: `files` (one or more `.csv`), `dataset_type_hint` (`auto|census|mgnrega|election`), `missing_action` (`exclude|impute`)

```bash
curl -F "files=@datasets/sample_mgnrega.csv" -F "dataset_type_hint=mgnrega" http://localhost:8000/api/sessions/upload
```

**200** `{ session_id, dataset_type, record_count, conflicts_detected, warnings, ... }`  
**422** human-readable validation error (empty, not CSV, no numeric columns)

### Session metadata

`GET /api/sessions/{session_id}`

### Summary stats

`GET /api/sessions/{session_id}/summary`

### Fusion log

`GET /api/sessions/{session_id}/fusion-log`

---

## Pipeline

### Run features + detection + explainability

`POST /api/sessions/{session_id}/run`

```json
{
  "contamination": 0.05,
  "zscore_threshold": 3.0,
  "top_n_features": 3,
  "llm_validation_enabled": false
}
```

LLM validation is **per record** (`POST .../validate`), not bulk in `/run`.

### Reconfigure (no re-upload)

`POST /api/sessions/{session_id}/configure`  
Same numeric fields as `/run`. Session must already be `complete` or `error`.

### Status

`GET /api/sessions/{session_id}/status`

### Feature summary

`GET /api/sessions/{session_id}/features/summary`

---

## Results

### List anomalies

`GET /api/sessions/{session_id}/anomalies?page=1&page_size=50&sort_by=composite_score&sort_order=desc&flag_source=&min_score=`

`flag_source` optional: `isolation_forest` | `zscore` | `hysteresis`

### Detail (explanation)

`GET /api/sessions/{session_id}/anomalies/{record_id}`

Returns `explanation`, `shap_values`, `diffi_scores`, `raw_record`, `llm_*`.

### LLM validation

`POST /api/sessions/{session_id}/anomalies/{record_id}/validate`

Returns `llm_verdict`, `llm_reasoning`, `llm_confidence`, `provider_used`.  
Verdicts: `supports_anomaly` | `plausible_alternative` | `insufficient_context` | `mock_mode` | `not_run`. Never “confirmed fraud”.

### Evaluation

`GET /api/sessions/{session_id}/evaluation`

If `is_anomaly` exists: precision, recall, F1, ROC-AUC, confusion matrix.  
Otherwise: `ground_truth_available: false` and a qualitative-review message.

---

## Export

`GET /api/sessions/{session_id}/export/csv`  
`GET /api/sessions/{session_id}/export/pdf`

Both are file downloads. PDF includes the human-review disclaimer.
