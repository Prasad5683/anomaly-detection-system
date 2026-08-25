"""
tests/test_api.py
==================
Integration tests for all API endpoints.
Uses httpx AsyncClient with the FastAPI test app (no real server needed).

Run with: pytest tests/test_api.py -v
"""

from __future__ import annotations

import io
import json
import os
import pytest
import pytest_asyncio
import pandas as pd

from httpx import AsyncClient, ASGITransport


# ── App setup with in-memory SQLite ──────────────────────────────────────────

@pytest.fixture(scope="module")
def anyio_backend():
    return "asyncio"


@pytest_asyncio.fixture(scope="module")
async def client():
    """Create a test client with a fresh in-memory database."""
    import os
    os.environ["DATABASE_URL"] = "sqlite+aiosqlite:///:memory:"
    os.environ["UPLOAD_DIR"] = "test_uploads"
    os.makedirs("test_uploads", exist_ok=True)

    from app.main import app
    from app.models.database import init_db
    await init_db()

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as ac:
        yield ac

    # Cleanup
    import shutil
    shutil.rmtree("test_uploads", ignore_errors=True)


def _csv_bytes(filename: str) -> bytes:
    """Load a sample dataset from the datasets directory."""
    datasets_dir = os.path.join(os.path.dirname(__file__), "../../datasets")
    path = os.path.join(datasets_dir, filename)
    if not os.path.exists(path):
        pytest.skip(f"Sample dataset not found: {path}")
    with open(path, "rb") as f:
        return f.read()


# ── Health check ──────────────────────────────────────────────────────────────

@pytest.mark.anyio
async def test_health_check(client: AsyncClient):
    resp = await client.get("/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ok"
    assert "version" in data


@pytest.mark.anyio
async def test_root_returns_api_info(client: AsyncClient):
    resp = await client.get("/")
    assert resp.status_code == 200
    assert "docs" in resp.json()


# ── Upload / Session ──────────────────────────────────────────────────────────

@pytest.mark.anyio
async def test_upload_valid_mgnrega_creates_session(client: AsyncClient):
    csv_bytes = _csv_bytes("sample_mgnrega.csv")
    resp = await client.post(
        "/api/sessions/upload",
        files=[("files", ("sample_mgnrega.csv", csv_bytes, "text/csv"))],
        data={"dataset_type_hint": "mgnrega", "missing_action": "exclude"},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert "session_id" in data
    assert data["dataset_type"] == "mgnrega"
    assert data["record_count"] > 0
    return data["session_id"]


@pytest.mark.anyio
async def test_upload_empty_file_rejected(client: AsyncClient):
    resp = await client.post(
        "/api/sessions/upload",
        files=[("files", ("empty.csv", b"", "text/csv"))],
        data={"dataset_type_hint": "auto"},
    )
    assert resp.status_code == 422


@pytest.mark.anyio
async def test_upload_no_numeric_columns_rejected(client: AsyncClient):
    csv_data = b"name,city\nAlice,Pune\nBob,Mumbai\n"
    resp = await client.post(
        "/api/sessions/upload",
        files=[("files", ("no_numeric.csv", csv_data, "text/csv"))],
        data={"dataset_type_hint": "auto"},
    )
    assert resp.status_code == 422
    assert "numeric" in resp.json()["detail"].lower()


@pytest.mark.anyio
async def test_get_nonexistent_session_returns_404(client: AsyncClient):
    resp = await client.get("/api/sessions/00000000-0000-0000-0000-000000000000")
    assert resp.status_code == 404


# ── Full pipeline flow (module-level session shared across tests) ─────────────

@pytest_asyncio.fixture(scope="module")
async def pipeline_session_id(client: AsyncClient):
    """Upload MGNREGA, run pipeline, return session_id for downstream tests."""
    csv_bytes = _csv_bytes("sample_mgnrega.csv")
    upload_resp = await client.post(
        "/api/sessions/upload",
        files=[("files", ("sample_mgnrega.csv", csv_bytes, "text/csv"))],
        data={"dataset_type_hint": "mgnrega", "missing_action": "exclude"},
    )
    assert upload_resp.status_code == 200
    session_id = upload_resp.json()["session_id"]

    run_resp = await client.post(
        f"/api/sessions/{session_id}/run",
        json={
            "contamination": 0.05,
            "zscore_threshold": 3.0,
            "top_n_features": 3,
        },
    )
    assert run_resp.status_code == 200
    assert run_resp.json()["status"] == "complete"
    return session_id


@pytest.mark.anyio
async def test_run_pipeline_returns_complete(pipeline_session_id: str, client: AsyncClient):
    resp = await client.get(f"/api/sessions/{pipeline_session_id}")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "complete"
    assert data["anomaly_count"] > 0


@pytest.mark.anyio
async def test_get_summary_after_run(pipeline_session_id: str, client: AsyncClient):
    resp = await client.get(f"/api/sessions/{pipeline_session_id}/summary")
    assert resp.status_code == 200
    data = resp.json()
    assert data["record_count"] > 0
    assert data["anomaly_count"] > 0
    assert len(data["numeric_columns"]) > 0
    assert "column_statistics" in data


@pytest.mark.anyio
async def test_pipeline_status_has_stages(pipeline_session_id: str, client: AsyncClient):
    resp = await client.get(f"/api/sessions/{pipeline_session_id}/status")
    assert resp.status_code == 200
    data = resp.json()
    stage_names = [s["stage"] for s in data["stages"]]
    assert "ingestion" in stage_names
    assert "features" in stage_names
    assert "detection" in stage_names
    assert "explainability" in stage_names


@pytest.mark.anyio
async def test_list_anomalies_returns_records(pipeline_session_id: str, client: AsyncClient):
    resp = await client.get(f"/api/sessions/{pipeline_session_id}/anomalies")
    assert resp.status_code == 200
    data = resp.json()
    assert data["total"] > 0
    assert len(data["anomalies"]) > 0
    first = data["anomalies"][0]
    assert "record_index" in first
    assert "composite_score" in first
    assert "flag_sources" in first
    assert "top_features" in first


@pytest.mark.anyio
async def test_list_anomalies_sorted_by_score_descending(pipeline_session_id: str, client: AsyncClient):
    resp = await client.get(
        f"/api/sessions/{pipeline_session_id}/anomalies",
        params={"sort_by": "composite_score", "sort_order": "desc", "page_size": 20},
    )
    scores = [r["composite_score"] for r in resp.json()["anomalies"]]
    assert scores == sorted(scores, reverse=True)


@pytest.mark.anyio
async def test_list_anomalies_filter_by_source(pipeline_session_id: str, client: AsyncClient):
    resp = await client.get(
        f"/api/sessions/{pipeline_session_id}/anomalies",
        params={"flag_source": "isolation_forest"},
    )
    assert resp.status_code == 200
    for rec in resp.json()["anomalies"]:
        assert "isolation_forest" in rec["flag_sources"]


@pytest.mark.anyio
async def test_get_anomaly_detail_has_explanation(pipeline_session_id: str, client: AsyncClient):
    list_resp = await client.get(f"/api/sessions/{pipeline_session_id}/anomalies")
    first_id = list_resp.json()["anomalies"][0]["id"]

    detail_resp = await client.get(
        f"/api/sessions/{pipeline_session_id}/anomalies/{first_id}"
    )
    assert detail_resp.status_code == 200
    detail = detail_resp.json()
    assert "explanation" in detail
    assert len(detail["explanation"]) > 10
    assert "shap_values" in detail
    assert "diffi_scores" in detail
    assert "raw_record" in detail
    # Must not contain fraud language
    assert "fraud" not in detail["explanation"].lower()


@pytest.mark.anyio
async def test_anomaly_detail_explanation_has_actual_values(pipeline_session_id: str, client: AsyncClient):
    """Explanation must contain a numeric value, not placeholder text."""
    list_resp = await client.get(f"/api/sessions/{pipeline_session_id}/anomalies")
    first_id = list_resp.json()["anomalies"][0]["id"]
    detail = (await client.get(
        f"/api/sessions/{pipeline_session_id}/anomalies/{first_id}"
    )).json()
    # A real explanation will contain decimal numbers (e.g. "26.2 standard deviations")
    import re
    numbers_in_exp = re.findall(r"\d+\.\d+", detail["explanation"])
    assert len(numbers_in_exp) >= 1, \
        f"No numeric values found in explanation: {detail['explanation']}"


@pytest.mark.anyio
async def test_llm_validation_mock_mode(pipeline_session_id: str, client: AsyncClient):
    list_resp = await client.get(f"/api/sessions/{pipeline_session_id}/anomalies")
    first_id = list_resp.json()["anomalies"][0]["id"]

    val_resp = await client.post(
        f"/api/sessions/{pipeline_session_id}/anomalies/{first_id}/validate"
    )
    assert val_resp.status_code == 200
    data = val_resp.json()
    assert "llm_verdict" in data
    # No API key configured → should be mock_mode
    assert data["llm_verdict"] in ("mock_mode", "not_run")
    assert data["provider_used"] == "mock"


@pytest.mark.anyio
async def test_evaluation_with_ground_truth(pipeline_session_id: str, client: AsyncClient):
    resp = await client.get(f"/api/sessions/{pipeline_session_id}/evaluation")
    assert resp.status_code == 200
    data = resp.json()
    assert data["ground_truth_available"] is True
    assert "precision" in data
    assert "recall" in data
    assert "f1" in data
    assert data["recall"] is not None
    # MGNREGA has 5 injected anomalies — recall should be >0
    assert data["recall"] > 0.0


@pytest.mark.anyio
async def test_configure_reruns_with_new_params(pipeline_session_id: str, client: AsyncClient):
    resp = await client.post(
        f"/api/sessions/{pipeline_session_id}/configure",
        json={"contamination": 0.10, "zscore_threshold": 2.5, "top_n_features": 2},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "complete"
    assert data["config_applied"]["contamination"] == 0.10


@pytest.mark.anyio
async def test_export_csv_returns_file(pipeline_session_id: str, client: AsyncClient):
    resp = await client.get(f"/api/sessions/{pipeline_session_id}/export/csv")
    assert resp.status_code == 200
    assert "text/csv" in resp.headers["content-type"]
    content = resp.content.decode("utf-8")
    assert "record_index" in content
    assert "composite_score" in content
    assert len(content.strip().splitlines()) > 1  # header + at least one row


@pytest.mark.anyio
async def test_export_pdf_returns_pdf(pipeline_session_id: str, client: AsyncClient):
    resp = await client.get(f"/api/sessions/{pipeline_session_id}/export/pdf")
    assert resp.status_code == 200
    assert "application/pdf" in resp.headers["content-type"]
    # PDF starts with %PDF
    assert resp.content[:4] == b"%PDF"


@pytest.mark.anyio
async def test_fusion_log_accessible(pipeline_session_id: str, client: AsyncClient):
    resp = await client.get(f"/api/sessions/{pipeline_session_id}/fusion-log")
    assert resp.status_code == 200
    assert "entries" in resp.json()


@pytest.mark.anyio
async def test_features_summary_accessible(pipeline_session_id: str, client: AsyncClient):
    resp = await client.get(f"/api/sessions/{pipeline_session_id}/features/summary")
    assert resp.status_code == 200
    data = resp.json()
    assert data["feature_count"] > 0
    assert len(data["features"]) > 0


# ── Census and Election datasets ──────────────────────────────────────────────

@pytest.mark.anyio
@pytest.mark.parametrize("filename,hint", [
    ("sample_census.csv", "census"),
    ("sample_election.csv", "election"),
])
async def test_full_pipeline_all_datasets(client: AsyncClient, filename: str, hint: str):
    """Smoke test: upload + run pipeline on each sample dataset."""
    csv_bytes = _csv_bytes(filename)
    upload = await client.post(
        "/api/sessions/upload",
        files=[("files", (filename, csv_bytes, "text/csv"))],
        data={"dataset_type_hint": hint},
    )
    assert upload.status_code == 200
    sid = upload.json()["session_id"]

    run = await client.post(
        f"/api/sessions/{sid}/run",
        json={"contamination": 0.05, "zscore_threshold": 3.0, "top_n_features": 3},
    )
    assert run.status_code == 200
    assert run.json()["status"] == "complete"

    anomalies = await client.get(f"/api/sessions/{sid}/anomalies")
    assert anomalies.status_code == 200
    assert anomalies.json()["total"] > 0

    evaluation = await client.get(f"/api/sessions/{sid}/evaluation")
    assert evaluation.status_code == 200
    assert evaluation.json()["ground_truth_available"] is True
    print(f"\n  {filename}: recall={evaluation.json().get('recall')}, f1={evaluation.json().get('f1')}")
