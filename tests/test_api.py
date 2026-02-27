import pytest

fastapi = pytest.importorskip("fastapi")
from fastapi.testclient import TestClient

from src.api.main import app, ingest_directory


def test_query_endpoint_end_to_end() -> None:
    ingest_directory("sample_documents")
    client = TestClient(app)
    response = client.post("/query", json={"query": "What does the chart show on page 3?", "top_k": 3})
    assert response.status_code == 200
    payload = response.json()
    assert payload["answer"]
    assert payload["sources"]
    assert all("page_number" in s for s in payload["sources"])
