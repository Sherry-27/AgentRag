import json

import pytest
from fastapi.testclient import TestClient

from app import app
from src.api.research import research_index

client = TestClient(app)
AUTH = {"Authorization": "Bearer research-fixture"}


@pytest.fixture
def private_index(tmp_path, monkeypatch):
    index = tmp_path / "index.json"
    index.write_text(json.dumps({
        "documents": [
            {"id": "paper-a", "name": "QLoRA.pdf", "pages": 4, "indexed_pages": 4},
            {"id": "paper-b", "name": "AlexNet.pdf", "pages": 2, "indexed_pages": 2},
        ],
        "passages": [
            {"document": "paper-a", "page": 2,
             "text": "QLoRA enables efficient fine-tuning of a frozen 4-bit quantized model."},
            {"document": "paper-a", "page": 3,
             "text": "QLoRA reduces GPU memory use by storing pretrained weights in four bits."},
            {"document": "paper-b", "page": 1,
             "text": "AlexNet uses convolutional layers for image classification."},
        ],
    }), encoding="utf-8")
    monkeypatch.setenv("AGENTRAG_RESEARCH_TOKEN", "research-fixture")
    monkeypatch.setenv("AGENTRAG_RESEARCH_INDEX", str(index))
    research_index.cache_clear()
    yield
    research_index.cache_clear()


def test_research_rejects_unauthorized_requests(private_index):
    assert client.get("/research/library").status_code == 401
    response = client.post("/research/query", json={"query": "QLoRA"}, headers={
        "Authorization": "Bearer invalid",
    })
    assert response.status_code == 401
    assert "quantized" not in response.text


def test_private_index_lists_documents_and_cites_original_pages(private_index):
    result = client.get("/research/library", headers=AUTH)
    assert result.status_code == 200
    assert result.headers["cache-control"] == "private, no-store"
    assert len(result.json()["documents"]) == 2
    response = client.post("/research/query", json={
        "query": "How much memory does it use?", "history": ["What is QLoRA?"],
    }, headers=AUTH)
    assert response.status_code == 200
    assert response.headers["cache-control"] == "private, no-store"
    assert "GPU memory" in response.json()["answer"]
    assert "QLoRA.pdf (p.3)" in response.json()["sources"]


def test_research_unconfigured_fails_closed(private_index, monkeypatch):
    monkeypatch.delenv("AGENTRAG_RESEARCH_TOKEN")
    response = client.get("/research/library", headers=AUTH)
    assert response.status_code == 503
    assert "QLoRA" not in response.text
