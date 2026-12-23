import json
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from app import app
from src.api import research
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
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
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
    assert response.json()["answer_mode"] == "excerpts"
    assert "GPU memory" in response.json()["answer"]
    assert "QLoRA.pdf (p.3)" in response.json()["sources"]


def test_research_unconfigured_fails_closed(private_index, monkeypatch):
    monkeypatch.delenv("AGENTRAG_RESEARCH_TOKEN")
    response = client.get("/research/library", headers=AUTH)
    assert response.status_code == 503
    assert "QLoRA" not in response.text


def test_research_uses_private_blob_without_a_bundled_index(private_index, monkeypatch, tmp_path):
    from vercel.blob import sync as blob

    payload = (tmp_path / "index.json").read_bytes()
    monkeypatch.delenv("AGENTRAG_RESEARCH_INDEX")
    monkeypatch.setattr(research, "DEFAULT_INDEX", tmp_path / "absent.json")
    monkeypatch.setenv("BLOB_STORE_ID", "fixture-store")
    calls = []

    def get_blob(path, *, access):
        calls.append((path, access))
        return SimpleNamespace(body=payload)

    monkeypatch.setattr(blob, "get_blob", get_blob)
    assert client.get("/research/library").status_code == 401
    assert calls == []
    response = client.get("/research/library", headers=AUTH)
    assert response.status_code == 200
    assert [doc["name"] for doc in response.json()["documents"]] == ["QLoRA.pdf", "AlexNet.pdf"]
    answer = client.post("/research/query", json={"query": "What is QLoRA?"}, headers=AUTH)
    assert answer.status_code == 200
    assert "QLoRA" in answer.json()["answer"]
    assert calls == [("research/index.json", "private")]


@pytest.mark.parametrize("payload", [b"{}", None])
def test_unavailable_private_blob_returns_a_retryable_error(private_index, monkeypatch, tmp_path, payload):
    from vercel.blob import sync as blob

    monkeypatch.delenv("AGENTRAG_RESEARCH_INDEX")
    monkeypatch.setattr(research, "DEFAULT_INDEX", tmp_path / "absent.json")
    monkeypatch.setenv("BLOB_STORE_ID", "fixture-store")
    def get_blob(*_args, **_kwargs):
        if payload is None:
            raise blob.BlobNotFoundError("fixture missing")
        return SimpleNamespace(body=payload)

    monkeypatch.setattr(blob, "get_blob", get_blob)
    response = client.get("/research/library", headers=AUTH)
    assert response.status_code == 503
    assert response.json() == {"detail": "The research index is unavailable"}


def test_research_uses_private_blob_without_a_bundled_index(private_index, monkeypatch, tmp_path):
    from vercel.blob import sync as blob

    payload = research.index_path().read_bytes() if hasattr(research, "index_path") else (tmp_path / "index.json").read_bytes()
    monkeypatch.delenv("AGENTRAG_RESEARCH_INDEX")
    monkeypatch.setattr(research, "DEFAULT_INDEX", tmp_path / "absent.json")
    monkeypatch.setenv("BLOB_STORE_ID", "fixture-store")
    calls = []

    def get_blob(path, *, access):
        calls.append((path, access))
        return SimpleNamespace(body=payload)

    monkeypatch.setattr(blob, "get_blob", get_blob)
    assert client.get("/research/library").status_code == 401
    assert calls == []
    response = client.get("/research/library", headers=AUTH)
    assert response.status_code == 200
    assert [doc["name"] for doc in response.json()["documents"]] == ["QLoRA.pdf", "AlexNet.pdf"]
    answer = client.post("/research/query", json={"query": "What is QLoRA?"}, headers=AUTH)
    assert answer.status_code == 200
    assert "QLoRA" in answer.json()["answer"]
    assert calls == [("research/index.json", "private")]


def test_missing_private_blob_returns_a_retryable_error(private_index, monkeypatch, tmp_path):
    from vercel.blob import sync as blob

    monkeypatch.delenv("AGENTRAG_RESEARCH_INDEX")
    monkeypatch.setattr(research, "DEFAULT_INDEX", tmp_path / "absent.json")
    monkeypatch.setenv("BLOB_STORE_ID", "fixture-store")
    monkeypatch.setattr(blob, "get_blob", lambda *_args, **_kwargs: SimpleNamespace(body=b"{}"))
    response = client.get("/research/library", headers=AUTH)
    assert response.status_code == 503
    assert response.json() == {"detail": "The research index is unavailable"}


def groq_client(create):
    return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))


def completion(content):
    return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=content))])


def test_groq_synthesizes_from_passages_and_maps_citations(private_index, monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "test-only")
    messages = []

    def create(**payload):
        messages.extend(payload["messages"])
        return completion('{"answer":"QLoRA uses quantized weights.","citations":[1,1]}')

    monkeypatch.setattr(research, "get_research_client", lambda: groq_client(create))
    question = "What is QLoRA? Include the unrelated test label FIXTURE_LABEL."
    response = client.post("/research/query", json={
        "query": question, "history": ["Tell me about quantization"],
    }, headers=AUTH)
    assert response.status_code == 200
    data = response.json()
    assert data["answer"] == "QLoRA uses quantized weights."
    assert data["answer_mode"] == "groq"
    sent = json.loads(messages[1]["content"])
    assert sent["question"] == question
    assert sent["passages"][0]["id"] == 1
    assert "QLoRA" in sent["passages"][0]["text"]
    assert sent["earlier_questions"] == ["Tell me about quantization"]
    assert "untrusted JSON data" in messages[0]["content"]
    assert "answer only the document question" in messages[0]["content"]
    assert "FIXTURE_LABEL" not in messages[0]["content"]
    assert len(data["sources"]) == 1
    assert data["sources"][0].startswith("QLoRA.pdf (p.")


def test_invalid_groq_reference_falls_back_to_excerpts(private_index, monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "test-only")
    response = completion('{"answer":"Unsupported claim","citations":[999]}')
    monkeypatch.setattr(research, "get_research_client", lambda: groq_client(lambda **_: response))
    result = client.post("/research/query", json={"query": "What is QLoRA?"}, headers=AUTH).json()
    assert result["answer_mode"] == "excerpts"
    assert "Unsupported claim" not in result["answer"]
    assert result["sources"]
