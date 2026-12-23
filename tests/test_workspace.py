import numpy as np
import pymupdf
from fastapi import Depends
from fastapi.testclient import TestClient

from app import app
from src.api import workspace, workspace_auth
from src.retrieval import embeddings


def test_vercel_workspace_origins(monkeypatch):
    monkeypatch.setenv("VERCEL", "1")
    monkeypatch.delenv("WORKSPACE_PUBLIC_ORIGIN", raising=False)
    client = TestClient(app)
    endpoint = "/workspace/api/sign-out"
    for origin in ("https://tryagentrag.vercel.app", "https://agentrag-kappa.vercel.app"):
        assert client.post(endpoint, headers={"Origin": origin}).status_code == 200
    assert client.post(endpoint).status_code == 403
    assert client.post(endpoint, headers={"Origin": "https://other.vercel.app"}).status_code == 403

    monkeypatch.setenv("WORKSPACE_PUBLIC_ORIGIN", "https://workspace.example.com")
    assert client.post(endpoint, headers={"Origin": "https://workspace.example.com"}).status_code == 200
    assert client.post(endpoint, headers={"Origin": "https://tryagentrag.vercel.app"}).status_code == 403


def test_workspace_sign_in_and_document_isolation(monkeypatch):
    monkeypatch.setenv("GOOGLE_CLIENT_ID", "fixture.apps.googleusercontent.com")
    monkeypatch.setenv("WORKSPACE_SESSION_SECRET", "test-session-secret")
    monkeypatch.setenv("BLOB_STORE_ID", "test-store")
    monkeypatch.setenv("WORKSPACE_PUBLIC_ORIGIN", "http://testserver")
    monkeypatch.delenv("VERCEL", raising=False)
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    origin = {"Origin": "http://testserver"}
    identity = {"email": "reader@example.com", "sub": "reader", "email_verified": True}
    def remote_model_unavailable():
        raise AssertionError("Workspace uploads cannot depend on downloading this model")

    monkeypatch.setattr(embeddings, "embedding_model", remote_model_unavailable)
    uploads = {}

    async def fake_store(user=Depends(workspace_auth.require_user)):
        entries = uploads.setdefault(user["id"], {})

        class Store:
            async def metadata(self, key):
                return entries[key][0] if key in entries else None

            async def save(self, metadata, pdf, chunks, vectors):
                entries[metadata["id"]] = metadata, pdf, chunks, vectors

            async def catalog(self):
                return [entry[0] for entry in entries.values()]

            async def index(self, key):
                return entries[key][2:]

            async def file(self, key):
                return entries[key][1]

        return Store()

    monkeypatch.setitem(app.dependency_overrides, workspace.store, fake_store)
    reader = TestClient(app)
    stranger = TestClient(app)
    token = {"credential": "fixture-credential-for-testing"}
    endpoint = "/workspace/api/documents"
    assert stranger.get(endpoint).status_code == 401

    nonce = reader.get("/workspace/api/session").json()["nonce"]
    monkeypatch.setattr(workspace_auth, "google_claims", lambda *_: {**identity, "nonce": "bad"})
    assert reader.post("/workspace/api/session", json=token, headers=origin).status_code == 401
    monkeypatch.setattr(workspace_auth, "google_claims", lambda *_: {**identity, "nonce": nonce})
    assert reader.post("/workspace/api/session", json=token, headers=origin).status_code == 200
    assert reader.get("/workspace/api/session").json()["user"]["email"] == identity["email"]

    with pymupdf.open() as document:
        document.new_page().insert_text((30, 60), "The AgentRAG test manual recommends green notebooks.")
        pdf = document.tobytes()
    files = {"file": ("manual.pdf", pdf, "application/pdf")}
    assert reader.post(endpoint, files=files).status_code == 403
    first = reader.post(endpoint, files=files, headers=origin)
    assert first.status_code == 200
    saved = first.json()
    assert saved["chunks"] == 1
    assert saved["embedding_method"] == embeddings.WORKSPACE_EMBEDDING_METHOD
    assert reader.post(endpoint, files=files, headers=origin).json() == saved
    assert reader.get(endpoint).json()["documents"] == [saved]

    target = f"{endpoint}/{saved['id']}"
    result = reader.post(target + "/query", json={"query": "Which notebook?"}, headers=origin)
    assert result.status_code == 200
    assert "green notebooks" in result.json()["answer"]
    assert result.json()["sources"] == ["manual.pdf (p.1)"]
    assert result.json()["citations"] == [{"document": saved["id"], "page": 1, "label": "manual.pdf (p.1)"}]
    assert reader.get(target + "/file").content == pdf
    assert reader.get(target + "/file?view=true").headers["content-disposition"].startswith("inline;")

    owner = reader.get("/workspace/api/session").json()["user"]["id"]
    metadata, pdf_bytes, chunks, _ = uploads[owner][saved["id"]]
    legacy_metadata = {key: value for key, value in metadata.items() if key != "embedding_method"}
    uploads[owner][saved["id"]] = legacy_metadata, pdf_bytes, chunks, np.zeros((1, 384))
    legacy_answer = reader.post(target + "/query", json={"query": "What does it recommend?", "history": ["Which notebook?"]}, headers=origin)
    assert legacy_answer.status_code == 200
    assert "green notebooks" in legacy_answer.json()["answer"]

    invalid = reader.post(endpoint, files={"file": ("broken.pdf", b"%PDF-broken", "application/pdf")}, headers=origin)
    assert invalid.status_code == 422
    with pymupdf.open() as document:
        document.new_page()
        empty_pdf = document.tobytes()
    empty = reader.post(endpoint, files={"file": ("empty.pdf", empty_pdf, "application/pdf")}, headers=origin)
    assert empty.status_code == 422
    assert "no selectable text" in empty.json()["detail"]

    with pymupdf.open() as document:
        document.new_page().insert_text((30, 60), "The second manual recommends blue notebooks.")
        other_pdf = document.tobytes()
    second = reader.post(endpoint, files={"file": ("other.pdf", other_pdf, "application/pdf")}, headers=origin)
    assert second.status_code == 200
    comparison = {"documents": [saved["id"], second.json()["id"]], "query": "Which notebooks do the manuals recommend?"}
    compared = reader.post("/workspace/api/compare", json=comparison, headers=origin)
    assert compared.status_code == 200
    assert "green notebooks" in compared.json()["answer"] and "blue notebooks" in compared.json()["answer"]
    assert [citation["document"] for citation in compared.json()["citations"]] == comparison["documents"]

    nonce = stranger.get("/workspace/api/session").json()["nonce"]
    monkeypatch.setattr(workspace_auth, "google_claims", lambda *_: {
        **identity, "sub": "other", "email": "other@example.com", "nonce": nonce,
    })
    assert stranger.post("/workspace/api/session", json=token, headers=origin).status_code == 200
    assert stranger.get(endpoint).json() == {"documents": []}
    assert stranger.get(target + "/file").status_code == 404
    assert stranger.post(target + "/query", json={"query": "Which notebook?"}, headers=origin).status_code == 404
    assert stranger.post("/workspace/api/compare", json=comparison, headers=origin).status_code == 404
    assert reader.post("/workspace/api/sign-out", headers=origin).status_code == 200
    assert reader.get(endpoint).status_code == 401
