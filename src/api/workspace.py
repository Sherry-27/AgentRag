import hashlib
import logging
from itertools import zip_longest
from typing import Annotated
from urllib.parse import quote

from fastapi import APIRouter, Depends, File, HTTPException, Response, UploadFile
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel, Field

from src.api import workspace_auth as auth
from src.api.workspace_store import WorkspaceStore, WorkspaceStorageError
from src.retrieval.embeddings import WORKSPACE_EMBEDDING_METHOD, workspace_embedding_model

router = APIRouter(prefix="/workspace/api")
router.add_api_route("/session", auth.session_status, methods=["GET"])
router.add_api_route("/session", auth.sign_in, methods=["POST"])
router.add_api_route("/sign-out", auth.sign_out, methods=["POST"])

DocumentId = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
MAX_BYTES = 4 * 1024 * 1024
logger = logging.getLogger(__name__)


class Question(BaseModel):
    query: str = Field(min_length=1, max_length=2000)
    history: list[Annotated[str, Field(max_length=2000)]] = Field(default_factory=list, max_length=4)


class Comparison(Question):
    documents: Annotated[list[DocumentId], Field(min_length=2, max_length=2)]


async def store(response: Response, user=Depends(auth.require_user)):
    response.headers["Cache-Control"] = "private, no-store"
    return WorkspaceStore(user["id"])


def prepare(pdf):
    import numpy as np
    import pymupdf

    from build_research_index import page_passages
    chunks = []
    with pymupdf.open(stream=pdf, filetype="pdf") as document:
        pages = len(document)
        if document.needs_pass or pages > 100:
            raise ValueError("Use an unlocked PDF with at most 100 pages")
        for number, page in enumerate(document, 1):
            chunks.extend({"text": text, "page": number} for text in page_passages(page.get_text()))
            if len(chunks) > 500:
                raise ValueError("This PDF has too much text. Split it into smaller files.")
    if not chunks:
        raise ValueError("This PDF has no selectable text")
    vectors = np.stack(list(workspace_embedding_model().embed(chunk["text"] for chunk in chunks)))
    return pages, chunks, vectors


def find_and_answer(question, history, documents):
    import numpy as np

    from src.api.research import synthesize_answer
    model = workspace_embedding_model()
    vector = next(model.query_embed(question))
    if history:
        vector = vector + 0.25 * next(model.query_embed(history[-1]))
    ranked, citations = [], {}
    comparing = len(documents) > 1
    for number, (metadata, chunks, vectors) in enumerate(documents, 1):
        if metadata.get("embedding_method") != WORKSPACE_EMBEDDING_METHOD:
            vectors = np.stack(list(model.embed(chunk["text"] for chunk in chunks)))
        prefix = f"PDF {number} · " if comparing else ""
        matches = []
        for index in np.argsort(-(vectors @ vector), kind="stable")[:6 // len(documents)]:
            chunk = chunks[index]
            page = chunk["page"]
            label = f"{prefix}{metadata['name']} (p.{page})"
            matches.append((label, chunk["text"]))
            citations[label] = {"document": metadata["id"], "page": page, "label": label}
        ranked.append(matches)
    matches = [match for row in zip_longest(*ranked) for match in row if match is not None]
    answer = synthesize_answer(question, history, matches, compare=comparing)
    answer["sources"] = list(dict.fromkeys(answer["sources"]))
    answer["citations"] = [citations[label] for label in answer["sources"]]
    return answer


@router.get("/documents")
async def documents(storage=Depends(store)):
    try:
        return {"documents": await storage.catalog()}
    except WorkspaceStorageError:
        raise HTTPException(503, "Private document storage is unavailable") from None


@router.post("/documents", dependencies=[Depends(auth.require_origin)])
async def upload(file: UploadFile = File(...), storage=Depends(store)):
    import pymupdf

    pdf = await file.read(MAX_BYTES + 1)
    if len(pdf) > MAX_BYTES:
        raise HTTPException(413, "PDF exceeds 4 MiB")
    if not pdf.startswith(b"%PDF-"):
        raise HTTPException(400, "Choose a valid PDF")
    identifier = hashlib.sha256(pdf).hexdigest()
    name = (file.filename or "document.pdf").replace("\\", "/").rsplit("/", 1)[-1][:160]
    try:
        existing = await storage.metadata(identifier)
        if existing:
            return existing
        try:
            pages, chunks, vectors = await run_in_threadpool(prepare, pdf)
        except (pymupdf.FileDataError, ValueError) as exc:
            raise HTTPException(422, str(exc) if type(exc) is ValueError else "Could not read this PDF") from None
        except (OSError, RuntimeError) as exc:
            logger.warning("Workspace PDF indexing failed (%s)", type(exc).__name__)
            raise HTTPException(503, "Could not index this PDF. Please retry.") from None
        metadata = {
            "id": identifier, "name": name, "pages": pages, "chunks": len(chunks),
            "embedding_method": WORKSPACE_EMBEDDING_METHOD,
        }
        await storage.save(metadata, pdf, chunks, vectors)
        return metadata
    except WorkspaceStorageError as exc:
        logger.warning("Workspace PDF storage write failed (%s)", exc)
        raise HTTPException(503, "Could not save this PDF. Please retry.") from None


@router.get("/documents/{identifier}/file")
async def file(identifier: DocumentId, view: bool = False, storage=Depends(store)):
    try:
        metadata = await storage.metadata(identifier)
        pdf = await storage.file(identifier) if metadata else None
    except WorkspaceStorageError:
        raise HTTPException(503, "Private document storage is unavailable") from None
    if pdf is None:
        raise HTTPException(404, "PDF not found")
    return Response(pdf, media_type="application/pdf", headers={
        "Cache-Control": "private, no-store",
        "Content-Disposition": ("inline" if view else "attachment") + "; filename*=UTF-8''" + quote(metadata["name"], safe=""),
        "X-Content-Type-Options": "nosniff",
    })


@router.post("/documents/{identifier}/query", dependencies=[Depends(auth.require_origin)])
async def query(identifier: DocumentId, body: Question, storage=Depends(store)):
    return await answer_question([identifier], body, storage)


@router.post("/compare", dependencies=[Depends(auth.require_origin)])
async def compare(body: Comparison, storage=Depends(store)):
    if len(set(body.documents)) != 2:
        raise HTTPException(400, "Choose two different PDFs")
    return await answer_question(body.documents, body, storage)


async def answer_question(identifiers, body, storage):
    question = body.query.strip()
    if not question:
        raise HTTPException(400, "Query cannot be empty")
    try:
        documents = []
        for identifier in identifiers:
            metadata = await storage.metadata(identifier)
            if not metadata:
                raise HTTPException(404, "PDF not found")
            chunks, vectors = await storage.index(identifier)
            documents.append((metadata, chunks, vectors))
    except WorkspaceStorageError:
        raise HTTPException(503, "Private document storage is unavailable") from None
    try:
        return await run_in_threadpool(find_and_answer, question, body.history, documents)
    except (OSError, RuntimeError):
        raise HTTPException(503, "Document search is temporarily unavailable") from None
