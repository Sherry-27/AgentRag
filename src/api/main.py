import logging
import os
import secrets
from typing import Annotated
from pathlib import Path
from tempfile import TemporaryDirectory

from dotenv import load_dotenv
from fastapi import Depends, FastAPI, File, HTTPException, Response, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from src.api.demo import demo_query, sample_catalog
from src.api.workspace import router as workspace_router

load_dotenv(Path(__file__).resolve().parents[2] / ".env")
logger = logging.getLogger(__name__)
VERSION = "2.5.0"
MAX_UPLOAD_BYTES = 4 * 1024 * 1024
bearer = HTTPBearer(auto_error=False)
WEB_ROOT = Path(__file__).with_name("web")
app = FastAPI(
    title="AgentRAG API",
    version=VERSION,
    description="Ask questions about documents. Check /health for the current mode. "
                "In sample mode, try: What is the returns window?",
)

origins = [origin.strip() for origin in os.getenv("CORS_ORIGINS", "").split(",") if origin.strip()]
if origins:
    app.add_middleware(
        CORSMiddleware, allow_origins=origins,
        allow_methods=["GET", "POST"], allow_headers=["Authorization", "Content-Type"],
    )


app.include_router(workspace_router)
app.mount("/chat-assets", StaticFiles(directory=WEB_ROOT), name="chat-assets")


class QueryRequest(BaseModel):
    query: str = Field(max_length=2000, examples=["What is the returns window?"])
    history: list[Annotated[str, Field(max_length=2000)]] = Field(default_factory=list, max_length=8)


class QueryResponse(BaseModel):
    answer: str
    sources: list[str]
    reasoning_trace: list[str]
    was_multihop: bool
    docs_retrieved: int
    confidence: float
    sub_queries_used: list[str]


def current_mode() -> str:
    return os.getenv("AGENTRAG_MODE", "sample" if os.getenv("VERCEL") else "rag")


def require_token(name: str, credentials: HTTPAuthorizationCredentials | None):
    expected = os.getenv(name)
    if not expected:
        raise HTTPException(status_code=503, detail="This endpoint is not configured")
    if credentials is None or not secrets.compare_digest(
        credentials.credentials.encode(), expected.encode()
    ):
        raise HTTPException(
            status_code=401, detail="A valid bearer token is required",
            headers={"WWW-Authenticate": "Bearer"},
        )


@app.get("/workspace", include_in_schema=False)
def workspace():
    return FileResponse(
        WEB_ROOT / "workspace.html",
        headers={
            "Content-Security-Policy": "default-src 'self'; "
            "script-src 'self' https://accounts.google.com/gsi/client; "
            "style-src 'self' https://accounts.google.com/gsi/style; "
            "frame-src https://accounts.google.com/gsi/; "
            "connect-src 'self' https://accounts.google.com/gsi/; "
            "frame-ancestors 'none'; base-uri 'none'; form-action 'self'",
            "Cross-Origin-Opener-Policy": "same-origin-allow-popups",
        },
    )


@app.get("/", include_in_schema=False)
def index():
    return FileResponse(
        WEB_ROOT / "chat.html",
        headers={
            "Content-Security-Policy": "default-src 'self'; "
            "style-src 'self' https://fonts.googleapis.com; "
            "font-src 'self' https://fonts.gstatic.com; "
            "frame-ancestors 'none'; base-uri 'none'; form-action 'self'",
        },
    )


@app.post("/query", response_model=QueryResponse)
def query_documents(
    request: QueryRequest, credentials: HTTPAuthorizationCredentials | None = Depends(bearer),
):
    question = request.query.strip()
    if not question:
        raise HTTPException(status_code=400, detail="Query cannot be empty")
    mode = current_mode()
    if mode == "sample":
        return demo_query(question, request.history)
    if mode != "rag":
        raise HTTPException(status_code=503, detail="Query mode is not configured")
    if os.getenv("VERCEL") or os.getenv("AGENTRAG_QUERY_TOKEN"):
        require_token("AGENTRAG_QUERY_TOKEN", credentials)
    if not os.getenv("GROQ_API_KEY") or not os.getenv("QDRANT_URL"):
        raise HTTPException(status_code=503, detail="Document query providers are not configured")

    from src.agent.graph import run_agent

    try:
        return run_agent(question, history=request.history)
    except Exception as exc:
        logger.warning("Query failed (%s)", type(exc).__name__)
        raise HTTPException(status_code=502, detail="The document query could not be completed") from None


def read_pdf_upload(file: UploadFile) -> bytes:
    name = file.filename or ""
    if not name.lower().endswith(".pdf") or "/" in name or "\\" in name or len(name) > 200:
        raise HTTPException(status_code=400, detail="A plain PDF filename is required")

    content = file.file.read(MAX_UPLOAD_BYTES + 1)
    if len(content) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="PDF exceeds 4 MiB")
    if not content.startswith(b"%PDF-"):
        raise HTTPException(status_code=400, detail="Invalid PDF file")
    return content


def private_research(response: Response, credentials: HTTPAuthorizationCredentials | None = Depends(bearer)):
    require_token("AGENTRAG_RESEARCH_TOKEN", credentials)
    response.headers["Cache-Control"] = "private, no-store"
    from src.api.research import research_index

    try:
        return research_index()
    except (OSError, ValueError) as exc:
        logger.warning("Research index unavailable (%s)", type(exc).__name__)
        raise HTTPException(status_code=503, detail="The research index is unavailable") from None


@app.get("/research/library")
def research_library(index=Depends(private_research)):
    return {"documents": index.documents}


@app.post("/research/query")
def research_query(request: QueryRequest, index=Depends(private_research)):
    question = request.query.strip()
    if not question:
        raise HTTPException(status_code=400, detail="Query cannot be empty")
    return index.answer(question, request.history)


@app.get("/library")
def library():
    return {"sample_documents": sample_catalog()}


@app.post("/pdf/text")
def read_pdf_text(file: UploadFile = File(...)):
    """Extract pages for a private browser library without indexing them."""
    content = read_pdf_upload(file)
    from src.ingestion.loader import DocumentLoader, InvalidPDF

    with TemporaryDirectory() as directory:
        path = Path(directory) / "upload.pdf"
        path.write_bytes(content)
        try:
            pages = DocumentLoader(directory).load_pdf(
                path, max_pages=120, max_chars=250_000, first_page=1,
            )
        except InvalidPDF as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from None
    if not pages:
        raise HTTPException(status_code=422, detail="This PDF has no selectable text. Use a PDF with a text layer.")
    return {"pages": [{"number": page.metadata["page"], "text": page.page_content} for page in pages]}


@app.post("/upload")
def upload_document(
    file: UploadFile = File(...),
    credentials: HTTPAuthorizationCredentials | None = Depends(bearer),
):
    if current_mode() != "rag":
        raise HTTPException(status_code=503, detail="PDF ingestion is unavailable in this mode")
    require_token("AGENTRAG_UPLOAD_TOKEN", credentials)
    content = read_pdf_upload(file)
    name = file.filename

    from src.ingestion.chunker import SemanticChunker
    from src.ingestion.embedder import QdrantEmbedder
    from src.ingestion.loader import DocumentLoader, InvalidPDF

    with TemporaryDirectory() as directory:
        path = Path(directory) / "upload.pdf"
        path.write_bytes(content)
        try:
            documents = DocumentLoader(directory).load_pdf(path, source=name, max_pages=150)
        except InvalidPDF as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from None
        chunks = SemanticChunker().chunk(documents)
        if not chunks:
            raise HTTPException(status_code=422, detail="PDF contains no extractable text")
        try:
            embedder = QdrantEmbedder()
            embedder.create_collection()
            embedder.embed_and_upload(chunks)
        except Exception as exc:
            logger.warning("PDF ingestion failed (%s)", type(exc).__name__)
            raise HTTPException(status_code=502, detail="The PDF could not be indexed") from None
    return {"message": f"Uploaded and ingested {name}", "chunks_created": len(chunks)}


@app.get("/health")
def health():
    return {"status": "healthy", "version": VERSION, "mode": current_mode()}
