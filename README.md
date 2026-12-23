# AgentRAG

AgentRAG is a FastAPI service for asking questions about PDFs. Its LangGraph workflow rewrites questions, routes multi-hop queries, combines Qdrant vector search with BM25, reviews the evidence, and returns an answer with references to retrieved pages. Jina reranking is optional.

## Try the API

Open `/` for the chat interface, `/docs` for Swagger UI, or `GET /health` for the running mode. Submit a question to `POST /query`:

```json
{"query": "What is the returns window?"}
```

On Vercel, the default **sample** mode searches a bundled support handbook, returns policy, and shipping guide with deterministic keyword matching. It needs no external credentials. Open **Documents** in the chat to view the three sample PDFs or add text-based PDFs of your own, up to 4 MiB apiece. The server extracts text for the browser to save the original file and readable pages locally. The **My PDFs** option searches saved pages and returns matching excerpts with page references. Chat history and uploads remain available in the same browser until its site data is cleared. For hosted vector search and generated answers, use **rag** mode.

## Run the document pipeline

Use Python 3.10 or later. Start Qdrant locally with `docker compose up -d qdrant`, then run:

```bash
python -m pip install -r requirements.txt
python ingest.py
python -m uvicorn src.api.main:app --reload
```

Before running these commands, create `.env` with the values shown below and put text-based PDFs in `data/documents/`. Ingestion creates the collection if necessary and preserves existing points. Identical chunks with the same source and page reuse their IDs. Removing or replacing a document's old chunks requires a collection maintenance operation.

| Variable | Purpose |
| --- | --- |
| `AGENTRAG_MODE` | `rag` for the document pipeline or `sample` for the bundled examples. |
| `GROQ_API_KEY` | Required for RAG questions. |
| `GROQ_MODEL` | Optional Groq model with JSON mode. Defaults to `openai/gpt-oss-20b`. |
| `QDRANT_URL` | Example for local development `http://localhost:6333`. Use the HTTPS endpoint of your Qdrant deployment on Vercel. |
| `QDRANT_API_KEY` | Required for authenticated Qdrant deployments. |
| `QDRANT_COLLECTION` | Defaults to `agentrag_docs`. The named dense vector uses 384 dimensions. |
| `JINA_API_KEY` | Enables hosted reranking. Without it the fused retrieval order is used. |
| `AGENTRAG_QUERY_TOKEN` | Required for RAG queries on Vercel. When set locally, it also enables query authentication there. |
| `AGENTRAG_UPLOAD_TOKEN` | Enables authenticated PDF uploads in RAG mode. |
| `CORS_ORIGINS` | Optional comma-separated allowlist for external frontends. |

Set tokens in the environment and send them as `Authorization: Bearer <token>`. Uploads accept a multipart field named `file`, with a maximum of 4 MiB and 150 pages. Scanned documents need local OCR before ingestion. A separate local OCR helper is available if you install EasyOCR.

On Vercel, link a project using the FastAPI preset. For the full pipeline, configure the RAG environment variables and populate your hosted Qdrant collection before running production smoke tests. The first RAG request on a fresh worker can download the BGE embedding model to temporary storage.

## Private research library

Build the backend's private text index from an authorized local PDF directory:

```bash
python build_research_index.py /path/to/documents
```

The index records original file names and page numbers, and is excluded from Git. Set `AGENTRAG_RESEARCH_TOKEN` to a secret in the server environment, then open **Documents → Research PDFs** and enter the key. The backend returns matching passages and citations from the prepared index. Matching uses BM25 and document titles, with recent questions for follow-ups. Set the server-side `GROQ_API_KEY` to generate answers from the matched passages. `GROQ_MODEL` defaults to `openai/gpt-oss-20b`. The backend validates citation IDs and shows matched excerpts when generation is unavailable. The build does not copy the original PDF files. Pass `--ocr` if Tesseract is available and the corpus contains scanned pages.

For Git-based Vercel deployments, upload the generated index to the linked private Blob store at `research/index.json`. The server uses the local index when available and loads the private blob on Vercel. Keep the source PDFs and index outside the public repository.

## Tests

```bash
python -m pip install -r requirements.txt pytest
python -m pytest -q
```

The suite covers LangGraph routing, API and Qdrant integration, authenticated ingestion, and application behavior for direct and retrieved-text prompt injection. Groq responses and embedding outputs are simulated. Production model behavior needs a separate run with real provider credentials and representative test documents. `requirements-evaluation.txt` provides the optional RAGAS dependencies. Supply your own reference questions and answers before reporting evaluation scores.

## Private Google workspace

The `/workspace` page supports Google sign-in, private PDF upload and download,
page-aware chunking, local word and character text vectors, and Groq answers over
a selected document. Workspace indexing runs without an external model download.
Original PDFs and their indexes are stored in private Vercel Blob under the
verified Google account's workspace. The current chat lasts for the page session.

Configure these server variables to enable the workspace:

- `GOOGLE_CLIENT_ID`: a Google OAuth **Web application** client with the site
  origin under **Authorized JavaScript origins**. Register the app in Google
  Auth Platform first. The Google client secret is unnecessary for this flow.
- `WORKSPACE_SESSION_SECRET`: a randomly generated server-side secret.
- `BLOB_READ_WRITE_TOKEN` or `BLOB_STORE_ID` with Vercel OIDC: a linked private
  Blob store.
- `GROQ_API_KEY`: enables generated answers. Without it, matching excerpts are
  returned. Only snippets relevant to a question are sent to Groq.

`WORKSPACE_PUBLIC_ORIGIN` overrides the default production origins (`https://tryagentrag.vercel.app` and `https://agentrag-kappa.vercel.app`). The upload
endpoint accepts selectable-text PDFs up to 4 MiB and 100 pages.
