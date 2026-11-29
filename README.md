# DevGuide — Developer Documentation RAG Assistant

DevGuide is a locally run, single-process Retrieval-Augmented Generation (RAG) API built with FastAPI and demonstrated through Swagger UI (`/docs`). It indexes `.pdf`, `.md`, and `.txt` technical documentation and answers natural-language questions with `[S1]`, `[S2]` source citations or explicit abstention when relevant context is missing.

> **Local API + Hosted External Services:**
> The FastAPI application itself runs locally on `127.0.0.1:8000` and is **not deployed**. Persistence and model inference use hosted **Supabase** (PostgreSQL + `pgvector` and private Supabase Storage) and the **Google Gemini Developer API** over HTTPS/TLS.

## Technology Stack

- **API & Interface:** FastAPI with synchronous `def` route handlers, Uvicorn, and Swagger UI (`/docs`)
- **Database & Vector Search:** Hosted Supabase PostgreSQL (`psycopg` v3, `psycopg_pool`, `pgvector`) storing `documents` and `document_chunks` (`extensions.vector(1536)` with cosine HNSW index)
- **Original File Storage:** Private Supabase Storage bucket (`devguide-documents`) via the official `supabase` Python client
- **Embeddings & Generation:** Google Gemini Developer API via `google-genai`
  - Embeddings: `gemini-embedding-001` (1536 dimensions, `RETRIEVAL_DOCUMENT` / `RETRIEVAL_QUERY`, manually L2-normalized)
  - Generation: `gemini-3.5-flash-lite` (configured via `GEMINI_CHAT_MODEL`)
- **Document Extraction:** PyMuPDF (`pymupdf`) for PDFs (1-based page numbers) and strict UTF-8 decoding for Markdown and TXT

---

## Architecture

### Ingestion Flow (`POST /api/v1/documents`)

1. **Upload and validation:** Streams the uploaded file up to `MAX_UPLOAD_MB` (10 MB default), validates filename safety, checks the extension (`.pdf`, `.md`, `.txt`), verifies file content consistency/UTF-8 encoding, and computes the raw bytes SHA-256 hash.
2. **Duplicate detection:** Checks `documents.content_sha256` in PostgreSQL and returns `409 Conflict` before uploading a duplicate object to Storage.
3. **Private Supabase Storage upload:** Generates a document UUID and server-controlled object key (`<document_uuid>/<safe_filename>`) and uploads the original bytes to the private `devguide-documents` bucket.
4. **Extraction, chunking, and Gemini embeddings:** Extracts text (per-page for PDFs, UTF-8 text for Markdown/TXT), splits into overlapping character chunks (`CHUNK_SIZE=1000`, `CHUNK_OVERLAP=150`), and embeds chunks in batches (`EMBEDDING_BATCH_SIZE=64`) using `gemini-embedding-001` with `RETRIEVAL_DOCUMENT` and manual L2 normalization.
5. **PostgreSQL persistence:** Inserts the `documents` metadata row (including `storage_path`) and all `document_chunks` vector rows in a single PostgreSQL transaction. If a post-upload step or database write fails, DevGuide performs best-effort cleanup of the uploaded Storage object.

### Retrieval & Query Flow (`POST /api/v1/retrieve` & `POST /api/v1/query`)

1. **Query embedding & pgvector cosine retrieval:** Validates `question` and `top_k` (`1..10`, default `5`), embeds the question using `gemini-embedding-001` (`RETRIEVAL_QUERY`, L2-normalized), and queries `document_chunks` using the `pgvector` cosine distance operator (`<=>`), filtering to `distance <= MAX_COSINE_DISTANCE` (`0.70`).
   - `POST /api/v1/retrieve` returns these matches and raw geometric cosine distances directly without calling the generation model.
2. **Abstention & bounded context assembly:** In `POST /api/v1/query`, if zero chunks pass the `0.70` cosine-distance threshold, DevGuide immediately returns a fixed abstention response (`"abstained": true`) without calling Gemini generation. Otherwise, it sorts matches by distance ascending and formats `[S1]`, `[S2]` source blocks up to `MAX_CONTEXT_CHARS` (`12000`), escaping XML-special characters inside `<documentation_context>`.
3. **Gemini answer generation & citation validation:** Calls `gemini-3.5-flash-lite` via `client.models.generate_content()` with strict grounding instructions. Non-abstention responses are validated to ensure they contain valid `[Sn]` citations matching included sources; structured `sources` metadata is returned independently from application records.

### Endpoints

| Endpoint | Purpose |
|---|---|
| `GET /healthz` | Process liveness check |
| `GET /readyz` | PostgreSQL readiness check (`SELECT 1`), without calling Gemini |
| `POST /api/v1/documents` | Validate, upload original to Storage, extract, chunk, embed, and persist |
| `GET /api/v1/documents` | List indexed documents |
| `GET /api/v1/documents/{document_id}` | Retrieve document metadata by UUID |
| `DELETE /api/v1/documents/{document_id}` | Delete database record/chunks (`ON DELETE CASCADE`) and Storage object |
| `POST /api/v1/retrieve` | Semantic retrieval without generation |
| `POST /api/v1/query` | Grounded answer with `[Sn]` citations or abstention |

---

## Setup

### Prerequisites

- **Python 3.11+** (required by `fastapi`, `google-genai`, `pydantic-settings`, `pymupdf`, `python-multipart`, and `supabase`)
- A **Supabase** project
- A **Google Gemini** API key

### 1. Create and Activate a Virtual Environment

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 2. Install Runtime Dependencies

```bash
pip install -r requirements.txt
```

### 3. Configure Supabase Database & Private Storage

1. Create a project in the [Supabase Dashboard](https://supabase.com/dashboard).
2. Open **SQL Editor**, paste the contents of [`supabase/schema.sql`](supabase/schema.sql), and run it once to enable `vector`, create `documents` and `document_chunks` (`extensions.vector(1536)`), enable RLS, and create the cosine HNSW index.
3. Open **Storage** → **New bucket**, name it `devguide-documents`, and leave **Public bucket** **OFF** (keep it private).

### 4. Configure Environment Variables

Copy `.env.example` to `.env` and populate your credentials (never commit `.env`):

```bash
cp .env.example .env
```

Set the required service and model configuration in `.env`:

- `SUPABASE_DB_URL`: PostgreSQL connection string from **Supabase Dashboard → Connect** (percent-encode reserved password characters if present)
- `SUPABASE_URL`: Project URL from **Supabase Dashboard → Project Settings → API**
- `SUPABASE_SERVICE_ROLE_KEY`: Backend-only `service_role` key from **Supabase Dashboard → Project Settings → API**
- `SUPABASE_STORAGE_BUCKET`: `devguide-documents`
- `GEMINI_API_KEY`: Your Google Gemini Developer API key
- Model & RAG defaults (already pre-populated in `.env.example`):
  - `GEMINI_EMBEDDING_MODEL=gemini-embedding-001`
  - `GEMINI_CHAT_MODEL=gemini-3.5-flash-lite`
  - `CHUNK_SIZE=1000`, `CHUNK_OVERLAP=150`, `EMBEDDING_BATCH_SIZE=64`
  - `DEFAULT_TOP_K=5`, `MAX_TOP_K=10`, `MAX_COSINE_DISTANCE=0.70`
  - `MAX_UPLOAD_MB=10`, `MAX_CONTEXT_CHARS=12000`

### 5. Start the Local Server

```bash
uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Open Swagger UI at `http://127.0.0.1:8000/docs`.

### 6. Demo Walkthrough in Swagger UI (`/docs`)

1. **Check health & readiness:** Execute `GET /healthz` (`200 OK`) and `GET /readyz` (`200 OK` with `{"status": "ready", "checks": {"postgres": "ok"}}`).
2. **Upload a sample document:** Expand `POST /api/v1/documents`, upload `sample_docs/quickstart.md`, and note the returned document `id`.
3. **Retrieve relevant chunks:** Expand `POST /api/v1/retrieve` and submit `{"question": "How do I start the API server?", "top_k": 5}` to inspect matched chunks and raw cosine distances (`<= 0.70`).
4. **Ask a grounded question & check citations:** Expand `POST /api/v1/query` with `{"question": "How do I start the API server?", "top_k": 5}`. Verify `abstained: false`, `[S1]`-style citations in `answer`, and matching `sources` metadata.
5. **Test abstention:** Call `POST /api/v1/query` with an out-of-scope question such as `{"question": "What is the automated database backup schedule?", "top_k": 5}`. Verify `abstained: true`, `retrieved_count: 0`, and `sources: []`.
6. **Delete the document:** Expand `DELETE /api/v1/documents/{document_id}` with the `id` from step 2 and execute it to remove the PostgreSQL rows (`ON DELETE CASCADE`) and the object from `devguide-documents`.

---

## Honest Limitations

- FastAPI itself is **not deployed**; it runs locally for demonstration.
- There is no custom frontend; Swagger UI (`/docs`) is the only interface.
- There is no authentication or multi-tenancy; all requests share one knowledge base.
- Document ingestion is synchronous inside the HTTP request; there is no background worker or message queue.
- OCR is not supported; image-only PDFs are rejected.
- Supported file types are limited to `.pdf`, `.md`, and `.txt`.
- Runtime availability and latency depend on hosted Supabase services and Google Gemini API availability and rate limits.
- Any prior local SQLite/ChromaDB data is not migrated automatically; documents must be uploaded through the API.
