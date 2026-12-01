# DevGuide

## Project Overview

DevGuide is a local developer documentation assistant built with Retrieval-Augmented Generation (RAG). You upload `.pdf`, `.md`, or `.txt` files through a FastAPI server, a separate background worker indexes them into Supabase PostgreSQL + `pgvector`, and you can ask natural-language questions to receive answers grounded in your documents with source citations.

## Tech Stack

- **Python** (3.11+)
- **FastAPI** (with Uvicorn and Swagger UI)
- **Supabase PostgreSQL / `pgvector`** (document metadata, job status, and vector search)
- **Supabase Storage** (private bucket for original uploaded files)
- **Google Gemini** (text embeddings and grounded answer generation)

## Features

- **Document uploads:** Validates `.pdf`, `.md`, and `.txt` files, rejects duplicates, and stores originals in private Supabase Storage.
- **Asynchronous ingestion:** The API stores the original file, queues it for processing, and returns `202 Accepted`. A separate worker extracts, chunks, embeds, and indexes the document.
- **Semantic search:** Vector similarity search (`POST /api/v1/retrieve`) returns matching passages from indexed documents.
- **Grounded answers with citations:** Question answering (`POST /api/v1/query`) cites sources as `[S1]`, `[S2]` or abstains when relevant context is missing.

## Prerequisites

- **Python 3.11+**
- A **Supabase** project
- A **Google Gemini** API key

## Setup

1. Create and activate a virtual environment:

   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   ```

2. Install requirements:

   ```bash
   pip install -r requirements.txt
   ```

3. Run [`supabase/schema.sql`](supabase/schema.sql) in the **Supabase Dashboard → SQL Editor**.

4. Create a private Storage bucket named `devguide-documents` in **Supabase Dashboard → Storage** (keep **Public bucket** off).

5. Copy `.env.example` to `.env` and configure the required credentials (`SUPABASE_DB_URL`, `SUPABASE_URL`, `SUPABASE_SERVICE_ROLE_KEY`, and `GEMINI_API_KEY`):

   ```bash
   cp .env.example .env
   ```

## Running the Application

Run the API server and the ingestion worker in two separate terminals (with `.venv` activated in each):

**Terminal 1 — API Server:**

```bash
uvicorn app.main:app --host 127.0.0.1 --port 8000
```

**Terminal 2 — Ingestion Worker:**

```bash
python -m worker.main
```

## Usage

1. Open Swagger UI at `http://127.0.0.1:8000/docs`.
2. Upload a file (for example, `sample_docs/quickstart.md`) using `POST /api/v1/documents` and note the returned document `id`.
3. Check `GET /api/v1/documents/{document_id}` until `ingestion_status` changes from `queued` / `processing` to `ready`.
4. Ask a question using `POST /api/v1/query` (for example, `{"question": "How do I start the API server?"}`) to get a cited answer.

## API Endpoints

| Endpoint | Purpose |
|---|---|
| `GET /healthz` | Liveness check |
| `GET /readyz` | PostgreSQL readiness check |
| `POST /api/v1/documents` | Upload a document and queue it for indexing (`202 Accepted`) |
| `GET /api/v1/documents` | List documents and their ingestion status |
| `GET /api/v1/documents/{document_id}` | Get metadata and status for a document |
| `POST /api/v1/documents/{document_id}/retry` | Retry a `failed` document |
| `DELETE /api/v1/documents/{document_id}` | Delete a document, its chunks, and its stored file |
| `POST /api/v1/retrieve` | Semantic search without answer generation |
| `POST /api/v1/query` | Question answering with source citations or abstention |

## Limitations

- **Local execution:** Both the API and worker run locally and are not deployed.
- **No authentication or multi-tenancy:** All requests share a single knowledge base.
- **No OCR:** Image-only PDFs cannot be extracted and will fail ingestion.
