# DevGuide

## What is DevGuide?

DevGuide is a local developer documentation assistant built with FastAPI and Retrieval-Augmented Generation (RAG). Upload `.pdf`, `.md`, or `.txt` files, let DevGuide index them in the background, and ask natural-language questions to get grounded answers with source citations.

## Tech Stack

- **Python** (3.11+)
- **FastAPI** & **Uvicorn**
- **Supabase PostgreSQL** with `pgvector`
- **Supabase Storage** (private bucket)
- **Google Gemini** (embeddings and answer generation)

## Features

- Upload `.pdf`, `.md`, and `.txt` documentation with duplicate detection and asynchronous indexing.
- Semantic search across indexed document chunks (`POST /api/v1/retrieve`).
- Question answering with source citations (`[S1]`, `[S2]`) and automatic abstention when relevant context is missing (`POST /api/v1/query`).
- Document management endpoints to list, inspect, retry, and delete documents.

## Setup

1. Create and activate a Python virtual environment:

   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   ```

2. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

3. Set up the database in **Supabase Dashboard → SQL Editor** by running [`supabase/schema.sql`](supabase/schema.sql).

4. Create a private Storage bucket named `devguide-documents` in **Supabase Dashboard → Storage** (keep **Public bucket** turned off).

5. Copy `.env.example` to `.env` and fill in `SUPABASE_DB_URL`, `SUPABASE_URL`, `SUPABASE_SERVICE_ROLE_KEY`, and `GEMINI_API_KEY`:

   ```bash
   cp .env.example .env
   ```

## Run

```bash
uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Interactive API documentation (Swagger UI) is available at `http://127.0.0.1:8000/docs`.

## API Endpoints

| Endpoint | Description |
|---|---|
| `GET /healthz` | Liveness check |
| `GET /readyz` | PostgreSQL readiness check |
| `POST /api/v1/documents` | Upload a document for asynchronous indexing |
| `GET /api/v1/documents` | List all documents and their status |
| `GET /api/v1/documents/{document_id}` | Get metadata and status for a document |
| `POST /api/v1/documents/{document_id}/retry` | Retry a `failed` document |
| `DELETE /api/v1/documents/{document_id}` | Delete a document, its chunks, and its stored file |
| `POST /api/v1/retrieve` | Semantic search across indexed chunks |
| `POST /api/v1/query` | Ask a question and receive a cited answer |
