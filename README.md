# Enterprise Hybrid RAG Search

An enterprise search and grounded question-answering backend built with Django, PostgreSQL (`pgvector` + full-text search), a Cohere-compatible reranker, and DeepSeek. It indexes 9 workplace data sources — Slack, Gmail, Confluence, Linear, Google Drive, Jira, HubSpot, GitHub, and Fireflies — and exposes retrieval (`/api/search/`) and citation-backed RAG answers (`/api/ask/`). The repo includes an ingestion pipeline, four retrieval strategies, and a reproducible retrieval/LLM-judge benchmark suite.

## Architecture & Design Decisions

```text
Corpus files
  └─ ingest_dataset ──> Document (source_type, external_id)
        └─ Celery ingest_document_task
              ├─ tiktoken chunking (500 tokens, 50 overlap, context prefix)
              ├─ 1536-dim embeddings
              └─ DocumentChunk (embedding + English tsvector)

Query
  ├─ vector search  (pgvector cosine distance, HNSW index)
  ├─ keyword search (PostgreSQL websearch query + ts_rank)
  └─> RRF fusion (k=60) ─> rerank top candidates ─> top-K chunks
                                                        │
                                     grounded prompt + numbered passages
                                                        │
                                 DeepSeek answer with inline [n] citations
```

- **Two-stage retrieval.** Vector and keyword search run independently; their chunk rankings are fused with Reciprocal Rank Fusion (`RRF_K=60`). `hybrid_rerank` then sends the top candidates (default 20) to a Cohere-compatible `/rerank` endpoint and keeps the top-K.
- **Framework separation.** `core_ai/` holds reusable AI logic: chunking, DeepSeek client, prompt/citation parsing, reranker, retrieval metrics, and the LLM judge. `apps/` holds Django models, views, serializers, tasks, and commands. `core_ai/embeddings.py` is the one module that reads Django settings (embedding width and credentials).
- **Corpus isolation.** Ingestion uses corpus folder/split names only for file discovery. They are never written to `Document` fields, chunk content, or LLM context; evaluation files in the corpus root are explicitly skipped.
- **Document-level evaluation.** Retrieval returns chunks, but benchmark metrics deduplicate by `Document.external_id` while preserving each document's best-ranked chunk.
- **Telemetry.** Every orchestrated search writes a `SearchLog` row with strategy, status (`success` / `degraded` / `error`), latency, result count, and retrieved chunk IDs.
- **Grounded generation.** The prompt only allows numbered context passages; inline citations such as `[1]` are parsed back to source chunks. If retrieval returns zero chunks, the LLM is not called.

## Tech Stack

| Layer | Technology |
|---|---|
| Language | Python 3.12 |
| Web framework | Django 5.2, Django REST Framework |
| API docs | drf-spectacular (OpenAPI, Swagger UI) |
| Database | PostgreSQL 16 + `pgvector`, GIN index on `tsvector` |
| Async ingestion | Celery + Redis |
| AI transport | OpenAI Python SDK (DeepSeek / AvalAI-compatible), `httpx` for reranking |
| Chunking | `tiktoken` (`cl100k_base`) |
| Testing | pytest, pytest-django |

## Dataset Preparation & Database Design

### Dataset & Corpus Cleaning

`reduced_corpus/` is the self-contained corpus slice used by the project:

```text
reduced_corpus/
├── core/          # 9 source-type directories: confluence, fireflies, github,
│                  # gmail, google_drive, hubspot, jira, linear, slack
├── filler/        # same 9 source-type directories
├── top_level/     # 3 standalone Markdown/plain-text documents
├── questions.jsonl        # 500 evaluation questions (never ingested)
├── extra_questions.jsonl  # additional questions (never ingested)
├── manifest.json          # corpus manifest (never ingested)
└── uuid_index_filtered.json  # UUID-to-path index (never ingested)
```

Ingesting this corpus produces **2,873 completed documents → 10,284 chunks**: 2,870 UUID-keyed source documents plus 3 top-level text documents stored as `other`.

**Document normalization**

- Each source JSON file supplies `dataset_doc_uuid` (stored as `Document.external_id`), `title_field_name`, and `content_field_names`.
- Titles and content fields are stringified deterministically: lists are newline-joined, dictionaries are JSON-serialized with sorted keys, and missing values become empty strings. Content fields are joined with blank lines; documents without a UUID or non-empty content are skipped with a warning.
- The top-level `.md`/`.txt` documents use the file name as `external_id`, a cleaned file-stem title, and source type `other`.
- The source type comes from the directory name when it matches one of the 9 supported sources; unknown directories fall back to `other`.

**Anti-leakage and data hygiene**

- **Corpus discovery only:** the `core/` / `filler/` / `top_level/` split and file paths are used solely to locate files. They are never stored on `Document` or `DocumentChunk`, never added to chunk text, and never reach the LLM. The only chunk context prefix is `[source_type] title\n`, derived from stored document fields.
- **Evaluation isolation:** ingestion walks only `core/`, `filler/`, and `top_level/`. Root-level evaluation files (`questions.jsonl`, `extra_questions.jsonl`, `manifest.json`, `uuid_index_filtered.json`) are explicitly ignored and logged as non-corpus files, keeping retrieval benchmarks unbiased.
- **Tokenizer safety:** chunking uses `tiktoken` with `disallowed_special=()`, so literal special-token strings such as `<|endoftext|>` in Slack messages are treated as ordinary text instead of raising.
- **Idempotent re-ingestion:** documents are upserted on the natural key `(source_type, external_id)`, and existing chunks are deleted and rebuilt atomically in one transaction. `--skip-completed` makes resume runs skip documents already marked `completed`, avoiding redundant embedding work; Celery ingestion tasks retry up to 3 times with backoff.
- **Chunking:** the default `recursive` strategy splits at paragraph/sentence/word boundaries within a 500-token budget and 50-token overlap; `fixed` token windows are also supported. Every stored chunk fits the same embedding budget.

### Database & Indexing Design

PostgreSQL 16 with the `pgvector` extension (enabled by `apps/documents/migrations/0001_enable_vector.py`) stores both dense vectors and native English full-text search data.

**`Document`** (`apps/documents/models.py`)

- Fields: `source_type` (9 sources + `other`), `external_id` (max 512), `title` (max 1024), `content`, `metadata` JSON, `ingestion_status` (`pending` / `processing` / `completed` / `failed`, indexed), `error_message`, `created_at`, `updated_at`.
- Constraint: unique `(source_type, external_id)` (`uniq_document_source_external`) — the ingestion natural key.
- Indexes: `source_type`, `created_at`, and a GIN index on `metadata`.

**`DocumentChunk`** (`apps/documents/models.py`)

- Fields: `document` FK (cascade, `related_name="chunks"`), `chunk_index`, `content`, `search_vector` (`SearchVectorField`), `token_count`, `embedding` (`VectorField(dimensions=1536)`), `metadata` JSON, `created_at`.
- Constraint: unique `(document, chunk_index)` (`uniq_chunk_document_index`).
- **HNSW vector index** `chunk_embedding_hnsw` (`m=16`, `ef_construction=64`, `vector_cosine_ops`) for cosine-distance nearest-neighbor search.
- **GIN full-text index** `chunk_search_vector_gin` on the stored `tsvector`. Ingestion populates it with `SearchVector("content", config="english")`; keyword retrieval uses PostgreSQL `websearch_to_tsquery` semantics and ranks with `ts_rank`.
- `EMBEDDING_DIMENSIONS=1536` controls the vector width. Changing it requires a new migration because the column dimension is fixed in the database schema.

**`SearchLog`** (`apps/search/models.py`)

- Fields: `query`, `strategy` (indexed), `status` (`success` / `degraded` / `error`), `results_count`, `latency_ms`, `retrieved_chunk_ids` JSON list, `filters` JSON, `created_at` (indexed).
- Ordering: newest first. Every orchestrated search writes one row, including degraded reranker fallbacks and errors, giving an auditable latency/strategy trail.
- Retrieval only reads completed documents; vector search uses the HNSW index, keyword search uses the GIN `tsvector` index, and hybrid strategies fuse rankings at the chunk-ID level before optional reranking.

## Benchmark Results

Measured over a **100-question slice** (`qst_0001`–`qst_0100`) of the 500-question evaluation set, against the indexed **2,873-document / 10,284-chunk** corpus. Top-K = 5. Generated by `manage.py evaluate_rag`; stored in `eval_results/benchmark.md` and `eval_results/benchmark.json`.

### Retrieval Strategies

| Strategy | Recall@5 | MRR | NDCG@5 | Mean Latency | P50 Latency | P95 Latency | Fallback Rate |
|---|---:|---:|---:|---:|---:|---:|---:|
| `vector` | 0.8600 | 0.7908 | 0.8082 | 962.9 ms | 993.8 ms | 1438.7 ms | 0.0% |
| `keyword` | 0.8700 | 0.7548 | 0.7837 | 95.2 ms | 91.7 ms | 129.2 ms | 0.0% |
| `hybrid` | 0.9300 | 0.8667 | 0.8829 | 790.3 ms | 741.5 ms | 1077.5 ms | 0.0% |
| **`hybrid_rerank`** | **0.9900** | **0.9833** | **0.9850** | 1757.7 ms | 1578.0 ms | 2373.7 ms | 0.0% |

`hybrid_rerank` is the default strategy. Across the 100 questions, 98 gold documents ranked #1, one ranked #3, and one was missed.

### Generation Evaluation

`hybrid_rerank` context + DeepSeek answer + LLM-as-a-Judge, **100/100 questions scored**, 0 judge parse errors.

| Metric | Mean (1–5) | Score Distribution |
|---|---:|---|
| Faithfulness | 4.97 | 97 × 5, 3 × 4 |
| Answer Relevance | 4.97 | 99 × 5, 1 × 2 |
| Citation Accuracy | 4.98 | 98 × 5, 2 × 4 |

| Usage / Latency | Mean |
|---|---:|
| Retrieval latency | 309.5 ms |
| LLM latency | 1541.8 ms |
| End-to-end latency | 1858.3 ms (P95 3595 ms) |
| Prompt tokens | 2517.4 |
| Completion tokens | 249.1 |
| Total tokens | 2766.5 |

### Evaluation Scope & Caveats

- **Basic-question slice.** `--limit 100` covers only the first 100 `basic` single-hop questions. Multi-hop, constrained, conflicting-information, high-level, and `info_not_found` questions live later in the 500-question set; the full corpus contains 30 questions with empty `expected_doc_ids` that score 0.0 by definition.
- **Warm-cache latency.** The 1.86 s generation total reuses reranker results cached during the retrieval pass. A cold production `/api/ask/` request is estimated at **~3.3 s mean** and **~5.7 s P95**.
- **Self-judging bias.** The generator and judge are both `deepseek-v4-flash`; the 4.97–4.98 scores should be read as “no systematic generation failure,” not an unbiased absolute quality measure. 95/100 answers scored a perfect 5/5/5.

## Production Hardening & Engineering Highlights

- **Graceful reranker degradation.** Reranker timeouts, network errors, malformed responses, and HTTP 5xx fall back to RRF order and are recorded as `degraded` in `SearchLog`; HTTP 4xx configuration errors propagate. The evaluation harness additionally paces requests (1 s default) and retries HTTP 429 with exponential backoff.
- **Zero-context guard.** If retrieval returns no chunks, `answer_question` skips the LLM entirely and returns a grounded “no context” message with zero token usage.
- **PostgreSQL FTS correctness.** `SearchRank` wraps the stored column with `F("search_vector")` so term positions are preserved, and results below `1e-9` are filtered to reject PostgreSQL's `float4` epsilon (~`1e-20`) false positives.
- **Tokenizer safety.** Chunking uses `tiktoken` with `disallowed_special=()` so corpus text containing literal special-token strings (e.g. `<|endoftext|>` in Slack messages) is encoded as ordinary text.
- **Ingestion resilience.** Celery tasks retry up to 3 times with backoff/jitter, mark documents `failed` with a bounded error message, replace chunks atomically on re-ingestion, and support resumable runs with `--skip-completed`.
- **Operational endpoints.** `/api/health/` verifies PostgreSQL and Redis availability and returns `503` when either is down.

## API Reference

All endpoints are JSON over HTTP. Authentication and permissions are currently disabled on the search/ask views; place the service behind your gateway/auth layer before exposing it publicly.

| Endpoint | Method | Purpose |
|---|---|---|
| `/api/search/` | POST | Retrieve ranked chunks without generation |
| `/api/ask/` | POST | Generate a grounded answer with citations |
| `/api/schema/` | GET | OpenAPI schema (drf-spectacular) |
| `/api/docs/` | GET | Swagger UI |
| `/api/health/` | GET | Database + Redis health probe |

Request fields for both POST endpoints:

| Field | Type | Default / limits |
|---|---|---|
| `query` | string | required, max 1000 chars |
| `strategy` | enum | `vector`, `keyword`, `hybrid`, `hybrid_rerank`; default `hybrid_rerank` |
| `top_k` | integer | search: 1–50; ask: 1–20; default 5 |
| `source_types` | list | optional filter over the 9 source types |

### `POST /api/search/`

```bash
curl -s http://localhost:8000/api/search/ \
  -H 'Content-Type: application/json' \
  -d '{"query":"payment retry limit","strategy":"keyword","top_k":2}'
```

Example (content truncated):

```json
{
  "query": "payment retry limit",
  "strategy": "keyword",
  "latency_ms": 69,
  "fallback_used": false,
  "total_results": 2,
  "results": [
    {
      "chunk_id": 188,
      "document_id": 31,
      "external_id": "dsid_9762ad5c4f7b45e3af5dda76b48752e4",
      "source_type": "confluence",
      "title": "ADR-014: Hosted overload error taxonomy (customer-facing)",
      "content": "[confluence] ADR-014 ...",
      "score": 0.4083941,
      "rank": 1
    }
  ]
}
```

### `POST /api/ask/`

```bash
curl -s http://localhost:8000/api/ask/ \
  -H 'Content-Type: application/json' \
  -d '{"query":"What are the default upload and request size limits for multipart uploads?","strategy":"hybrid_rerank","top_k":5}'
```

Example (abridged; generated during the benchmark run):

```json
{
  "query": "What are the default upload and request size limits for multipart uploads?",
  "answer": "The default limits are **10 MiB per file** and **50 MiB per total request** [1][2]. The multipart implementation also defaults to **20 parts maximum** [2].",
  "strategy": "hybrid_rerank",
  "model": "deepseek-flash",
  "fallback_used": false,
  "citations": [
    {
      "citation_index": 1,
      "chunk_id": 1542,
      "document_id": 284,
      "external_id": "dsid_ae068ee4aa9640159427cd941bef0238",
      "source_type": "github",
      "title": "add multipart/form-data handling, strict content-type validation, and payload limit enforcement for API tool/file inputs",
      "score": 0.92566115
    }
  ],
  "sources": [
    {
      "chunk_id": 1542,
      "document_id": 284,
      "external_id": "dsid_ae068ee4aa9640159427cd941bef0238",
      "source_type": "github",
      "title": "add multipart/form-data handling, strict content-type validation, and payload limit enforcement for API tool/file inputs",
      "content": "[github] add multipart/form-data handling ...",
      "score": 0.92566115,
      "rank": 1
    }
  ],
  "usage": {
    "prompt_tokens": 2411,
    "completion_tokens": 138,
    "total_tokens": 2549
  },
  "latency_ms": {
    "retrieval": 295,
    "llm": 1894,
    "total": 2199
  }
}
```

`/api/ask/` returns `503` on LLM timeout and `502` on LLM provider failure, with `{"detail": "..."}`. Invalid request fields return DRF `400` validation errors.

## Quickstart & Local Setup

**Prerequisites:** Python 3.12, Docker (for PostgreSQL 16 + pgvector and Redis 7), and API credentials for the embedding, rerank, and DeepSeek endpoints.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

cp .env.example .env
# Edit .env: set DATABASE_URL/REDIS_URL, embedding + rerank + DeepSeek credentials.

docker compose up -d db redis
python manage.py migrate

# Place the prepared corpus under reduced_corpus/ (or pass --path).
# Fast local sample: synchronous ingestion of 50 documents.
python manage.py ingest_dataset --limit 50 --sync

# Full synchronous ingestion; re-runnable and resumable.
python manage.py ingest_dataset --sync --skip-completed

python manage.py runserver
```

For asynchronous ingestion, start Redis and a worker instead of using `--sync`:

```bash
celery -A config worker -l info
python manage.py ingest_dataset --skip-completed
```

Key environment variables (see `.env.example`):

| Variable | Purpose |
|---|---|
| `DATABASE_URL` | PostgreSQL connection string |
| `REDIS_URL`, `CELERY_BROKER_URL`, `CELERY_RESULT_BACKEND` | Django cache and Celery |
| `EMBEDDING_DIMENSIONS` | pgvector width; changing it requires a new migration |
| `OPENAI_API_KEY`, `OPENAI_BASE_URL`, `OPENAI_EMBEDDING_MODEL` | OpenAI-compatible embedding provider |
| `RERANK_API_KEY`, `RERANK_BASE_URL`, `RERANK_MODEL`, `RERANK_TIMEOUT_SECONDS` | Cohere-compatible reranker |
| `DEEPSEEK_API_KEY`, `DEEPSEEK_BASE_URL`, `DEEPSEEK_MODEL` | Answer generation |
| `LLM_TEMPERATURE`, `LLM_MAX_TOKENS`, `LLM_TIMEOUT_SECONDS` | Generation defaults |
| `RRF_K` | Reciprocal Rank Fusion constant (default 60) |
| `SECRET_KEY`, `DEBUG`, `ALLOWED_HOSTS` | Django settings |

`RERANK_API_KEY` falls back to `OPENAI_API_KEY`, which in turn falls back to `AVALAI_API_KEY`; `AVALAI_API_URL` is also supported as an embedding base-URL fallback.

## Testing & Evaluation

```bash
# Full mocked suite: 230 tests, no live external API calls.
.venv/bin/python -m pytest -q

# Validate the OpenAPI schema.
.venv/bin/python manage.py spectacular --validate

# Retrieval smoke run (5 questions).
.venv/bin/python manage.py evaluate_rag --limit 5

# Full retrieval benchmark over the default 500-question file.
.venv/bin/python manage.py evaluate_rag

# Retrieval + LLM-as-a-Judge generation evaluation (100 questions).
.venv/bin/python manage.py evaluate_rag --limit 100 --eval-generation --gen-limit 100
```

`evaluate_rag` caches query embeddings per question, reuses reranker results during generation evaluation, paces provider calls, and writes `eval_results/benchmark.json` plus the README-ready `eval_results/benchmark.md`. Results above were produced with `--limit 100 --eval-generation --gen-limit 100`.

## Project Structure

```text
.
├── config/                         # Django settings, root URLs, Celery app
├── core_ai/                        # AI modules (mostly framework-free)
│   ├── chunking.py                 # tiktoken fixed/recursive chunking
│   ├── embeddings.py               # OpenAI-compatible embedding provider
│   ├── llm.py                      # DeepSeek client + provider abstraction
│   ├── prompts.py                  # grounded RAG prompt + citation parsing
│   ├── reranker.py                 # Cohere-compatible HTTP reranker
│   ├── eval_metrics.py             # Recall@K, MRR, NDCG@K, latency stats
│   └── eval_judge.py               # LLM-as-a-Judge evaluator
├── apps/
│   ├── documents/                  # models, ingestion task, ingest_dataset command
│   └── search/                     # retrieval engine, API, SearchLog,
│                                   # evaluate_rag command, tests
├── eval_results/benchmark.md       # tracked benchmark summary
├── eval_results/benchmark.json     # machine-readable output (gitignored)
├── reduced_corpus/                 # corpus + questions.jsonl (provisioned separately)
├── docker-compose.yml              # PostgreSQL/pgvector + Redis
├── requirements.txt
├── pytest.ini
└── .env.example
```

## Roadmap / Future Improvements

- **Stratified evaluation** across the full 500 questions, covering semantic, reasoning, constrained, conflicting-information, and unanswerable categories.
- **Cross-model or human judge** to mitigate self-judging bias and improve score calibration.
- **Streaming responses** for `/api/ask/` to reduce perceived latency.
- **Full-stack Docker Compose**: extend the current database/Redis services with the Django app and Celery worker; add API authentication and rate limiting for deployment.
