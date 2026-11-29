# FinRAG Self-Corrective Agent

Production-oriented **Self-Corrective Retrieval-Augmented Generation (Self-RAG)** architecture for financial filings and earnings reports, built with **PostgreSQL + `pgvector`**, **LangGraph**, **Docling**, **FastAPI**, and **MLflow**.

> **Build Status:** **Stage 1 (Hybrid Data & Retrieval Layer)** is implemented and unit-tested. Stages 2–5 are actively being built incrementally following the architecture below.

---

## Why Self-Corrective & Hybrid RAG for Financial Documents?

Standard linear RAG pipelines frequently fail on financial reports (10-K, ITR, DFP, earnings releases) for three reasons:
1. **Semantic search misses exact identifiers:** Dense embeddings capture intent (*"operating profitability"* $\leftrightarrow$ *"EBITDA"*), but struggle with exact tickers (`PETR4`, `ITUB4`), fiscal periods (`3T24`), accounting standards (`CPC 06`), and footnote numbers.
2. **Naive chunking breaks financial tables:** Plain PDF text extractors scramble multi-column income statements and balance sheets.
3. **Unchecked generation hallucinates numbers:** Without relevance grading and query rewriting loops, poor retrieval leads directly to fabricated financial figures.

This repository addresses those failure modes with **hybrid retrieval (HNSW + GIN fused via Reciprocal Rank Fusion)**, **cross-encoder reranking**, and a **cyclic LangGraph self-correction loop** with page-level citations and MLflow observability.

---

## System Architecture

```mermaid
flowchart TD
    subgraph Offline["Offline Ingestion Pipeline (Stage 2)"]
        PDF["Financial PDFs"] --> Parser["Docling Layout & Table Parser"]
        Parser --> Chunker["Structure-Aware Chunker + Page Metadata"]
        Chunker --> Embedder["SentenceTransformers (768-d Embeddings)"]
        Embedder --> PG[("PostgreSQL 16 + pgvector\nHNSW + GIN tsvector")]
    end

    subgraph Online["Online Query & Self-Corrective Agent (Stages 1, 3, 4, 5)"]
        User["Client Request"] --> API["FastAPI (/query, /ingest, /health)"]
        API --> Retrieve["retrieve: Hybrid Search (HNSW + GIN + RRF)"]
        PG <--> Retrieve
        Retrieve --> Rerank["Cross-Encoder Reranker (top-k)"]
        Rerank --> Grade["grade_documents (Structured Output)"]
        Grade -->|"Irrelevant & retries < 2"| Rewrite["rewrite_query"]
        Rewrite --> Retrieve
        Grade -->|"Relevant (or max retries)"| Generate["generate (Page & Document Citations)"]
        Generate --> API
    end

    Online -.->|"Traces, Faithfulness, Latency"| MLflow["MLflow Tracking Server"]
```

---

## Stage 1: Hybrid Data & Retrieval Layer (Implemented)

The persistence and retrieval foundation is implemented in [`src/config.py`](src/config.py) and [`src/retrieval/vector_store.py`](src/retrieval/vector_store.py):

### 1. Typed Fail-Fast Configuration (`src/config.py`)
- Built with `pydantic-settings` (`BaseSettings`) and `@lru_cache` (`get_settings()`).
- Validates PostgreSQL connection bounds (`db_pool_max_size >= db_pool_min_size`), port ranges, and `fts_language` via strict regex (`^[a-z_]+$`) before DDL interpolation.
- Computes URL-safe PostgreSQL DSNs (`database_url`) while allowing direct `DATABASE_URL` overrides for cloud deployments.

### 2. Async Connection Pooling & Dual-Index Schema (`src/retrieval/vector_store.py`)
- **`psycopg` v3 + `AsyncConnectionPool`**: Configured with `open=False` lifecycle control and dependency injection (`_owns_pool` tracking) so FastAPI `lifespan` or unit tests can inject pools cleanly. Every pooled connection registers `pgvector` codecs via `register_vector_async`.
- **`financial_chunks` Schema**:
  - `embedding vector(768)` indexed with **HNSW** (`vector_cosine_ops`, `m = 16`, `ef_construction = 64`) for low-latency approximate nearest-neighbor cosine search.
  - `content_tsv tsvector GENERATED ALWAYS AS (to_tsvector(..., content)) STORED` indexed with **GIN** for PostgreSQL Full-Text Search (`websearch_to_tsquery` + `ts_rank_cd`).
  - Composite B-tree index on `(company, period)` for selective metadata filtering.

### 3. Single-CTE Reciprocal Rank Fusion (RRF)
Rather than normalizing incompatible cosine distances and `ts_rank_cd` scores, `AsyncPgVectorStore.hybrid_search` executes independent `vector_search` and `lexical_search` CTEs directly against `financial_chunks` (preserving HNSW and GIN index plans) and combines them via `FULL OUTER JOIN`:

$$\text{RRF}(d) = \frac{1}{k + \text{rank}_{\text{vector}}(d)} + \frac{1}{k + \text{rank}_{\text{lexical}}(d)}, \quad k = 60$$

Results are returned as validated Pydantic models (`HybridSearchResult`) preserving `vector_rank`, `lexical_rank`, `rrf_score`, and document/page metadata.

---

## Repository Structure

```text
finrag-self-corrective-agent/
├── docker/
│   └── init.sql                 # Enables pgvector extension on first DB boot
├── src/
│   ├── __init__.py
│   ├── config.py                # Typed pydantic-settings configuration
│   └── retrieval/
│       ├── __init__.py
│       └── vector_store.py      # Async pgvector + GIN FTS + RRF repository
├── tests/
│   └── test_vector_store.py     # Unit tests (config, RRF math, DDL, CTE queries)
├── .env.example                 # Environment variable template
├── .gitignore
├── docker-compose.yml           # PostgreSQL 16 (pgvector) + MLflow server
├── pyproject.toml               # uv / PEP 621 dependencies, Ruff & Pytest config
└── README.md
```

---

## Implementation Roadmap

| Stage | Scope | Target Modules | Status |
| :--- | :--- | :--- | :--- |
| **1. Hybrid Vector Store** | Typed config, `pgvector` HNSW + GIN `tsvector`, RRF hybrid search | `src/config.py`, `src/retrieval/vector_store.py` | **Implemented** |
| **2. Ingestion & Reranking** | Docling PDF/table extraction, structure-aware chunking, Cross-Encoder reranker | `src/ingestion/parser.py`, `src/ingestion/chunker.py`, `src/retrieval/reranker.py` | Planned |
| **3. Self-RAG Agent** | LangGraph cyclic state machine (`retrieve`, `grade_documents`, `rewrite_query`, `generate`) | `src/agent/state.py`, `src/agent/nodes.py`, `src/agent/graph.py` | Planned |
| **4. Production API** | Async FastAPI service with `/ingest`, `/query`, `/health` and Pydantic schemas | `src/api/schemas.py`, `src/api/main.py` | Planned |
| **5. Evaluation & LLMOps** | Faithfulness, Answer Relevance & latency tracking in MLflow | `src/evaluation/eval_pipeline.py` | Planned |

---

## Local Quickstart

### Prerequisites
- Python `>= 3.11`
- [`uv`](https://docs.astral.sh/uv/)
- Docker & Docker Compose

### Setup & Verification

```bash
# 1. Configure environment variables
cp .env.example .env

# 2. Start PostgreSQL (pgvector) and MLflow containers
docker compose up -d

# 3. Install dependencies into .venv
uv sync

# 4. Run unit tests and linter
uv run pytest -v
uv run ruff check .
```
