"""Asynchronous PostgreSQL vector store with pgvector and full-text hybrid search."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Self

from pgvector import Vector
from pgvector.psycopg import register_vector_async
from psycopg import AsyncConnection
from psycopg.rows import dict_row
from psycopg_pool import AsyncConnectionPool
from pydantic import BaseModel, Field

from src.config import Settings, get_settings


class FinancialChunkCreate(BaseModel):
    """Input payload for persisting a financial document chunk."""

    company: str = Field(min_length=1, max_length=255)
    period: str = Field(min_length=1, max_length=64)
    page_number: int = Field(ge=1)
    content: str = Field(min_length=1)
    embedding: list[float]


class HybridSearchResult(BaseModel):
    """Ranked result returned from hybrid vector and lexical retrieval."""

    id: int
    company: str
    period: str
    page_number: int
    content: str
    vector_rank: int | None = None
    lexical_rank: int | None = None
    rrf_score: float


def compute_rrf_score(
    vector_rank: int | None,
    lexical_rank: int | None,
    rrf_k: int = 60,
) -> float:
    """Compute Reciprocal Rank Fusion score from optional retrieval ranks."""
    if rrf_k <= 0:
        raise ValueError("rrf_k must be positive.")
    if vector_rank is not None and vector_rank < 1:
        raise ValueError("vector_rank must be greater than or equal to 1.")
    if lexical_rank is not None and lexical_rank < 1:
        raise ValueError("lexical_rank must be greater than or equal to 1.")

    score = 0.0
    if vector_rank is not None:
        score += 1.0 / (rrf_k + vector_rank)
    if lexical_rank is not None:
        score += 1.0 / (rrf_k + lexical_rank)
    return score


class AsyncPgVectorStore:
    """Asynchronous repository managing pgvector embeddings and GIN full-text search."""

    def __init__(
        self,
        settings: Settings | None = None,
        pool: AsyncConnectionPool[Any] | None = None,
    ) -> None:
        self._settings = settings or get_settings()
        self._owns_pool = pool is None
        self._pool = pool or AsyncConnectionPool(
            conninfo=self._settings.database_url,
            min_size=self._settings.db_pool_min_size,
            max_size=self._settings.db_pool_max_size,
            open=False,
            configure=self._configure_connection,
        )

    @property
    def pool(self) -> AsyncConnectionPool[Any]:
        """Return the underlying asynchronous connection pool."""
        return self._pool

    @staticmethod
    async def _configure_connection(conn: AsyncConnection[Any]) -> None:
        """Register pgvector codecs on newly created connections."""
        await register_vector_async(conn)

    async def open(self) -> None:
        """Open the managed connection pool."""
        if self._owns_pool:
            await self._pool.open()

    async def close(self) -> None:
        """Close the managed connection pool."""
        if self._owns_pool:
            await self._pool.close()

    async def __aenter__(self) -> Self:
        await self.open()
        return self

    async def __aexit__(self, exc_type: object, exc_val: object, exc_tb: object) -> None:
        await self.close()

    def _validate_embedding_dimension(self, embedding: Sequence[float], label: str) -> None:
        expected = self._settings.embedding_dimension
        if len(embedding) != expected:
            raise ValueError(
                f"{label} embedding dimension {len(embedding)} does not match expected {expected}."
            )

    async def initialize_schema(self) -> None:
        """Create the vector extension, financial_chunks table, and HNSW/GIN indexes."""
        dim = self._settings.embedding_dimension
        fts_lang = self._settings.fts_language
        ddl_statements = (
            "CREATE EXTENSION IF NOT EXISTS vector;",
            f"""
            CREATE TABLE IF NOT EXISTS financial_chunks (
                id BIGSERIAL PRIMARY KEY,
                company VARCHAR(255) NOT NULL,
                period VARCHAR(64) NOT NULL,
                page_number INTEGER NOT NULL CHECK (page_number >= 1),
                content TEXT NOT NULL,
                embedding vector({dim}) NOT NULL,
                content_tsv tsvector GENERATED ALWAYS AS (
                    to_tsvector('{fts_lang}', content)
                ) STORED,
                created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
            );
            """,
            """
            CREATE INDEX IF NOT EXISTS idx_financial_chunks_embedding_hnsw
                ON financial_chunks
                USING hnsw (embedding vector_cosine_ops)
                WITH (m = 16, ef_construction = 64);
            """,
            """
            CREATE INDEX IF NOT EXISTS idx_financial_chunks_content_tsv_gin
                ON financial_chunks
                USING gin (content_tsv);
            """,
            """
            CREATE INDEX IF NOT EXISTS idx_financial_chunks_company_period
                ON financial_chunks (company, period);
            """,
        )

        async with self._pool.connection() as conn, conn.transaction(), conn.cursor() as cur:
            for statement in ddl_statements:
                await cur.execute(statement)

    async def insert_chunks(self, chunks: Sequence[FinancialChunkCreate]) -> list[int]:
        """Persist financial chunks and return their database identifiers."""
        if not chunks:
            return []

        for idx, chunk in enumerate(chunks):
            self._validate_embedding_dimension(chunk.embedding, f"Chunk[{idx}]")

        query = """
            INSERT INTO financial_chunks (company, period, page_number, content, embedding)
            VALUES (%(company)s, %(period)s, %(page_number)s, %(content)s, %(embedding)s)
            RETURNING id;
        """

        inserted_ids: list[int] = []
        async with (
            self._pool.connection() as conn,
            conn.transaction(),
            conn.cursor(row_factory=dict_row) as cur,
        ):
            for chunk in chunks:
                await cur.execute(
                    query,
                    {
                        "company": chunk.company,
                        "period": chunk.period,
                        "page_number": chunk.page_number,
                        "content": chunk.content,
                        "embedding": Vector(chunk.embedding),
                    },
                )
                row = await cur.fetchone()
                if row is not None:
                    inserted_ids.append(int(row["id"]))
        return inserted_ids

    async def hybrid_search(
        self,
        query_text: str,
        query_embedding: Sequence[float],
        top_k: int = 5,
        candidate_pool_size: int = 20,
        rrf_k: int = 60,
        company: str | None = None,
        period: str | None = None,
    ) -> list[HybridSearchResult]:
        """Execute hybrid cosine vector and full-text search fused via RRF."""
        if not query_text.strip():
            raise ValueError("query_text must not be empty.")
        self._validate_embedding_dimension(query_embedding, "Query")
        if top_k < 1:
            raise ValueError("top_k must be greater than or equal to 1.")
        if candidate_pool_size < top_k:
            raise ValueError("candidate_pool_size must be greater than or equal to top_k.")
        if rrf_k <= 0:
            raise ValueError("rrf_k must be positive.")

        filter_clauses: list[str] = []
        params: dict[str, Any] = {
            "query_text": query_text,
            "query_embedding": Vector(list(query_embedding)),
            "fts_language": self._settings.fts_language,
            "candidate_pool_size": candidate_pool_size,
            "rrf_k": rrf_k,
            "top_k": top_k,
        }

        if company is not None:
            filter_clauses.append("company = %(company)s")
            params["company"] = company
        if period is not None:
            filter_clauses.append("period = %(period)s")
            params["period"] = period

        vector_where = f"WHERE {' AND '.join(filter_clauses)}" if filter_clauses else ""
        lexical_conditions = [
            *filter_clauses,
            "content_tsv @@ websearch_to_tsquery(%(fts_language)s::regconfig, %(query_text)s)",
        ]
        lexical_where = f"WHERE {' AND '.join(lexical_conditions)}"

        query = f"""
            WITH vector_search AS (
                SELECT
                    id,
                    ROW_NUMBER() OVER (
                        ORDER BY embedding <=> %(query_embedding)s::vector ASC
                    ) AS rank
                FROM financial_chunks
                {vector_where}
                ORDER BY embedding <=> %(query_embedding)s::vector ASC
                LIMIT %(candidate_pool_size)s
            ),
            lexical_search AS (
                SELECT
                    id,
                    ROW_NUMBER() OVER (
                        ORDER BY ts_rank_cd(
                            content_tsv,
                            websearch_to_tsquery(%(fts_language)s::regconfig, %(query_text)s)
                        ) DESC
                    ) AS rank
                FROM financial_chunks
                {lexical_where}
                ORDER BY ts_rank_cd(
                    content_tsv,
                    websearch_to_tsquery(%(fts_language)s::regconfig, %(query_text)s)
                ) DESC
                LIMIT %(candidate_pool_size)s
            ),
            rrf_fusion AS (
                SELECT
                    COALESCE(v.id, l.id) AS id,
                    v.rank AS vector_rank,
                    l.rank AS lexical_rank,
                    (
                        COALESCE(1.0 / (%(rrf_k)s + v.rank), 0.0)
                        + COALESCE(1.0 / (%(rrf_k)s + l.rank), 0.0)
                    ) AS rrf_score
                FROM vector_search v
                FULL OUTER JOIN lexical_search l ON v.id = l.id
            )
            SELECT
                fc.id,
                fc.company,
                fc.period,
                fc.page_number,
                fc.content,
                r.vector_rank,
                r.lexical_rank,
                r.rrf_score::double precision AS rrf_score
            FROM rrf_fusion r
            INNER JOIN financial_chunks fc ON fc.id = r.id
            ORDER BY r.rrf_score DESC, r.vector_rank ASC NULLS LAST, r.lexical_rank ASC NULLS LAST
            LIMIT %(top_k)s;
        """

        async with self._pool.connection() as conn, conn.cursor(row_factory=dict_row) as cur:
            await cur.execute(query, params)
            rows = await cur.fetchall()

        return [HybridSearchResult.model_validate(row) for row in rows]
