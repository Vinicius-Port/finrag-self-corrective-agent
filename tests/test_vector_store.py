"""Unit tests for application settings and hybrid pgvector store."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from pgvector import Vector
from pydantic import ValidationError

from src.config import Settings
from src.retrieval.vector_store import (
    AsyncPgVectorStore,
    FinancialChunkCreate,
    HybridSearchResult,
    compute_rrf_score,
)


class _FakeCursor:
    """In-memory async cursor double recording SQL executions."""

    def __init__(
        self,
        fetchone_queue: list[dict[str, Any] | None] | None = None,
        fetchall_result: list[dict[str, Any]] | None = None,
    ) -> None:
        self.executed: list[tuple[str, Any]] = []
        self._fetchone_queue = list(fetchone_queue or [])
        self._fetchall_result = list(fetchall_result or [])

    async def execute(self, query: str, params: Any = None) -> None:
        self.executed.append((query, params))

    async def fetchone(self) -> dict[str, Any] | None:
        if not self._fetchone_queue:
            return None
        return self._fetchone_queue.pop(0)

    async def fetchall(self) -> list[dict[str, Any]]:
        return list(self._fetchall_result)


class _FakeConnection:
    """In-memory async connection double providing transaction and cursor contexts."""

    def __init__(self, cursor: _FakeCursor) -> None:
        self._cursor = cursor
        self.transaction_entered = 0

    @asynccontextmanager
    async def transaction(self) -> AsyncIterator[_FakeConnection]:
        self.transaction_entered += 1
        yield self

    @asynccontextmanager
    async def cursor(self, row_factory: Any = None) -> AsyncIterator[_FakeCursor]:
        yield self._cursor


class _FakePool:
    """In-memory async pool double wrapping a fake connection."""

    def __init__(self, connection: _FakeConnection) -> None:
        self._connection = connection
        self.open_calls = 0
        self.close_calls = 0

    @asynccontextmanager
    async def connection(self) -> AsyncIterator[_FakeConnection]:
        yield self._connection

    async def open(self) -> None:
        self.open_calls += 1

    async def close(self) -> None:
        self.close_calls += 1


def test_settings_defaults_and_database_url() -> None:
    """Verify safe local defaults and explicit DATABASE_URL override."""
    settings = Settings(_env_file=None)

    assert settings.postgres_user == "finrag"
    assert settings.postgres_port == 5432
    assert settings.embedding_dimension == 768
    assert settings.database_url == "postgresql://finrag:finrag_secret@localhost:5432/finrag_db"

    overridden = Settings(
        _env_file=None,
        database_url_override="postgresql://prod:secret@db.internal:5432/finrag",
    )
    assert overridden.database_url == "postgresql://prod:secret@db.internal:5432/finrag"


def test_settings_rejects_invalid_pool_bounds() -> None:
    """Ensure max pool size cannot be less than min pool size."""
    with pytest.raises(ValidationError):
        Settings(_env_file=None, db_pool_min_size=10, db_pool_max_size=2)


def test_compute_rrf_score_combinations() -> None:
    """Verify RRF score calculation across rank combinations."""
    assert compute_rrf_score(1, 1, rrf_k=60) == pytest.approx(2.0 / 61.0)
    assert compute_rrf_score(2, None, rrf_k=60) == pytest.approx(1.0 / 62.0)
    assert compute_rrf_score(None, 3, rrf_k=60) == pytest.approx(1.0 / 63.0)
    assert compute_rrf_score(None, None, rrf_k=60) == pytest.approx(0.0)
    assert compute_rrf_score(2, 2, rrf_k=60) > compute_rrf_score(1, None, rrf_k=60)


@pytest.mark.parametrize(
    ("vector_rank", "lexical_rank", "rrf_k"),
    [
        (1, 1, 0),
        (1, 1, -5),
        (0, 1, 60),
        (1, 0, 60),
    ],
)
def test_compute_rrf_score_invalid_inputs(
    vector_rank: int | None,
    lexical_rank: int | None,
    rrf_k: int,
) -> None:
    """Reject non-positive RRF constants and ranks below 1."""
    with pytest.raises(ValueError):
        compute_rrf_score(vector_rank, lexical_rank, rrf_k=rrf_k)


async def test_initialize_schema_executes_pgvector_hnsw_and_gin_ddl() -> None:
    """Verify schema initialization creates extension, table, HNSW, and GIN indexes."""
    cursor = _FakeCursor()
    connection = _FakeConnection(cursor)
    pool = _FakePool(connection)
    store = AsyncPgVectorStore(settings=Settings(_env_file=None), pool=pool)

    await store.initialize_schema()

    executed_sql = "\n".join(sql for sql, _ in cursor.executed)
    assert connection.transaction_entered == 1
    assert "CREATE EXTENSION IF NOT EXISTS vector;" in executed_sql
    assert "CREATE TABLE IF NOT EXISTS financial_chunks" in executed_sql
    assert "embedding vector(768) NOT NULL" in executed_sql
    assert "content_tsv tsvector GENERATED ALWAYS AS" in executed_sql
    assert "USING hnsw (embedding vector_cosine_ops)" in executed_sql
    assert "USING gin (content_tsv)" in executed_sql


async def test_insert_chunks_validates_dimensions_and_returns_ids() -> None:
    """Insert valid 768-d chunks and reject mismatched dimensions."""
    cursor = _FakeCursor(fetchone_queue=[{"id": 101}, {"id": 102}])
    connection = _FakeConnection(cursor)
    pool = _FakePool(connection)
    store = AsyncPgVectorStore(settings=Settings(_env_file=None), pool=pool)

    chunks = [
        FinancialChunkCreate(
            company="PETR4",
            period="3T24",
            page_number=12,
            content="Receita líquida consolidada atingiu R$ 129,6 bilhões no 3T24.",
            embedding=[0.01] * 768,
        ),
        FinancialChunkCreate(
            company="PETR4",
            period="3T24",
            page_number=13,
            content="EBITDA ajustado somou R$ 63,7 bilhões.",
            embedding=[0.02] * 768,
        ),
    ]

    inserted_ids = await store.insert_chunks(chunks)

    assert inserted_ids == [101, 102]
    assert connection.transaction_entered == 1
    assert len(cursor.executed) == 2
    assert isinstance(cursor.executed[0][1]["embedding"], Vector)

    assert await store.insert_chunks([]) == []

    invalid_chunk = FinancialChunkCreate(
        company="VALE3",
        period="3T24",
        page_number=1,
        content="Chunk inválido.",
        embedding=[0.1, 0.2, 0.3],
    )
    with pytest.raises(ValueError, match="does not match expected 768"):
        await store.insert_chunks([invalid_chunk])


async def test_hybrid_search_executes_rrf_cte_and_parses_results() -> None:
    """Execute hybrid search CTE with metadata filters and map typed results."""
    expected_score = compute_rrf_score(1, 2, rrf_k=60)
    cursor = _FakeCursor(
        fetchall_result=[
            {
                "id": 7,
                "company": "ITUB4",
                "period": "4T24",
                "page_number": 24,
                "content": "Índice de Basileia encerrou o trimestre em 16,5%.",
                "vector_rank": 1,
                "lexical_rank": 2,
                "rrf_score": expected_score,
            }
        ]
    )
    connection = _FakeConnection(cursor)
    pool = _FakePool(connection)
    store = AsyncPgVectorStore(settings=Settings(_env_file=None), pool=pool)

    results = await store.hybrid_search(
        query_text="Índice de Basileia 4T24",
        query_embedding=[0.05] * 768,
        top_k=5,
        candidate_pool_size=20,
        rrf_k=60,
        company="ITUB4",
        period="4T24",
    )

    assert len(results) == 1
    assert isinstance(results[0], HybridSearchResult)
    assert results[0].id == 7
    assert results[0].vector_rank == 1
    assert results[0].lexical_rank == 2
    assert results[0].rrf_score == pytest.approx(expected_score)

    executed_sql, executed_params = cursor.executed[0]
    assert "WITH vector_search AS" in executed_sql
    assert "lexical_search AS" in executed_sql
    assert "FULL OUTER JOIN lexical_search" in executed_sql
    assert "embedding <=> %(query_embedding)s::vector" in executed_sql
    assert "websearch_to_tsquery" in executed_sql
    assert "company = %(company)s" in executed_sql
    assert "period = %(period)s" in executed_sql
    assert isinstance(executed_params["query_embedding"], Vector)
    assert executed_params["candidate_pool_size"] == 20
    assert executed_params["top_k"] == 5
    assert executed_params["rrf_k"] == 60


async def test_hybrid_search_validation_errors() -> None:
    """Validate query parameters before running database queries."""
    pool = _FakePool(_FakeConnection(_FakeCursor()))
    store = AsyncPgVectorStore(settings=Settings(_env_file=None), pool=pool)

    with pytest.raises(ValueError, match="query_text"):
        await store.hybrid_search("   ", [0.1] * 768)

    with pytest.raises(ValueError, match="Query embedding dimension"):
        await store.hybrid_search("EBITDA", [0.1] * 10)

    with pytest.raises(ValueError, match="top_k"):
        await store.hybrid_search("EBITDA", [0.1] * 768, top_k=0)

    with pytest.raises(ValueError, match="candidate_pool_size"):
        await store.hybrid_search("EBITDA", [0.1] * 768, top_k=10, candidate_pool_size=5)

    with pytest.raises(ValueError, match="rrf_k"):
        await store.hybrid_search("EBITDA", [0.1] * 768, rrf_k=0)


async def test_store_context_manager_lifecycle() -> None:
    """Manage internal pool open/close while preserving externally injected pools."""
    external_pool = _FakePool(_FakeConnection(_FakeCursor()))
    external_store = AsyncPgVectorStore(settings=Settings(_env_file=None), pool=external_pool)

    async with external_store:
        assert external_store.pool is external_pool

    assert external_pool.open_calls == 0
    assert external_pool.close_calls == 0

    internal_pool = MagicMock()
    internal_pool.open = AsyncMock()
    internal_pool.close = AsyncMock()

    with patch("src.retrieval.vector_store.AsyncConnectionPool", return_value=internal_pool):
        managed_store = AsyncPgVectorStore(settings=Settings(_env_file=None))
        async with managed_store:
            internal_pool.open.assert_awaited_once()
        internal_pool.close.assert_awaited_once()
