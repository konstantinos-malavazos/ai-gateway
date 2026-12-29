"""Integration tests for the intent repository against a real Postgres+pgvector.

Proves the SQL that a fake cannot: the age prune's ``WHERE created_at < now() - interval``, and the
search returning the row for the incoming value even past its ``LIMIT`` (F8). Skipped
automatically when no DB is reachable, so the suite stays green without one (it runs in CI's
pgvector service and against local ``docker compose``).
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from datetime import UTC, datetime, timedelta
from uuid import uuid4

import pytest
import pytest_asyncio
from pgvector import Vector
from psycopg_pool import AsyncConnectionPool

from gateway.adapters.intent_repository import _SEARCH_SQL, PgVectorIntentRepository
from gateway.adapters.repository import create_cache_pool
from gateway.config import get_settings
from gateway.domain.models import ExtractedIntent, IntentEntry

pytestmark = pytest.mark.integration


@pytest_asyncio.fixture
async def pool() -> AsyncIterator[AsyncConnectionPool]:
    """A real pool with a truncated ``intent_entries``; skips the test if the DB is unreachable.

    Yields the pool itself (not a repo) because the verifying SELECT below needs its own connection.
    """
    settings = get_settings()
    pool = create_cache_pool(settings.conninfo)
    try:
        await pool.open(wait=True, timeout=5.0)
    except Exception as exc:  # noqa: BLE001 — any connect failure means "no DB", so skip
        await pool.close()
        pytest.skip(f"no reachable Postgres+pgvector: {exc}")
    try:
        async with pool.connection() as conn:
            await conn.execute("TRUNCATE intent_entries")
        yield pool
    finally:
        await pool.close()


def _entry(created_at: datetime, dim: int) -> IntentEntry:
    """A minimal intent row; the embedding is irrelevant to the age prune, so use zeros."""
    return IntentEntry(
        id=uuid4(),
        canonical_prompt="what is the capital of {country}",
        response="(paris)",
        model_used="test-model",
        embedding=[0.0] * dim,
        parameters=[],
        created_at=created_at,
    )


async def test_prune_removes_stale_keeps_fresh(pool: AsyncConnectionPool) -> None:
    settings = get_settings()
    repo = PgVectorIntentRepository(pool)

    now = datetime.now(UTC)
    await repo.store(_entry(now - timedelta(hours=48), settings.embedding_dim))  # stale
    await repo.store(_entry(now, settings.embedding_dim))  # fresh

    deleted = await repo.prune_older_than(86400.0)  # 24 h
    assert deleted == 1

    # Verify the survivor by direct SELECT, not search(): both rows carry a zero embedding and
    # cosine distance on a zero vector is NaN, so search would misbehave.
    async with pool.connection() as conn, conn.cursor() as cur:
        await cur.execute("SELECT count(*) FROM intent_entries")
        row = await cur.fetchone()
    assert row is not None and row[0] == 1


async def test_search_returns_the_row_for_the_incoming_value_past_the_limit(
    pool: AsyncConnectionPool,
) -> None:
    """More values stored than ``limit``: the matching row is still returned (D57)."""
    settings = get_settings()
    repo = PgVectorIntentRepository(pool)
    embedding = [1.0] + [0.0] * (settings.embedding_dim - 1)

    words = ["hello", "goodbye", "cat", "dog", "sun", "moon", "tree"]  # oldest first
    now = datetime.now(UTC)
    for age, word in enumerate(reversed(words)):
        await repo.store(
            IntentEntry(
                id=uuid4(),
                canonical_prompt="translate {str} to spanish",
                response=f"<{word}>",
                model_used="test-model",
                embedding=embedding,
                parameters=[word],
                created_at=now - timedelta(minutes=age),
            )
        )

    # Every word, not just one: three of the seven would come back by luck.
    for word in words:
        intent = ExtractedIntent(canonical="translate {str} to spanish", parameters=[word])
        candidates = await repo.search(embedding, intent, threshold=0.9, limit=3)
        assert f"<{word}>" in [c.response for c in candidates]
        assert {c.canonical_prompt for c in candidates} == {intent.canonical}


async def test_search_uses_the_vector_index(pool: AsyncConnectionPool) -> None:
    """A second ORDER BY key on the nearest-rows query would silently disable HNSW (D57)."""
    params = {
        "canonical": "x",
        "parameters": ["y"],
        "query": Vector([1.0] + [0.0] * (get_settings().embedding_dim - 1)),
        "threshold": 0.9,
        "limit": 5,
    }
    async with pool.connection() as conn, conn.cursor() as cur:
        await cur.execute("SET LOCAL enable_seqscan = off")  # the table is empty; ask "can it?"
        await cur.execute(b"EXPLAIN " + _SEARCH_SQL.encode(), params)
        plan = "\n".join(row[0] for row in await cur.fetchall())
    assert "intent_entries_embedding_hnsw" in plan
