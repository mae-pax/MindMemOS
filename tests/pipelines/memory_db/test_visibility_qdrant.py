"""Visibility scope evaluated by a real Qdrant engine (in-memory), not the Python evaluator.

The engine's in-memory ``_memory_matches_filter`` and Qdrant disagree on edge cases (e.g.
``MatchExcept`` on a missing field), so the visibility contract is pinned here end to end:
payloads are written through the production mapper and read back through ``MemoryDbReader``.
"""

from datetime import UTC, datetime
from types import SimpleNamespace

import pytest
import pytest_asyncio
from mindmemos.config.app import QdrantConfig
from mindmemos.infra.db.qdrant import QdrantStore
from mindmemos.mappers.db import to_memory_point
from mindmemos.pipelines.memory_db.reader import MemoryDbReader
from mindmemos.typing.memory import MemoryRequestContext, MemoryWrite, SearchFilter, build_visibility_scope
from qdrant_client import AsyncQdrantClient

PROJECT = "proj-vis"


def _ctx(user_id: str | None) -> MemoryRequestContext:
    return MemoryRequestContext(
        request_id="00000000-0000-0000-0000-000000000001",
        account_id="acc",
        project_id=PROJECT,
        api_key_uuid="key",
        user_id=user_id,
    )


def _write(memory_id: str, *, user_id: str | None, visibility: str) -> MemoryWrite:
    return MemoryWrite(
        memory_id=memory_id,
        account_id="acc",
        project_id=PROJECT,
        api_key_uuid="key",
        user_id=user_id,
        visibility=visibility,
        content=memory_id,
        mem_type="fact",
        mem_extract_type="vanilla",
        mem_extract_version="test",
        created_at=datetime(2026, 8, 1, tzinfo=UTC),
    )


IDS = {
    "alice_private": "00000000-0000-0000-0000-0000000000a1",
    "alice_shared": "00000000-0000-0000-0000-0000000000a2",
    "ownerless_private": "00000000-0000-0000-0000-0000000000a3",
    "legacy_no_visibility": "00000000-0000-0000-0000-0000000000a4",
}


@pytest_asyncio.fixture
async def reader():
    client = AsyncQdrantClient(location=":memory:")
    store = QdrantStore(QdrantConfig(url="http://unused", vector_size=4), client=client)
    await store.ensure_schema()
    writes = [
        _write(IDS["alice_private"], user_id="alice", visibility="user"),
        _write(IDS["alice_shared"], user_id="alice", visibility="project"),
        _write(IDS["ownerless_private"], user_id=None, visibility="user"),
    ]
    points = [to_memory_point(w) for w in writes]
    legacy = to_memory_point(_write(IDS["legacy_no_visibility"], user_id="carol", visibility="project"))
    legacy.payload.pop("visibility", None)
    await store.upsert_memories([*points, legacy])
    try:
        yield MemoryDbReader(clients=SimpleNamespace(qdrant=store, neo4j=SimpleNamespace()))
    finally:
        await client.close()


async def _visible(reader: MemoryDbReader, caller: str | None) -> set[str]:
    ctx = _ctx(caller)
    memories, _ = await reader.list_memories(ctx, filters=SearchFilter(must=[build_visibility_scope(ctx)]), limit=50)
    names = {v: k for k, v in IDS.items()}
    return {names[m.memory_id] for m in memories}


@pytest.mark.asyncio
async def test_other_user_sees_shared_and_legacy_but_no_private(reader) -> None:
    assert await _visible(reader, "bob") == {"alice_shared", "legacy_no_visibility"}


@pytest.mark.asyncio
async def test_owner_sees_own_private(reader) -> None:
    assert await _visible(reader, "alice") == {"alice_private", "alice_shared", "legacy_no_visibility"}


@pytest.mark.asyncio
async def test_anonymous_caller_sees_no_private(reader) -> None:
    assert await _visible(reader, None) == {"alice_shared", "legacy_no_visibility"}
