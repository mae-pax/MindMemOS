"""Entity shrink must recall property memories through the caller's visibility scope.

Regression: shrink called PropertyRecall with only ``entity_id`` (filters=None), which took a
reader shortcut filtering on entity_id + status alone, so a project-shared entity disclosed other
users' private property values.
"""

from typing import Any

import pytest
from mindmemos.components.memory_modeling.schema import TemporalEntity
from mindmemos.components.memory_modeling.schema.temporal_entity import PropertyEntry
from mindmemos.components.searcher.schema._entity_shrink import schema_search_entity_local_shrink
from mindmemos.components.text import SparseVectorEncoder, TextPreprocessor
from mindmemos.config import TextProcessingConfig
from mindmemos.typing.llm import EmbeddingResponse
from mindmemos.typing.memory import MemoryRequestContext, SearchFilter, build_visibility_scope
from mindmemos.typing.memory_db import MemoryDbSearchResult

TEXT = TextProcessingConfig(
    bm25_use_spacy_lemma=False, spacy_en_model="missing_en_model", spacy_zh_model="missing_zh_model", sparse_hash_dim=128
)
BOB = MemoryRequestContext(request_id="r", account_id="a", project_id="p", api_key_uuid="k", user_id="bob")


class RecordingReader:
    """Every memory read records the filter it was given; the unscoped shortcut is a failure."""

    def __init__(self) -> None:
        self.filters: list[SearchFilter | None] = []
        self.unscoped_calls: list[str] = []

    async def search_entity_property_memories(self, ctx, **kwargs) -> MemoryDbSearchResult:
        self.unscoped_calls.append("dense")
        return MemoryDbSearchResult(query="", hits=[], total=0)

    async def search_entity_property_memories_sparse(self, ctx, **kwargs) -> MemoryDbSearchResult:
        self.unscoped_calls.append("sparse")
        return MemoryDbSearchResult(query="", hits=[], total=0)

    async def search_dense(self, ctx, req, *, query_vector) -> MemoryDbSearchResult:
        self.filters.append(req.filters)
        return MemoryDbSearchResult(query=req.query, hits=[], total=0)

    async def search_sparse(self, ctx, req, *, indices, values) -> MemoryDbSearchResult:
        self.filters.append(req.filters)
        return MemoryDbSearchResult(query=req.query, hits=[], total=0)


class FakeEmbed:
    async def embed(self, task: str, text: Any, **kwargs) -> EmbeddingResponse:
        texts = text if isinstance(text, list) else [text]
        return EmbeddingResponse(embeddings=[[1.0, 0.0, 0.0, 0.0] for _ in texts])


def _entity_with_many_properties() -> TemporalEntity:
    entity = TemporalEntity(entity_id="ent-alice", name="Alice", entity_type="person", auto_create_properties=False)
    entity._properties = {
        f"fact_{i}": [PropertyEntry(timestamp="2026-08-01", value=f"value {i}", uid=f"u{i}")] for i in range(12)
    }
    return entity


def _contains_visibility_guard(sf: SearchFilter | None, guard: SearchFilter) -> bool:
    if sf is None:
        return False
    if sf == guard:
        return True
    return any(isinstance(c, SearchFilter) and _contains_visibility_guard(c, guard) for c in [*sf.must, *sf.should])


@pytest.mark.asyncio
async def test_shrink_recalls_property_memories_through_the_visibility_scope() -> None:
    reader = RecordingReader()
    scope = SearchFilter(must=[build_visibility_scope(BOB)])

    await schema_search_entity_local_shrink(
        _entity_with_many_properties(),
        "what does alice earn",
        {},
        db_reader=reader,
        ctx=BOB,
        embed_client=FakeEmbed(),
        text_preprocessor=TextPreprocessor(TEXT),
        sparse_encoder=SparseVectorEncoder(TEXT),
        top_m=3,
        memory_filters=scope,
    )

    assert reader.unscoped_calls == []
    assert reader.filters, "shrink performed no property recall"
    guard = build_visibility_scope(BOB)
    assert all(_contains_visibility_guard(f, guard) for f in reader.filters)
