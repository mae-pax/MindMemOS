"""T12: default-time validity — expired memories leave default results.

Layer 1: engines' shared scope adds "validate window covers now"
(valid_from absent-or-past AND validate_to absent-or-future).
Layer 2 (safety net): SearchFinalFilter drops any candidate whose
validate_to already passed — this also protects engines whose recall
paths bypass the scope builder (schema multi-hop).
"""

from datetime import UTC, datetime, timedelta

import pytest

from mindmemos.components.searcher.final_filter import SearchFinalFilter
from mindmemos.pipelines.search.default import _request_filter as default_request_filter
from mindmemos.pipelines.search.vanilla.engine import _request_filter as vanilla_request_filter
from mindmemos.typing.memory import (
    FieldCondition,
    MemoryRequestContext,
    SearchFilter,
)
from mindmemos.typing.service import MemorySearchItem, SearchPipelineInput


def make_context() -> MemoryRequestContext:
    return MemoryRequestContext(
        request_id="req-1",
        account_id="acc-1",
        project_id="proj-1",
        api_key_uuid="key-1",
        user_id="alice",
    )


def conditions(tree: SearchFilter | None) -> list[FieldCondition]:
    out: list[FieldCondition] = []
    if tree is None:
        return out
    for clause in [*tree.must, *tree.should, *tree.must_not]:
        if isinstance(clause, SearchFilter):
            out.extend(conditions(clause))
        else:
            out.append(clause)
    return out


@pytest.mark.parametrize("request_filter", [default_request_filter, vanilla_request_filter])
class TestTemporalScopeInEngines:
    def test_validate_to_window_present(self, request_filter) -> None:
        f = request_filter(_input(), make_context())
        conds = conditions(f)
        assert any(
            c.field == "validate_to"
            and c.op == "datetime"
            and getattr(c, "gt", None) is not None
            for c in conds
        )
        assert any(c.field == "validate_to" and c.op == "is_empty" for c in conds)

    def test_validate_from_window_present(self, request_filter) -> None:
        f = request_filter(_input(), make_context())
        conds = conditions(f)
        assert any(
            c.field == "validate_from"
            and c.op == "datetime"
            and getattr(c, "lte", None) is not None
            for c in conds
        )
        assert any(c.field == "validate_from" and c.op == "is_empty" for c in conds)


class TestFinalFilterTemporalNet:
    @pytest.mark.asyncio
    async def test_expired_candidate_dropped(self) -> None:
        ff = SearchFinalFilter()
        past = datetime.now(UTC) - timedelta(days=1)
        candidates = [
            MemorySearchItem(id="new", memory="current", last_update_at=""),
            MemorySearchItem(id="old", memory="stale", last_update_at="", validate_to=past),
        ]
        result = await ff.apply(query="q", candidates=candidates, top_k=5, rerank=False)
        assert [r.id for r in result] == ["new"]

    @pytest.mark.asyncio
    async def test_future_and_absent_validity_kept(self) -> None:
        ff = SearchFinalFilter()
        future = datetime.now(UTC) + timedelta(days=30)
        candidates = [
            MemorySearchItem(id="a", memory="future-dated", last_update_at="", validate_to=future),
            MemorySearchItem(id="b", memory="no-window", last_update_at=""),
        ]
        result = await ff.apply(query="q", candidates=candidates, top_k=5, rerank=False)
        assert {r.id for r in result} == {"a", "b"}

    @pytest.mark.asyncio
    async def test_expired_dropped_even_with_rerank(self) -> None:
        class NoopClient:
            available = True
            has_external_model = True

            async def rerank(self, query, documents, top_n):
                from mindmemos.typing.llm import RerankHit, RerankResponse

                return RerankResponse(
                    results=[RerankHit(index=i, relevance_score=1.0 - i * 0.01) for i in range(len(documents))],
                    model="fake",
                )

        ff = SearchFinalFilter(rerank_client=NoopClient())
        past = datetime.now(UTC) - timedelta(hours=1)
        candidates = [
            MemorySearchItem(id="gone", memory="expired", last_update_at="", validate_to=past),
            MemorySearchItem(id="here", memory="live", last_update_at=""),
        ]
        result = await ff.apply(query="q", candidates=candidates, top_k=5, rerank=True)
        assert [r.id for r in result] == ["here"]


def _input(filters=None):
    return SearchPipelineInput(query="q", filters=filters)
