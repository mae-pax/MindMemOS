"""T6: search scope force-injects visibility so callers narrow but never widen.

Truth table (plan CP2 matrix):
  - no/``project`` visibility  -> visible to everyone (legacy points hydrate here)
  - ``user`` + user_id=caller  -> visible to the owner
  - ``user`` + other/absent caller -> hidden
"""

import pytest

from mindmemos.pipelines.search import scope as search_scope
from mindmemos.pipelines.search.default import _request_filter as default_request_filter
from mindmemos.pipelines.search.vanilla.engine import _request_filter as vanilla_request_filter
from mindmemos.typing.memory import (
    FieldCondition,
    MemoryRequestContext,
    SearchFilter,
)


def make_context(*, user_id: str | None) -> MemoryRequestContext:
    return MemoryRequestContext(
        request_id="req-1",
        account_id="acc-1",
        project_id="proj-1",
        api_key_uuid="key-1",
        user_id=user_id,
    )


def conditions(tree: SearchFilter | None) -> list[FieldCondition]:
    if tree is None:
        return []
    out: list[FieldCondition] = []
    for clause in [*tree.must, *tree.should, *tree.must_not]:
        if isinstance(clause, SearchFilter):
            out.extend(conditions(clause))
        else:
            out.append(clause)
    return out


@pytest.fixture(params=["default", "vanilla"])
def request_filter(request):
    return default_request_filter if request.param == "default" else vanilla_request_filter


class TestVisibilityScopeInjected:
    def test_caller_sees_own_private_but_not_others(self, request_filter) -> None:
        f = request_filter(_input(), make_context(user_id="alice"))
        conds = conditions(f)
        vis = [c for c in conds if c.field == "visibility"]
        assert any(c.op == "match" and c.value == "user" for c in vis)
        exc = [c for c in conds if c.field == "user_id" and c.op == "except"]
        assert any(c.values == ["alice"] for c in exc)

    def test_anonymous_caller_gets_no_private_memories(self, request_filter) -> None:
        f = request_filter(_input(), make_context(user_id=None))
        conds = conditions(f)
        assert any(
            c.field == "visibility" and c.op == "match" and c.value == "user"
            for c in conds
        )
        assert not any(c.field == "user_id" and c.op == "except" for c in conds)

    def test_scope_is_always_present_regardless_of_caller_dsl(self, request_filter) -> None:
        """A caller filtering on another user must not drop the visibility guard."""
        f = request_filter(_input(filters={"user_id": "bob"}), make_context(user_id="alice"))
        conds = conditions(f)
        assert any(c.field == "visibility" and c.value == "user" for c in conds)
        # the caller's own narrowing survives (AND semantics)
        assert any(c.field == "user_id" and c.op == "match" and c.value == "bob" for c in conds)

    def test_active_status_scope_still_applies(self, request_filter) -> None:
        f = request_filter(_input(), make_context(user_id="alice"))
        assert any(
            c.field == "status" and c.op == "match" and c.value == "active"
            for c in conditions(f)
        )


class TestSharedScopeModule:
    def test_both_engines_use_the_shared_scope(self) -> None:
        """Guards against the two engines drifting apart again."""
        from mindmemos.pipelines.search import default as default_engine
        from mindmemos.pipelines.search.vanilla import engine as vanilla_engine

        ctx = make_context(user_id="alice")
        expected = search_scope.visibility_scope_condition(ctx)
        for engine in (default_engine, vanilla_engine):
            scope_conditions = engine._default_scope(ctx)
            assert any(c == expected for c in scope_conditions)


def _input(filters=None):
    from mindmemos.typing.service import SearchPipelineInput

    return SearchPipelineInput(query="q", filters=filters)
