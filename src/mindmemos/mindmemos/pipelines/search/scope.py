"""Shared always-on search scope conditions for public search engines.

Both the default and vanilla engines must apply identical scopes; this
module is the single source of truth so they cannot drift apart.
"""

from datetime import UTC, datetime

from ...typing.memory import FieldCondition, MemoryRequestContext, SearchFilter


def active_memory_condition() -> FieldCondition:
    """Only non-archived memories are searchable by default."""
    return FieldCondition(field="status", op="match", value="active")


def visibility_scope_condition(ctx: MemoryRequestContext) -> SearchFilter:
    """Hide other users' private memories (force-injected, narrow-not-widen).

    ``visibility`` absent on legacy points evaluates to project-shared here:
    the guard only excludes payloads explicitly marked ``visibility=user``
    whose owner differs from the caller.
    """
    if ctx.user_id:
        return SearchFilter(
            must_not=[
                SearchFilter(
                    must=[
                        FieldCondition(field="visibility", op="match", value="user"),
                        FieldCondition(field="user_id", op="except", values=[ctx.user_id]),
                    ]
                )
            ]
        )
    return SearchFilter(
        must_not=[FieldCondition(field="visibility", op="match", value="user")]
    )


def _temporal_window_conditions(now: datetime) -> list[SearchFilter]:
    """Validity window must cover *now*; absent boundaries mean unbounded."""
    return [
        SearchFilter(must=[SearchFilter(should=[
            FieldCondition(field="validate_to", op="is_empty"),
            FieldCondition(field="validate_to", op="datetime", gt=now),
        ])]),
        SearchFilter(must=[SearchFilter(should=[
            FieldCondition(field="validate_from", op="is_empty"),
            FieldCondition(field="validate_from", op="datetime", lte=now),
        ])]),
    ]


def default_scope(
    ctx: MemoryRequestContext,
    *,
    now: datetime | None = None,
) -> list[FieldCondition | SearchFilter]:
    """Always-on conditions every public search must honor."""
    moment = now or datetime.now(UTC)
    return [
        active_memory_condition(),
        visibility_scope_condition(ctx),
        *_temporal_window_conditions(moment),
    ]
