"""Shared always-on search scope conditions for public search engines.

Both the default and vanilla engines must apply identical scopes; this
module is the single source of truth so they cannot drift apart.
"""

from datetime import UTC, datetime

from ...typing.memory import FieldCondition, MemoryRequestContext, SearchFilter, build_visibility_scope


def active_memory_condition() -> FieldCondition:
    """Only non-archived memories are searchable by default."""
    return FieldCondition(field="status", op="match", value="active")


def replayable_memory_condition() -> SearchFilter:
    """as_of replay: active memories, or archived versions superseded by UPDATE/MERGE.

    Superseded versions carry ``validate_to``; plain deletes archive without it
    and stay hidden even when replaying the past.
    """
    return SearchFilter(should=[
        active_memory_condition(),
        SearchFilter(
            must=[FieldCondition(field="status", op="match", value="archived")],
            must_not=[FieldCondition(field="validate_to", op="is_empty")],
        ),
    ])


def visibility_scope_condition(ctx: MemoryRequestContext) -> SearchFilter:
    """Hide other users' private memories (force-injected, narrow-not-widen)."""
    return build_visibility_scope(ctx)


def _not_superseded_condition(now: datetime) -> SearchFilter:
    """Validity must not have ended by *now*; an absent end means still valid."""
    return SearchFilter(must=[SearchFilter(should=[
        FieldCondition(field="validate_to", op="is_empty"),
        FieldCondition(field="validate_to", op="datetime", gt=now),
    ])])


def _temporal_window_conditions(now: datetime) -> list[SearchFilter]:
    """Validity window must cover *now*; absent boundaries mean unbounded."""
    return [
        _not_superseded_condition(now),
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
    """Always-on conditions every public search must honor.

    ``now`` is the caller's as_of moment when replaying the past; replay also
    admits superseded (archived, validity-closed) versions, which the temporal
    window then narrows to those current at that moment.
    """
    moment = now or datetime.now(UTC)
    return [
        replayable_memory_condition() if now is not None else active_memory_condition(),
        visibility_scope_condition(ctx),
        *_temporal_window_conditions(moment),
    ]


def schema_scope(ctx: MemoryRequestContext) -> list[FieldCondition | SearchFilter]:
    """Always-on conditions for schema property memories.

    Schema ``validate_from`` is the LLM-extracted property time ("moves next month"), not a
    validity start, so there is no lower time bound; superseded properties stay hidden.
    """
    return [
        active_memory_condition(),
        visibility_scope_condition(ctx),
        _not_superseded_condition(datetime.now(UTC)),
    ]
