"""Shared always-on search scope conditions for public search engines.

Both the default and vanilla engines must apply identical scopes; this
module is the single source of truth so they cannot drift apart.
"""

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


def default_scope(ctx: MemoryRequestContext) -> list[FieldCondition | SearchFilter]:
    """Always-on conditions every public search must honor."""
    return [active_memory_condition(), visibility_scope_condition(ctx)]
