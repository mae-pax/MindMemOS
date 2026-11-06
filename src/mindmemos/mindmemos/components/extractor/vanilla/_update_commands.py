"""Update-command builders for vanilla add actions.

Each function constructs a ``MemoryDbUpdateCommand`` DTO with the
appropriate metadata patch and reason.  These are pure factories —
no side effects, no DB calls.
"""

from __future__ import annotations

from datetime import datetime

from ....typing import MemoryDbUpdateCommand, MemoryRequestContext


def build_reinforcement_command(
    memory_id: str,
    context: MemoryRequestContext,
    now: datetime,
    *,
    consistency: str = "fast",
) -> MemoryDbUpdateCommand:
    """Build a reinforcement metadata patch command for a duplicate memory."""
    return MemoryDbUpdateCommand(
        memory_id=memory_id,
        metadata_patch={
            "last_reinforced_request_id": context.request_id,
            "last_reinforced_at": now.isoformat(),
        },
        reinforcement_count_delta=1,
        reason="add_duplicate",
        consistency=consistency,
        dedup_metadata_key="last_reinforced_request_id",
    )


def build_update_archive_command(
    superseded_memory_id: str,
    new_memory_id: str,
    context: MemoryRequestContext,
    now: datetime,
    *,
    consistency: str = "fast",
) -> MemoryDbUpdateCommand:
    """Archive the memory an UPDATE supersedes; its content stays intact for as_of replay."""
    return MemoryDbUpdateCommand(
        memory_id=superseded_memory_id,
        status="archived",
        metadata_patch={
            "archived_reason": "updated",
            "superseded_by": new_memory_id,
            "updated_request_id": context.request_id,
            "updated_at": now.isoformat(),
        },
        payload_patch={"validate_to": now},
        reason="add_update_archive",
        consistency=consistency,
    )


def build_merge_archive_commands(
    related_memory_ids: list[str],
    context: MemoryRequestContext,
    now: datetime,
    *,
    consistency: str = "fast",
) -> list[MemoryDbUpdateCommand]:
    """Archive all old memories involved in a merge."""
    return [
        MemoryDbUpdateCommand(
            memory_id=mid,
            status="archived",
            metadata_patch={
                "archived_reason": "merged",
                "merged_request_id": context.request_id,
                "merged_at": now.isoformat(),
            },
            payload_patch={"validate_to": now},
            reason="add_merge_archive",
            consistency=consistency,
        )
        for mid in related_memory_ids
    ]
