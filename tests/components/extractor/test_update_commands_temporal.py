"""T11: superseded memories get validate_to stamped at UPDATE/MERGE time.

Bi-temporal semantics ("invalidate, don't delete"): when an add action
replaces or merges a memory, the old payload keeps its content and
lineage but its ``validate_to`` marks the moment it stopped being
current. REINFORCE must not touch validity.
"""

from datetime import UTC, datetime

from mindmemos.components.extractor.vanilla._update_commands import (
    build_merge_archive_commands,
    build_reinforcement_command,
    build_update_command,
)
from mindmemos.typing.memory import MemoryRequestContext


def _context() -> MemoryRequestContext:
    return MemoryRequestContext(
        request_id="req-1",
        account_id="acc-1",
        project_id="proj-1",
        api_key_uuid="key-1",
        user_id="alice",
    )


_NOW = datetime(2026, 8, 27, 12, 0, 0, tzinfo=UTC)


class TestUpdateCommandInvalidates:
    def test_update_sets_validate_to(self) -> None:
        cmd = build_update_command("mem-1", "new content", _context(), _NOW)
        assert cmd.payload_patch.get("validate_to") == _NOW

    def test_reinforcement_leaves_validity_untouched(self) -> None:
        cmd = build_reinforcement_command("mem-2", _context(), _NOW)
        assert "validate_to" not in cmd.payload_patch
        assert cmd.reinforcement_count_delta == 1
        assert cmd.status is None


class TestMergeArchiveInvalidates:
    def test_every_merged_source_gets_validate_to(self) -> None:
        cmds = build_merge_archive_commands(["a", "b", "c"], _context(), _NOW)
        assert len(cmds) == 3
        for cmd in cmds:
            assert cmd.payload_patch.get("validate_to") == _NOW
            assert cmd.status == "archived"
            assert cmd.metadata_patch["archived_reason"] == "merged"

    def test_no_sources_yields_no_commands(self) -> None:
        assert build_merge_archive_commands([], _context(), _NOW) == []
