"""Visibility model contract: project-shared vs user-private memories.

T4 of the MindMemOS hardening plan — adds a ``visibility`` discriminator
to the memory payload so search can scope ``user`` memories to their owner
while ``project`` memories stay shared (see plan Task 6).
"""

from datetime import UTC, datetime

import pytest
from pydantic import ValidationError

from mindmemos.infra.db.filters import MEMORY_PAYLOAD_INDEX_SCHEMA
from mindmemos.mappers.db import to_memory_payload
from mindmemos.typing.memory import MemoryView, MemoryWrite


def _write(**overrides) -> MemoryWrite:
    base = dict(
        memory_id="mem-1",
        account_id="acc-1",
        project_id="proj-1",
        api_key_uuid="key-1",
        content="Project Phoenix uses JWT.",
        mem_extract_version="test_v1",
        created_at=datetime(2026, 8, 26, tzinfo=UTC),
    )
    return MemoryWrite(**{**base, **overrides})


class TestMemoryWriteVisibility:
    def test_defaults_to_project(self) -> None:
        assert _write().visibility == "project"

    def test_accepts_user(self) -> None:
        assert _write(visibility="user").visibility == "user"

    def test_rejects_unknown_value(self) -> None:
        with pytest.raises(ValidationError):
            _write(visibility="public")

    def test_payload_carries_visibility(self) -> None:
        payload = to_memory_payload(_write(visibility="user"))
        assert payload["visibility"] == "user"

    def test_default_payload_carries_project(self) -> None:
        assert to_memory_payload(_write())["visibility"] == "project"


class TestPayloadIndexSchema:
    def test_visibility_is_indexed_keyword(self) -> None:
        specs = {spec.field_name: spec for spec in MEMORY_PAYLOAD_INDEX_SCHEMA}
        assert "visibility" in specs
        assert specs["visibility"].field_schema.value == "keyword"


class TestMemoryViewVisibility:
    def test_field_exists_and_defaults_to_project(self) -> None:
        view = MemoryView(
            memory_id="mem-1",
            project_id="proj-1",
            content="hello",
            mem_type="fact",
            status="active",
        )
        assert view.visibility == "project"
