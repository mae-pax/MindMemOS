"""T5: visibility flows from the add request through context and SDK body."""

from datetime import UTC, datetime

import pytest
from pydantic import ValidationError

from mindmemos.api.mappers import to_memory_request_context
from mindmemos.api.schemas import AddRequest, AuthContext
from mindmemos.mappers.db import to_memory_payload
from mindmemos.mappers.result import to_memory_view
from mindmemos.typing.memory import MemoryWrite


def _auth() -> AuthContext:
    return AuthContext(
        request_id="req-1",
        account_id="acc-1",
        project_id="proj-1",
        api_key_uuid="key-1",
        memory_algorithm="vanilla",
    )


def _add_request(**overrides) -> AddRequest:
    base = dict(
        user_id="alice",
        messages=[{"role": "user", "content": "hello"}],
    )
    return AddRequest(**{**base, **overrides})


class TestAddRequestVisibility:
    def test_visibility_absent_by_default(self) -> None:
        assert _add_request().visibility is None

    def test_accepts_user(self) -> None:
        assert _add_request(visibility="user").visibility == "user"

    def test_rejects_unknown_value(self) -> None:
        with pytest.raises(ValidationError):
            _add_request(visibility="public")


class TestContextCarriesVisibility:
    def test_merged_into_request_context(self) -> None:
        ctx = to_memory_request_context(_auth(), _add_request(visibility="user"))
        assert ctx.visibility == "user"

    def test_none_when_not_supplied(self) -> None:
        ctx = to_memory_request_context(_auth(), _add_request())
        assert ctx.visibility is None


class TestSdkBodyCarriesVisibility:
    def test_build_add_body_includes_visibility(self) -> None:
        from mindmemos_sdk.memory.models import build_add_body

        body = build_add_body(
            user_id="alice",
            messages=[{"role": "user", "content": "hi"}],
            visibility="user",
        )
        assert body["visibility"] == "user"

    def test_build_add_body_omits_visibility_by_default(self) -> None:
        from mindmemos_sdk.memory.models import build_add_body

        body = build_add_body(user_id="alice", messages=[{"role": "user", "content": "hi"}])
        assert "visibility" not in body


class TestVisibilityRoundTrip:
    def test_payload_to_view_preserves_user_visibility(self) -> None:
        write = MemoryWrite(
            memory_id="mem-1",
            account_id="acc-1",
            project_id="proj-1",
            api_key_uuid="key-1",
            user_id="alice",
            visibility="user",
            content="secret",
            mem_extract_version="test_v1",
            created_at=datetime(2026, 8, 26, tzinfo=UTC),
        )
        view = to_memory_view(to_memory_payload(write))
        assert view.visibility == "user"


class TestSchemaVisibilityUnsupported:
    """schema algorithm does not model per-user entity visibility; private writes must be rejected."""

    def _schema_auth(self) -> AuthContext:
        return AuthContext(
            request_id="req-schema",
            account_id="acc-1",
            project_id="proj-schema",
            api_key_uuid="key-schema",
            memory_algorithm="schema",
        )

    def test_schema_add_with_user_visibility_raises_bad_request(self) -> None:
        from mindmemos.api.services.memory_service import _reject_visibility_unless_supported

        with pytest.raises(Exception) as exc_info:
            _reject_visibility_unless_supported(
                self._schema_auth(),
                AddRequest(
                    user_id="alice",
                    visibility="user",
                    messages=[{"role": "user", "content": "My salary is 300k."}],
                ),
            )
        err = exc_info.value
        assert getattr(err, "code", None) == "add.visibility_unsupported"
        assert getattr(err, "status_code", None) == 400

    def test_vanilla_add_with_user_visibility_is_not_rejected(self) -> None:
        from mindmemos.api.services.memory_service import _reject_visibility_unless_supported

        vanilla_auth = AuthContext(
            request_id="req-v",
            account_id="acc-1",
            project_id="proj-v",
            api_key_uuid="key-v",
            memory_algorithm="vanilla",
        )
        _reject_visibility_unless_supported(
            vanilla_auth,
            AddRequest(
                user_id="alice",
                visibility="user",
                messages=[{"role": "user", "content": "salary 300k"}],
            ),
        )
