"""T8: PII sanitization sinks at the add-pipeline entry point.

Covers security-class regex PII (ported from the MCP layer so both tiers
stay interchangeable) and the config-gated masking of add message texts.
"""

from types import SimpleNamespace

import pytest

from mindmemos.api import mappers as api_mappers
from mindmemos.api.schemas import AddRequest
from mindmemos.components.text.pii import sanitize_pii


class TestSanitizePiiPatterns:
    def test_email(self) -> None:
        assert sanitize_pii("contact dev@corp.example.com now") == "contact <EMAIL> now"

    def test_cn_resident_id_survives_phone_matching(self) -> None:
        id_number = "11010519491231002X"
        out = sanitize_pii(f"ID {id_number} ok")
        assert "<ID_CN>" in out
        assert id_number not in out
        assert "<PHONE>" not in out

    def test_credit_card(self) -> None:
        out = sanitize_pii("card 4111 1111 1111 1111 end")
        assert "4111" not in out.replace("<CC>", "")
        assert "<CC>" in out

    def test_international_phone_before_cn_mobile(self) -> None:
        assert sanitize_pii("call +86 13800138000") == "call <PHONE>"

    def test_cn_mobile(self) -> None:
        assert sanitize_pii("call 13800138000") == "call <PHONE>"

    def test_ipv4(self) -> None:
        assert sanitize_pii("host 10.1.2.3 down") == "host <IP> down"

    def test_idempotent(self) -> None:
        sample = "mail a@b.co card 4111-1111-1111-1111 ip 10.0.0.1"
        once = sanitize_pii(sample)
        assert sanitize_pii(once) == once

    def test_plain_text_untouched(self) -> None:
        text = "Project Phoenix uses JWT with 1-hour expiry."
        assert sanitize_pii(text) == text


@pytest.fixture()
def enabled_config(monkeypatch: pytest.MonkeyPatch):
    config = SimpleNamespace(security=SimpleNamespace(pii_sanitization_enabled=True))
    monkeypatch.setattr(api_mappers, "get_config", lambda: config)


@pytest.fixture()
def disabled_config(monkeypatch: pytest.MonkeyPatch):
    config = SimpleNamespace(security=SimpleNamespace(pii_sanitization_enabled=False))
    monkeypatch.setattr(api_mappers, "get_config", lambda: config)


def _request(content: str) -> AddRequest:
    return AddRequest(
        user_id="alice",
        messages=[{"role": "user", "content": content}],
    )


class TestAddPipelineMasking:
    def test_dialogue_content_masked_when_enabled(self, enabled_config) -> None:
        inp = api_mappers.to_add_pipeline_input(
            _request("my email is dev@corp.example.com thanks")
        )
        assert "<EMAIL>" in inp.messages[0].content
        assert "dev@corp.example.com" not in inp.messages[0].content

    def test_raw_text_preserved_when_disabled(self, disabled_config) -> None:
        raw = "my email is dev@corp.example.com thanks"
        inp = api_mappers.to_add_pipeline_input(_request(raw))
        assert inp.messages[0].content == raw

    def test_hash_consistency_for_identical_masked_inputs(self, enabled_config) -> None:
        """Same PII-bearing input from different users yields identical masked text."""
        a = api_mappers.to_add_pipeline_input(_request("reach me at x@y.io"))
        b = api_mappers.to_add_pipeline_input(_request("reach me at y@z.io"))
        # both emails collapse to the same placeholder token
        assert a.messages[0].content == b.messages[0].content
