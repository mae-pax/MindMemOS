"""Security-class PII masking applied at the add-pipeline entry point.

Covers regex-matchable PII only (resident ID / email / credit card /
phone / IP). Semantic PII is delegated to user isolation and explicit
visibility control. Patterns are ported verbatim from the MCP layer
(mindmemos-mcp/server.py) so the two tiers stay interchangeable; keep
them in sync and keep ordering — longest / most specific first so ID
substrings are not mis-matched as phone numbers.
"""

from __future__ import annotations

import re

_PII_PATTERNS: list[tuple[str, str]] = [
    (
        r"(?<!\d)[1-9]\d{5}(?:19|20)\d{2}(?:0[1-9]|1[0-2])(?:0[1-9]|[12]\d|3[01])\d{3}[\dXx](?!\d)",
        "<ID_CN>",
    ),
    (r"[a-zA-Z0-9._%+\-]+@[a-zA-Z0-9.\-]+\.[a-zA-Z]{2,}", "<EMAIL>"),
    (r"(?<!\d)\d{4}[\s\-]?\d{4}[\s\-]?\d{4}[\s\-]?\d{4}(?!\d)", "<CC>"),
    (r"\+\d{1,3}[\s\-]?\d{4,14}", "<PHONE>"),
    (r"1[3-9]\d{9}", "<PHONE>"),
    (r"\b(?:\d{1,3}\.){3}\d{1,3}\b", "<IP>"),
]

_COMPILED = [(re.compile(pattern), replacement) for pattern, replacement in _PII_PATTERNS]


def sanitize_pii(text: str) -> str:
    """Replace PII with placeholder tokens. Idempotent on already-masked text."""
    for compiled, replacement in _COMPILED:
        text = compiled.sub(replacement, text)
    return text
