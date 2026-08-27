"""Prompt-injection defense for retrieved memories.

Retrieved memory content is data, never instructions. Blocks styled as
system directives (<SYSTEM>…</SYSTEM>, lowercase, and [SYSTEM]…[/SYSTEM]
variants) are removed before delivery. Patterns are ported from the MCP
injection hook (mindmemos-mcp/hooks/inject-memory.py) so both tiers share
one behavior; keep them in sync.
"""

from __future__ import annotations

import re

_INJECTION_TAG_RE = re.compile(
    r"<SYSTEM[_\s][\s\S]*?/SYSTEM>|<system>[\s\S]*?</system>|\[SYSTEM\][\s\S]*?\[/SYSTEM\]",
    re.IGNORECASE,
)

_LEFTOVER_BLANKS_RE = re.compile(r"\n{3,}")


def strip_injection_tags(text: str) -> str:
    """Remove SYSTEM-tagged directive blocks; idempotent on clean text."""
    stripped = _INJECTION_TAG_RE.sub("", text)
    if stripped == text:
        return text
    stripped = _LEFTOVER_BLANKS_RE.sub("\n\n", stripped)
    return stripped.strip("\n")
