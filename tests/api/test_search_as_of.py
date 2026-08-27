"""T13: as_of enters through the public search contract — vanilla only.

Schema-algorithm keys get an explicit 400 instead of a silent half-replay;
the vanilla key passes the value through to the pipeline untouched.
"""

from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import pytest
from mindmemos.api import mappers as api_mappers
from mindmemos.api.schemas import SearchRequest
from mindmemos.config.algo.search import SearchConfig
from mindmemos.errors import BadRequestError


@pytest.fixture(autouse=True)
def search_config(monkeypatch: pytest.MonkeyPatch) -> None:
    config = SearchConfig()
    monkeypatch.setattr(
        api_mappers,
        "get_config",
        lambda: SimpleNamespace(algo_config=SimpleNamespace(search=config)),
    )


def test_vanilla_key_accepts_as_of() -> None:
    inp = api_mappers.to_search_pipeline_input(
        SearchRequest(query="q", as_of="2026-08-01T00:00:00Z"),
        search_pipeline="vanilla",
    )
    assert inp.as_of == datetime(2026, 8, 1, tzinfo=UTC)


def test_schema_key_rejects_as_of_with_400() -> None:
    with pytest.raises(BadRequestError) as exc_info:
        api_mappers.to_search_pipeline_input(
            SearchRequest(query="q", as_of="2026-08-01T00:00:00Z"),
            search_pipeline="schema",
        )
    assert exc_info.value.code == "search.as_of_unsupported"


def test_omitting_as_of_is_backward_compatible_for_both_keys() -> None:
    for pipeline_name in ("vanilla", "schema"):
        inp = api_mappers.to_search_pipeline_input(SearchRequest(query="q"), search_pipeline=pipeline_name)
        assert inp.as_of is None


def test_naive_as_of_is_normalized_to_utc() -> None:
    inp = api_mappers.to_search_pipeline_input(
        SearchRequest(query="q", as_of=datetime(2026, 8, 1)),
        search_pipeline="vanilla",
    )
    assert inp.as_of is not None
    assert inp.as_of.utcoffset() == timedelta(0)
