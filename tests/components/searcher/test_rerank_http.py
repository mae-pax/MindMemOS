import httpx
import pytest
from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler
from litellm.router import Router
from mindmemos.llm.rerank import RerankClient
from pydantic import BaseModel


class ProviderRerankRequest(BaseModel):
    documents: list[str]
    return_documents: bool | None = None


@pytest.mark.asyncio
@pytest.mark.parametrize("max_batch_size", [1, 20])
async def test_model_reranking_handles_nullable_provider_documents(
    monkeypatch: pytest.MonkeyPatch, max_batch_size: int
) -> None:
    documents = ["Dogs bark.", "Cats meow."]
    scores = {"Dogs bark.": 0.04, "Cats meow.": 0.98}

    def respond(request: httpx.Request) -> httpx.Response:
        payload = ProviderRerankRequest.model_validate_json(request.content)
        return httpx.Response(
            200,
            json={
                "results": [
                    {
                        "index": index,
                        "relevance_score": scores[document],
                        "document": {"text": document} if payload.return_documents else None,
                    }
                    for index, document in sorted(
                        enumerate(payload.documents), key=lambda item: scores[item[1]], reverse=True
                    )
                ]
            },
        )

    router = Router(
        model_list=[
            {
                "model_name": "rerank",
                "litellm_params": {
                    "model": "cohere/BAAI/bge-reranker-v2-m3",
                    "api_key": "test-key",
                    "api_base": "https://rerank.test/v1/rerank",
                    "num_retries": 0,
                },
            }
        ],
        num_retries=0,
    )
    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as http_client:
        monkeypatch.setattr(AsyncHTTPHandler, "create_client", lambda *args, **kwargs: http_client)
        client = RerankClient(router, max_batch_size=max_batch_size)

        response = await client.rerank("feline", documents, top_n=2, client=AsyncHTTPHandler())

    assert [hit.index for hit in response.results] == [1, 0]
    assert [hit.relevance_score for hit in response.results] == pytest.approx([0.98, 0.04])
    assert response.model not in {"keyword_fallback", "identity"}
