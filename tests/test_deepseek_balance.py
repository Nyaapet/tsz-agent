import json

import httpx
import pytest
from pydantic import SecretStr

from tsz_agent.app import create_app

PATH = "/v1/deepseek/balance"
PROVIDER_KEY = "synthetic-provider-key"


class ObservedBody(httpx.AsyncByteStream):
    def __init__(self, chunks: list[bytes]) -> None:
        self.chunks = chunks
        self.chunks_read = 0
        self.closed = False

    async def __aiter__(self):
        for chunk in self.chunks:
            self.chunks_read += 1
            yield chunk

    async def aclose(self) -> None:
        self.closed = True


@pytest.fixture
async def client(settings):
    app = create_app(settings)
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app), base_url="http://agent.test"
        ) as client,
    ):
        yield client


@pytest.fixture
def headers(settings):
    return {"Authorization": "Bearer " + settings.api_token.get_secret_value()}


@pytest.fixture
def provider(settings, monkeypatch):
    settings.deepseek_api_key = SecretStr(PROVIDER_KEY)

    def mock(response):
        requests = []

        async def send(_, request):
            requests.append(request)
            if isinstance(response, Exception):
                raise response
            return response

        monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", send)
        return requests

    return mock


async def test_balance_requires_service_auth_and_preserves_currency_and_amount(
    client, headers, provider
):
    amounts = [
        {"currency": "CNY", "total_balance": "0.00"},
        {"currency": "USD", "total_balance": "12.3400"},
    ]
    payload = json.dumps(
        {
            "is_available": True,
            "balance_infos": [
                {
                    **amount,
                    "granted_balance": "0.00",
                    "topped_up_balance": amount["total_balance"],
                }
                for amount in amounts
            ],
            "provider_debug": PROVIDER_KEY,
        }
    ).encode()
    body = ObservedBody([payload[:20], payload[20:]])
    requests = provider(httpx.Response(200, stream=body))
    assert (await client.get(PATH)).status_code == 401
    assert requests == []
    response = await client.get(PATH, headers=headers)
    assert response.status_code == 200
    assert response.headers["cache-control"] == "no-store"
    assert response.json() == {"balance_infos": amounts}
    (request,) = requests
    assert request.method == "GET"
    assert str(request.url) == "https://api.deepseek.com/user/balance"
    assert request.headers["Authorization"] == f"Bearer {PROVIDER_KEY}"
    assert request.headers["Accept-Encoding"] == "identity"


@pytest.mark.parametrize(
    "upstream",
    [
        httpx.ReadTimeout(PROVIDER_KEY),
        httpx.Response(403, text=PROVIDER_KEY),
        httpx.Response(307, headers={"Location": "https://other.test/"}),
        httpx.Response(200, text=PROVIDER_KEY),
        httpx.Response(200, json={"balance_infos": []}),
        httpx.Response(200, json={"balance_infos": [{"currency": "CNY", "total_balance": "NaN"}]}),
        httpx.Response(200, json={"balance_infos": [{"currency": "EUR", "total_balance": "0.00"}]}),
    ],
)
async def test_provider_errors_are_sanitized(client, headers, provider, upstream):
    requests = provider(upstream)
    response = await client.get(PATH, headers=headers)
    assert response.status_code == 503
    assert response.json()["code"] == "deepseek_balance_unavailable"
    assert PROVIDER_KEY not in response.text
    assert len(requests) == 1


@pytest.mark.parametrize(
    ("status", "response_headers"),
    [(403, {}), (200, {"Content-Encoding": "gzip"})],
)
async def test_rejected_response_body_is_not_read(
    client, headers, provider, status, response_headers
):
    body = ObservedBody([b"unused response body"])
    provider(httpx.Response(status, headers=response_headers, stream=body))
    response = await client.get(PATH, headers=headers)
    assert response.status_code == 503
    assert body.chunks_read == 0
    assert body.closed


async def test_large_uncompressed_body_is_not_consumed_in_full(client, headers, provider):
    body = ObservedBody([b" " * (8 * 1024), b" " * (8 * 1024 + 1), b"remaining body"])
    provider(httpx.Response(200, stream=body))
    response = await client.get(PATH, headers=headers)
    assert response.status_code == 503
    assert response.json()["code"] == "deepseek_balance_unavailable"
    assert body.chunks_read == 2
    assert body.closed


@pytest.mark.parametrize("key", [None, "synthetic-余额"])
async def test_invalid_key_does_not_call_provider(client, settings, headers, provider, key):
    requests = provider(httpx.Response(200))
    settings.deepseek_api_key = SecretStr(key) if key is not None else None
    response = await client.get(PATH, headers=headers)
    assert response.status_code == 503
    assert response.json()["code"] == "deepseek_balance_unavailable"
    assert requests == []
