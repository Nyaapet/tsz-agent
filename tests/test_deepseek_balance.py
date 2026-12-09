import httpx
import pytest
from pydantic import SecretStr

from tsz_agent.app import create_app

PATH = "/v1/deepseek/balance"
PROVIDER_KEY = "synthetic-provider-key"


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
    requests = provider(
        httpx.Response(
            200,
            json={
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
            },
        )
    )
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


async def test_missing_key_does_not_call_provider(client, settings, headers, provider):
    requests = provider(httpx.Response(200))
    settings.deepseek_api_key = None
    response = await client.get(PATH, headers=headers)
    assert response.status_code == 503
    assert requests == []
