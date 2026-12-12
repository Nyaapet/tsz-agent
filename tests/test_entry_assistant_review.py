import asyncio
import json
import ssl

import httpcore
import httpx
import pytest
from pydantic import SecretStr
from sqlalchemy import select
from test_example_review_v2 import PATH, active, batch_key, item, post

from tsz_agent.app import create_app
from tsz_agent.storage import ModelCall
from tsz_agent.supervisor import example_review, example_review_store, gateway


@pytest.mark.parametrize(
    "result", ["valid", "duplicate", "unknown", "missing", "invalid_verdict", "long_draft"]
)
async def test_review_examples_only_accepts_complete_verdicts_for_current_indexes(
    store, settings, monkeypatch, result
):
    settings = active(settings)
    items = [item("A"), item("B")]
    if result == "long_draft":
        items[0]["content"]["translation"] = "译" * 5000
        items[1]["content"]["example"] = "词" * 5000
    checked = [{"index": 0, "verdict": "mismatch"}, {"index": 1, "verdict": "unclear"}]

    async def complete(_, instruction, context, *, selection, call=None):
        assert selection.source == "direct"
        assert selection.usage_model() == "deepseek-flash"
        assert context == {"items": [{"index": i, **row["content"]} for i, row in enumerate(items)]}
        rows = {
            "valid": checked[::-1],
            "long_draft": checked[::-1],
            "duplicate": [checked[0]] * 2,
            "unknown": [checked[0], {"index": 8, "verdict": "consistent"}],
            "missing": checked[:1],
            "invalid_verdict": [checked[0], {"index": 1, "verdict": "approve"}],
        }[result]
        return {"checks": rows}, {"model": "deepseek-flash"}

    monkeypatch.setattr(gateway, "complete_entry_assistant", complete)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(create_app(settings, store)), base_url="http://agent.test"
    ) as client:
        assert (await client.post(PATH, json={"items": items})).status_code == 401
        response = await post(client, settings, items)
    assert response.status_code == 200, response.text
    verdicts = response.json()["items"]
    if result in {"valid", "long_draft"}:
        assert [row["verdict"] for row in verdicts] == ["mismatch", "unclear"]
        assert [row["state"] for row in verdicts] == ["succeeded", "succeeded"]
    else:
        assert [row["state"] for row in verdicts] == ["failed_observed", "failed_observed"]
        assert all(
            row["reason"] == "example_review_invalid_output" and row.get("verdict") is None
            for row in verdicts
        )


def completion(finish="stop", **overrides):
    return {
        "model": "deepseek-flash",
        "choices": [
            {
                "finish_reason": finish,
                "message": {"content": '{"checks":[{"index":0,"verdict":"mismatch"}]}'},
            }
        ],
        "usage": {
            "prompt_tokens": 62,
            "completion_tokens": 15,
            "prompt_cache_hit_tokens": 48,
            "prompt_cache_miss_tokens": 14,
            **overrides,
        },
    }


async def test_direct_review_uses_configured_deepseek_without_fallback(
    store, settings, monkeypatch
):
    settings = active(settings)
    requests = []

    def provider(request):
        requests.append((request.url, json.loads(request.content)))
        return httpx.Response(200, json=completion())

    monkeypatch.setattr(
        gateway, "_direct_http", lambda: httpx.AsyncClient(transport=httpx.MockTransport(provider))
    )
    items = [item("A")]
    auth = {"Authorization": "Bearer " + settings.api_token.get_secret_value()}
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(create_app(settings, store)), base_url="http://agent.test"
    ) as client:
        denied = await client.post(PATH.removesuffix("-v2"), json={"items": items}, headers=auth)
        assert denied.status_code == 503
        wrong = await client.post(
            PATH, json={"items": items}, headers={**auth, "X-TSZ-Review-Batch": batch_key(items)}
        )
        assert wrong.status_code == 422
        assert not requests
        response = await post(client, settings, items)
        assert response.status_code == 200, response.text
        assert (await post(client, settings, items)).json() == response.json()
    assert response.json()["items"][0]["reported_model"] == "deepseek-flash"
    assert len(requests) == 1
    url, body = requests[0]
    assert str(url).startswith(str(settings.supervisor_model_url).rstrip("/") + "/")
    assert body["model"] == "deepseek-flash"
    assert body["max_tokens"] == 2400
    async with store.sessions() as db:
        call = (await db.scalars(select(ModelCall))).one()
        assert (call.model, call.input_tokens, call.output_tokens) == ("deepseek-flash", 62, 15)
        assert call.metrics["phase"] == "review"
        assert "reported_model" not in call.metrics
        row = await db.get(example_review_store.ReviewItem, ("", items[0]["review_key"]))
        assert row.reported_model == "deepseek-flash"
        assert (call.metrics["cache_hit_tokens"], call.metrics["cache_miss_tokens"]) == (48, 14)
        assert call.reserved_output_tokens == 2400


@pytest.mark.parametrize(
    "failure",
    ["redirect", "html", "large", "timeout", "429", "502", "empty_usage", "empty_choices"],
)
async def test_direct_review_preserves_failure_state_without_redispatch(
    store, settings, monkeypatch, failure
):
    settings = active(settings)
    calls = []
    real_client = httpx.AsyncClient
    monkeypatch.setenv("OPENAI_CUSTOM_HEADERS", "Authorization: Bearer unrelated")

    def provider(request):
        assert request.headers["authorization"] == "Bearer test-key"
        assert request.headers["accept-encoding"] == "identity"
        calls.append(request)
        if failure == "timeout":
            raise httpx.ReadTimeout("test timeout")
        if failure in {"429", "502"}:
            return httpx.Response(int(failure))
        if failure == "empty_usage":
            return httpx.Response(200, json={"error": "no receipt", "usage": {}})
        if failure == "empty_choices":
            return httpx.Response(200, json={"model": "deepseek-flash", "choices": []})
        if failure == "redirect":
            return httpx.Response(307, headers={"location": "/never-retry"})
        if failure == "large":
            return httpx.Response(200, content=b" " * (gateway.ENTRY_ASSISTANT_RESPONSE_LIMIT + 1))
        return httpx.Response(200, text="<html>maintenance</html>")

    def direct_client(**kwargs):
        assert kwargs["follow_redirects"] is False
        assert kwargs["trust_env"] is False
        return real_client(**kwargs, transport=httpx.MockTransport(provider))

    monkeypatch.setattr(gateway.httpx, "AsyncClient", direct_client)
    items = [item("A")]
    async with real_client(
        transport=httpx.ASGITransport(create_app(settings, store)), base_url="http://agent.test"
    ) as client:
        response = await post(client, settings, items)
        assert response.status_code == 200, response.text
        row = response.json()["items"][0]
        assert row["state"] == "unknown"
        assert (await post(client, settings, items)).json() == response.json()
        denied = await post(
            client,
            settings,
            items,
            recover=[{"review_key": row["review_key"], "attempt_id": row["attempt_id"]}],
        )
        assert denied.status_code == 409
    assert len(calls) == 1


async def test_matching_completion_without_usage_keeps_verdict_but_not_cost(
    store, settings, monkeypatch
):
    settings = active(settings)
    payload = completion()
    del payload["usage"]
    monkeypatch.setattr(
        gateway,
        "_direct_http",
        lambda: httpx.AsyncClient(
            transport=httpx.MockTransport(lambda _: httpx.Response(200, json=payload))
        ),
    )
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(create_app(settings, store)), base_url="http://agent.test"
    ) as client:
        result = await post(client, settings, [item("A")])
        assert result.status_code == 200
        assert result.json()["items"][0]["verdict"] == "mismatch"
    async with store.sessions() as db:
        bill = (await db.scalars(select(ModelCall))).one()
        assert bill.input_tokens is None and bill.output_tokens is None
        assert bill.estimated_cost_cny is None


@pytest.mark.parametrize(
    "finish,tokens,expected",
    [
        ("insufficient_system_resource", 62, 62),
        ("aborted", 2**70, None),
    ],
)
async def test_non_stop_completion_preserves_valid_usage(
    store, settings, monkeypatch, finish, tokens, expected
):
    settings = active(settings)
    monkeypatch.setattr(
        gateway,
        "_direct_http",
        lambda: httpx.AsyncClient(
            transport=httpx.MockTransport(
                lambda _: httpx.Response(
                    200,
                    json=completion(finish, prompt_tokens=tokens, prompt_cache_miss_tokens=2**70),
                )
            )
        ),
    )
    items = [item("A")]
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(create_app(settings, store)), base_url="http://agent.test"
    ) as client:
        response = await post(client, settings, items)
    assert response.status_code == 200, response.text
    assert response.json()["items"][0]["reason"] == "model_incomplete"
    async with store.sessions() as db:
        call = (await db.scalars(select(ModelCall))).one()
        assert call.input_tokens == expected and call.output_tokens == 15
        assert (call.recorded_at is not None) == (expected is not None)
        batch = await db.get(example_review_store.ReviewBatch, ("", batch_key(items)))
        assert batch.attempts[0]["receipt"]["output_tokens"] == 15
        assert (
            call.metrics["cache_hit_tokens"] is None and call.metrics["cache_miss_tokens"] is None
        )


def test_paid_profile_rejects_remote_plaintext(settings):
    settings = active(settings).model_copy(update={"supervisor_model_url": "http://provider.test"})
    assert gateway.entry_assistant_selection(settings) is None


@pytest.mark.parametrize("key", ["test-密钥", "abc def", "abc\x00def"])
def test_paid_profile_rejects_invalid_bearer_before_reserving(settings, key):
    settings = active(settings).model_copy(update={"deepseek_api_key": SecretStr(key)})
    assert gateway.entry_assistant_selection(settings) is None


def test_direct_tls_cert_file_takes_precedence(settings, monkeypatch):
    monkeypatch.setenv(
        "SSL_CERT_FILE", ssl.get_default_verify_paths().cafile or httpx._config.certifi.where()
    )
    monkeypatch.setenv("SSL_CERT_DIR", "/unused/direct-ca-directory")
    original = ssl.create_default_context
    requested = []

    def build(**kwargs):
        requested.append(kwargs)
        return original(**kwargs)

    monkeypatch.setattr(ssl, "create_default_context", build)
    gateway._tls_context.cache_clear()
    try:
        assert gateway.entry_assistant_selection(active(settings)) is not None
        assert requested[0].get("cafile") is not None
        assert requested[0].get("capath") is None
    finally:
        gateway._tls_context.cache_clear()


async def test_direct_review_disconnect_after_connect_sends_no_post(store, settings, monkeypatch):
    disconnected = asyncio.Event()
    observed = asyncio.get_running_loop().create_future()
    connect = httpcore.AnyIOBackend.connect_tcp

    async def connect_then_disconnect(*args, **kwargs):
        stream = await connect(*args, **kwargs)
        disconnected.set()
        return stream

    async def provider(reader, writer):
        try:
            raw = await reader.read(4096)
            observed.set_result(raw)
            if raw:
                writer.write(b"HTTP/1.1 502 Bad Gateway\r\nContent-Length: 0\r\n\r\n")
                await writer.drain()
        finally:
            writer.close()
            await writer.wait_closed()

    monkeypatch.setattr(httpcore.AnyIOBackend, "connect_tcp", connect_then_disconnect)
    async with await asyncio.start_server(provider, "127.0.0.1", 0) as server:
        port = server.sockets[0].getsockname()[1]
        settings = active(settings).model_copy(
            update={"supervisor_model_url": f"http://127.0.0.1:{port}"}
        )
        a = item("A")
        result = await example_review.review(
            store,
            settings,
            example_review.ExampleReviewInput.model_validate({"items": [a]}),
            batch_key([a]),
            disconnected.is_set,
        )
        assert await asyncio.wait_for(observed, 5) == b""
    assert result.items[0].state == "not_sent"
    async with store.sessions() as db:
        call = (await db.scalars(select(ModelCall))).one()
        assert call.input_tokens == call.output_tokens == call.estimated_cost_cny == 0


async def test_complete_review_response_settles_before_transport_close(
    store, settings, monkeypatch
):
    closing, release, client_closed = asyncio.Event(), asyncio.Event(), asyncio.Event()

    class DelayedClose(httpx.AsyncByteStream):
        async def __aiter__(self):
            yield json.dumps(completion()).encode()

        async def aclose(self):
            closing.set()
            await release.wait()

    class SlowTransport(httpx.MockTransport):
        async def aclose(self):
            await release.wait()
            client_closed.set()

    monkeypatch.setattr(
        gateway,
        "_direct_http",
        lambda: httpx.AsyncClient(
            transport=SlowTransport(lambda _: httpx.Response(200, stream=DelayedClose()))
        ),
    )
    settings = active(settings)
    a = item("A")
    body = example_review.ExampleReviewInput.model_validate({"items": [a]})
    task = asyncio.create_task(
        example_review.review(store, settings, body, batch_key([a]), lambda: False)
    )
    try:
        await asyncio.wait_for(closing.wait(), 5)
        review = await asyncio.wait_for(asyncio.shield(task), 0.5)
        assert not client_closed.is_set()
        assert review.items[0].verdict == "mismatch"
        async with store.sessions() as db:
            bill = (await db.scalars(select(ModelCall))).one()
            assert (bill.input_tokens, bill.output_tokens) == (62, 15)
    finally:
        release.set()
        await asyncio.wait_for(client_closed.wait(), 5)
        await asyncio.gather(task, return_exceptions=True)


@pytest.mark.parametrize("model", [None, "invalid\x00model"])
async def test_unidentified_provider_preserves_usage_without_pricing(
    store, settings, monkeypatch, model
):
    settings = active(settings)
    payload = completion()
    payload["model"] = model
    monkeypatch.setattr(
        gateway,
        "_direct_http",
        lambda: httpx.AsyncClient(
            transport=httpx.MockTransport(lambda _: httpx.Response(200, json=payload))
        ),
    )
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(create_app(settings, store)), base_url="http://agent.test"
    ) as client:
        response = await post(client, settings, [item("A")])
        assert response.status_code == 200, response.text
        assert response.json()["items"][0]["state"] == "failed_observed"
    async with store.sessions() as db:
        call = (await db.scalars(select(ModelCall))).one()
        assert (call.input_tokens, call.output_tokens) == (62, 15)
        assert call.pricing is None and call.estimated_cost_cny is None
