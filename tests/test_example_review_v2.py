import asyncio
import json
from datetime import UTC, datetime, timedelta
from hashlib import sha256
from uuid import uuid4

import httpx
import pytest
from pydantic import SecretStr
from sqlalchemy import select, update

from tsz_agent.app import create_app
from tsz_agent.clients.tsz import TaskError
from tsz_agent.storage import ModelCall
from tsz_agent.supervisor import example_review, example_review_store, gateway

PATH = "/v2/lexicon/entry-assistant/direct/review-examples-v2"
PROFILE = "deepseek-api-v1"


def item(label):
    return {
        "review_key": sha256(f"{uuid4()}:{label}".encode()).hexdigest(),
        "content": {
            "kind": "translation",
            "headword": "bank",
            "target_locale": "en-GB",
            "medium_locale": "zh-Hans",
            "example": label,
            "translation": "测试译文",
        },
    }


def batch_key(items):
    return sha256(
        "\n".join(
            ["tsz-example-review-batch-v2", PROFILE, *(row["review_key"] for row in items)]
        ).encode()
    ).hexdigest()


def active(settings):
    return settings.model_copy(
        update={
            "supervisor_enabled": True,
            "entry_assistant_model": "deepseek-flash",
            "deepseek_api_key": SecretStr("test-key"),
        }
    )


async def post(client, settings, items, **body):
    return await client.post(
        PATH,
        json={"items": items, **body},
        headers={
            "Authorization": "Bearer " + settings.api_token.get_secret_value(),
            "X-TSZ-Entry-Assistant-Profile": PROFILE,
            "X-TSZ-Review-Batch": batch_key(items),
        },
    )


async def test_review_v2_regrouping_reuses_unchanged_item_and_binds_response(
    settings, store, monkeypatch
):
    settings = active(settings)
    calls = []

    async def model(config, instruction, context, *, selection, call=None):
        calls.append([row["example"] for row in context["items"]])
        assert all("review_key" not in row for row in context["items"])
        return {
            "checks": [{"index": row["index"], "verdict": "consistent"} for row in context["items"]]
        }, {"model": "deepseek-flash", "input_tokens": 32, "output_tokens": 12}

    monkeypatch.setattr(gateway, "complete_entry_assistant", model)
    a, b, b_changed = item("A"), item("B"), item("B edited")
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(create_app(settings, store)), base_url="http://agent.test"
    ) as client:
        original = await post(client, settings, [a, b])
        assert original.status_code == 200, original.text
        second = await post(client, settings, [b_changed, a])
        assert second.status_code == 200, second.text
        assert second.json()["batch_key"] == batch_key([b_changed, a])
        assert second.json()["profile"] == PROFILE
        results = {result["review_key"]: result for result in second.json()["items"]}
        assert results[a["review_key"]] == original.json()["items"][0]
        assert results[b_changed["review_key"]]["state"] == "succeeded"
        mismatch = await post(client, settings, [{**a, "content": b["content"]}])
        assert mismatch.status_code == 409
    assert calls == [["A", "B"], ["B edited"]]
    async with store.sessions() as db:
        assert len((await db.scalars(select(ModelCall))).all()) == 2


async def test_same_review_key_is_independent_in_each_scope(settings, store, monkeypatch):
    settings = active(settings)
    row = item("The bank is steep.")
    body = example_review.ExampleReviewInput.model_validate({"items": [row]})
    batch = batch_key([row])
    calls = []

    async def model(*args, **kwargs):
        calls.append(1)
        return {"checks": [{"index": 0, "verdict": "consistent"}]}, {"model": "deepseek-flash"}

    monkeypatch.setattr(gateway, "complete_entry_assistant", model)
    first = await example_review.review(store, settings, body, batch, lambda: True, "test-run-a")
    assert first.items[0].recoverable
    assert not await example_review_store.read_results(store, [row["review_key"]], "test-run-b")
    second = await example_review.review(store, settings, body, batch, lambda: False, "test-run-b")
    production = await example_review.review(store, settings, body, batch, lambda: False)
    assert second.items[0].state == production.items[0].state == "succeeded"
    assert (
        len({first.items[0].attempt_id, second.items[0].attempt_id, production.items[0].attempt_id})
        == 3
    )
    assert len(calls) == 2


async def test_review_downgrade_cannot_drop_concurrently_committed_evidence(store):
    from alembic.config import Config
    from alembic.migration import MigrationContext
    from alembic.operations import Operations
    from alembic.script import ScriptDirectory
    from sqlalchemy import text

    revision = ScriptDirectory.from_config(Config("alembic.ini")).get_revision(
        "0012_example_review_v2"
    )
    assert revision is not None
    migration = revision.module

    def downgrade(connection):
        with Operations.context(MigrationContext.configure(connection)):
            migration.downgrade()

    key = "b" * 64
    async with store.engine.connect() as owner, store.engine.connect() as migrator:
        transaction = await owner.begin()
        await owner.execute(
            text(
                "INSERT INTO agent_example_review_batches (key,fingerprint,attempts,item_keys) "
                "VALUES (:key,:key,'[]','[]')"
            ),
            {"key": key},
        )
        pid = await migrator.scalar(text("SELECT pg_backend_pid()"))
        pending = asyncio.create_task(migrator.run_sync(downgrade))
        try:
            async with store.engine.connect() as observer, asyncio.timeout(5):
                while (
                    not await observer.scalar(
                        text(
                            "SELECT EXISTS (SELECT 1 FROM pg_locks WHERE pid=:pid AND NOT granted)"
                        ),
                        {"pid": pid},
                    )
                    and not pending.done()
                ):
                    await asyncio.sleep(0.01)
            await transaction.commit()
            with pytest.raises(RuntimeError, match="retained example review evidence"):
                await asyncio.wait_for(pending, 5)
        finally:
            if transaction.is_active:
                await transaction.rollback()
            if not pending.done():
                await asyncio.wait_for(pending, 5)
            await migrator.rollback()
    async with store.sessions() as db:
        assert (
            await db.scalar(
                text("SELECT key FROM agent_example_review_batches WHERE key=:key"), {"key": key}
            )
            == key
        )


async def test_review_v2_concurrent_regrouping_and_unknown_never_redispatch(
    settings, store, monkeypatch
):
    settings = active(settings)
    started, release = asyncio.Event(), asyncio.Event()
    calls = []

    async def model(config, instruction, context, *, selection, call=None):
        calls.append([row["example"] for row in context["items"]])
        if calls[-1] == ["A"]:
            started.set()
            await release.wait()
            raise TaskError("entry_assistant_provider_failure", retryable=False)
        return {"checks": [{"index": 0, "verdict": "consistent"}]}, {"model": "deepseek-flash"}

    monkeypatch.setattr(gateway, "complete_entry_assistant", model)
    a, b = item("A"), item("B")
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(create_app(settings, store)), base_url="http://agent.test"
    ) as client:
        first = asyncio.create_task(post(client, settings, [a]))
        await asyncio.wait_for(started.wait(), 5)
        second = await post(client, settings, [b, a])
        release.set()
        assert second.status_code == 200, second.text
        assert [row["state"] for row in second.json()["items"]] == ["succeeded", "dispatching"]
        assert (await first).json()["items"][0]["state"] == "unknown"
        replay = await post(client, settings, [a])
        result = replay.json()["items"][0]
        assert result["state"] == "unknown"
        denied = await post(
            client,
            settings,
            [a],
            recover=[{"review_key": a["review_key"], "attempt_id": result["attempt_id"]}],
        )
        assert denied.status_code == 409
    assert calls == [["A"], ["B"]]


async def test_review_v2_explicit_recovery_of_unsent_item_is_idempotent(
    settings, store, monkeypatch
):
    settings = active(settings)
    a = item("A")
    body = example_review.ExampleReviewInput.model_validate({"items": [a]})
    calls = []

    async def model(config, instruction, context, *, selection, call=None):
        calls.append(1)
        return {"checks": [{"index": 0, "verdict": "unclear"}]}, {"model": "deepseek-flash"}

    monkeypatch.setattr(gateway, "complete_entry_assistant", model)
    stopped = await example_review.review(store, settings, body, batch_key([a]), lambda: True)
    assert stopped.items[0].state == "not_sent"
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(create_app(settings, store)), base_url="http://agent.test"
    ) as client:
        polling = await post(client, settings, [a])
        assert polling.json()["items"][0]["state"] == "not_sent"
        assert not calls
        recover = [{"review_key": a["review_key"], "attempt_id": str(stopped.items[0].attempt_id)}]
        assert (await post(client, settings, [a], recover=recover)).json()["items"][0][
            "state"
        ] == "succeeded"
        assert (await post(client, settings, [a], recover=recover)).json()["items"][0][
            "state"
        ] == "succeeded"
    assert calls == [1]
    async with store.sessions() as db:
        records = (await db.scalars(select(ModelCall))).all()
        assert len(records) == 2
        assert any(row.estimated_cost_cny == 0 and row.output_tokens == 0 for row in records)


async def test_real_asgi_receive_waits_for_disconnect_before_dispatch(settings, store, monkeypatch):
    settings = active(settings)
    items = [item("A")]
    reserved, delivered = asyncio.Event(), asyncio.Event()
    reserve = example_review_store.reserve

    async def reserve_wait(*args, **kwargs):
        result = await reserve(*args, **kwargs)
        reserved.set()
        await delivered.wait()
        await asyncio.sleep(0)
        return result

    async def forbidden(*args, **kwargs):
        pytest.fail("a disconnected client must not dispatch a paid review")

    monkeypatch.setattr(example_review_store, "reserve", reserve_wait)
    monkeypatch.setattr(gateway, "complete_entry_assistant", forbidden)
    sent = False

    async def receive():
        nonlocal sent
        if not sent:
            sent = True
            return {
                "type": "http.request",
                "body": json.dumps({"items": items}).encode(),
                "more_body": False,
            }
        await reserved.wait()
        await asyncio.sleep(0)
        delivered.set()
        return {"type": "http.disconnect"}

    async def send(message):
        pass

    await asyncio.wait_for(
        create_app(settings, store)(
            {
                "type": "http",
                "asgi": {"version": "3.0", "spec_version": "2.4"},
                "method": "POST",
                "path": PATH,
                "root_path": "",
                "scheme": "http",
                "query_string": b"",
                "headers": [
                    (b"content-type", b"application/json"),
                    (b"authorization", b"Bearer " + settings.api_token.get_secret_value().encode()),
                    (b"x-tsz-entry-assistant-profile", PROFILE.encode()),
                    (b"x-tsz-review-batch", batch_key(items).encode()),
                ],
            },
            receive,
            send,
        ),
        5,
    )
    persisted = await example_review_store.read_results(store, [items[0]["review_key"]])
    assert persisted[items[0]["review_key"]].reason == "example_review_not_sent"


async def test_known_result_is_settled_despite_caller_cancellation(settings, store, monkeypatch):
    settings = active(settings)
    a = item("A")
    body = example_review.ExampleReviewInput.model_validate({"items": [a]})
    started, release = asyncio.Event(), asyncio.Event()
    finish = example_review_store.finish

    async def pause(*args, **kwargs):
        started.set()
        await release.wait()
        await finish(*args, **kwargs)

    async def model(*args, **kwargs):
        return {"checks": [{"index": 0, "verdict": "consistent"}]}, {
            "model": "deepseek-flash",
            "input_tokens": 10,
            "output_tokens": 3,
        }

    monkeypatch.setattr(example_review_store, "finish", pause)
    monkeypatch.setattr(gateway, "complete_entry_assistant", model)
    first = asyncio.create_task(
        example_review.review(store, settings, body, batch_key([a]), lambda: False)
    )
    await asyncio.wait_for(started.wait(), 5)
    first.cancel()
    await asyncio.sleep(0)
    release.set()
    with pytest.raises(asyncio.CancelledError):
        await first
    replay = await example_review.review(store, settings, body, batch_key([a]), lambda: False)
    assert replay.items[0].state == "succeeded"
    async with store.sessions() as db:
        call = (await db.scalars(select(ModelCall))).one()
        assert (call.input_tokens, call.output_tokens) == (10, 3)


async def test_cached_long_items_do_not_take_the_new_items_budget(store, settings, monkeypatch):
    settings = active(settings)
    sent = []

    async def model(cfg, instruction, context, *, selection, call=None):
        sent.append([row["example"] for row in context["items"]])
        return {
            "checks": [{"index": row["index"], "verdict": "consistent"} for row in context["items"]]
        }, {"model": "deepseek-flash"}

    monkeypatch.setattr(gateway, "complete_entry_assistant", model)
    a, b, c = item("A"), item("B"), item("C")
    for row in (a, b):
        row["content"].pop("translation")
        row["content"].update({"kind": "usage", "meanings": ["词" * 5000] * 3})
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(create_app(settings, store)), base_url="http://agent.test"
    ) as client:
        for submitted in ([a], [b], [a, b, c]):
            result = await post(client, settings, submitted)
            assert result.status_code == 200, result.text
            assert all(row["state"] == "succeeded" for row in result.json()["items"])
    assert sent == [["A"], ["B"], ["C"]]
    async with store.sessions() as db:
        record = await db.get(example_review_store.ReviewBatch, ("", batch_key([a, b, c])))
        assert record.item_keys == [row["review_key"] for row in (a, b, c)]
        assert record.attempts[0]["items"] == [c["review_key"]]


async def test_connect_failure_is_zero_cost_and_recovery_cannot_be_repeated(
    store, settings, monkeypatch
):
    settings = active(settings)
    attempts = []

    def provider(request):
        attempts.append(request)
        raise httpx.ConnectError("connection was not established")

    monkeypatch.setattr(
        gateway, "_direct_http", lambda: httpx.AsyncClient(transport=httpx.MockTransport(provider))
    )
    items = [item("A")]
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(create_app(settings, store)), base_url="http://agent.test"
    ) as client:
        stopped = (await post(client, settings, items)).json()["items"][0]
        assert stopped["state"] == "not_sent" and stopped["recoverable"]
        recover = [{"review_key": stopped["review_key"], "attempt_id": stopped["attempt_id"]}]
        stopped_again = (await post(client, settings, items, recover=recover)).json()["items"][0]
        assert stopped_again["state"] == "not_sent" and not stopped_again["recoverable"]
        status = await client.post(
            PATH.replace("review-examples-v2", "review-status-v2"),
            json={"keys": [stopped["review_key"]]},
            headers={
                "Authorization": "Bearer " + settings.api_token.get_secret_value(),
                "X-TSZ-Entry-Assistant-Profile": PROFILE,
            },
        )
        assert status.json()["items"] == [stopped_again]
        assert (await post(client, settings, items, recover=recover)).json()["items"] == [
            stopped_again
        ]
    assert len(attempts) == 2
    async with store.sessions() as db:
        bills = (await db.scalars(select(ModelCall))).all()
        assert len(bills) == 2
        assert all(bill.estimated_cost_cny == 0 for bill in bills)


@pytest.mark.parametrize(
    "case", ["cancel_dispatch_commit", "settlement_timeout", "expired_after_transport"]
)
async def test_review_preserves_confirmed_unsent_attempt(store, settings, monkeypatch, case):
    settings = active(settings)
    a = item("A")
    body = example_review.ExampleReviewInput.model_validate({"items": [a]})
    batch = batch_key([a])
    dispatch = example_review_store.begin_dispatch
    stop = example_review_store.stop_before_send
    posted = 0

    async def dispatch_and_cancel(*args, **kwargs):
        dispatched = await dispatch(*args, **kwargs)
        assert dispatched
        raise asyncio.CancelledError

    async def stop_after_transient_timeout(*args, **kwargs):
        monkeypatch.setattr(example_review_store, "stop_before_send", stop)
        raise TimeoutError

    def provider(request):
        nonlocal posted
        posted += 1
        raise httpx.ConnectError("connection was not opened")

    if case == "cancel_dispatch_commit":
        monkeypatch.setattr(example_review_store, "begin_dispatch", dispatch_and_cancel)
    elif case == "settlement_timeout":
        monkeypatch.setattr(example_review_store, "stop_before_send", stop_after_transient_timeout)
    else:

        async def expire_attempt(*args, **kwargs):
            async with store.sessions.begin() as db:
                await db.execute(
                    update(example_review_store.ReviewItem)
                    .where(example_review_store.ReviewItem.key == a["review_key"])
                    .values(state="unknown", deadline=None, reason="example_review_result_unknown")
                )
            await stop(*args, **kwargs)

        monkeypatch.setattr(example_review_store, "stop_before_send", expire_attempt)
    monkeypatch.setattr(
        gateway, "_direct_http", lambda: httpx.AsyncClient(transport=httpx.MockTransport(provider))
    )
    operation = example_review.review(store, settings, body, batch, lambda: False)
    if case == "cancel_dispatch_commit":
        with pytest.raises(asyncio.CancelledError):
            await operation
    else:
        try:
            await operation
        except TaskError as exc:
            assert exc.code == "example_review_unavailable"
    replay = await example_review.review(store, settings, body, batch, lambda: False)
    assert replay.items[0].state == "not_sent" and replay.items[0].recoverable
    assert posted == (0 if case == "cancel_dispatch_commit" else 1)
    async with store.sessions() as db:
        call = (await db.scalars(select(ModelCall))).one()
        assert call.id == replay.items[0].attempt_id
        assert call.estimated_cost_cny == 0


async def test_expired_reservations_regroup_without_reversing_ledger_lock_order(store):
    keys = [f"{i:064x}" for i in range(1, 5)]

    async def reserve(selected):
        return await example_review_store.reserve(
            store,
            example_review.batch_id(selected),
            sha256(":".join(selected).encode()).hexdigest(),
            {key: key for key in selected},
            {},
            None,
            {"model": "deepseek-flash"},
            2400,
            lambda _: True,
        )

    x, y = await reserve([keys[0], keys[3]]), await reserve([keys[1], keys[2]])
    assert x is not None and y is not None
    async with store.sessions.begin() as db:
        await db.execute(
            update(example_review_store.ReviewItem)
            .where(example_review_store.ReviewItem.key.in_(keys))
            .values(deadline=datetime.now(UTC) - timedelta(seconds=1))
        )
    a, b = await asyncio.wait_for(
        asyncio.gather(reserve([keys[0], keys[2]]), reserve([keys[1], keys[3]])), 5
    )
    assert (a, b) == (None, None)
    async with store.sessions() as db:
        bills = (await db.scalars(select(ModelCall))).all()
        assert {bill.id for bill in bills} == {x[0], y[0]}
        assert all(bill.estimated_cost_cny == 0 for bill in bills)


@pytest.mark.parametrize(
    ("trigger", "observed"), [("costs", False), ("preview", False), ("preview", True)]
)
async def test_persisted_evidence_can_settle_without_redispatch(
    store, settings, monkeypatch, trigger, observed
):
    settings = active(settings)
    row = item("A")
    call_count = 0

    def provider(_):
        nonlocal call_count
        call_count += 1
        if not observed:
            raise httpx.ConnectError("connection was not opened")
        return httpx.Response(
            200,
            json={
                "model": "deepseek-flash",
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {
                            "content": '{"checks":[{"index":0,"verdict":"consistent"}]}',
                        },
                    }
                ],
                "usage": {"prompt_tokens": 9, "completion_tokens": 2},
            },
        )

    async def locked(*args, **kwargs):
        raise TimeoutError

    monkeypatch.setattr(
        gateway,
        "_direct_http",
        lambda: httpx.AsyncClient(transport=httpx.MockTransport(provider)),
    )
    headers = {
        "Authorization": "Bearer " + settings.api_token.get_secret_value(),
        "X-TSZ-Entry-Assistant-Profile": PROFILE,
        "X-TSZ-Ledger-Version": "2",
    }
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(create_app(settings, store)), base_url="http://agent.test"
    ) as client:
        with monkeypatch.context() as settling:
            settling.setattr(
                example_review_store, "finish" if observed else "stop_before_send", locked
            )
            assert (await post(client, settings, [row])).status_code == 503
        if trigger == "costs":
            async with store.sessions.begin() as db:
                await db.execute(
                    update(example_review_store.ReviewItem)
                    .where(example_review_store.ReviewItem.key == row["review_key"])
                    .values(deadline=datetime.now(UTC) - timedelta(seconds=1))
                )
        path = PATH.replace("review-examples-v2", "review-status-v2")
        body = {"keys": [row["review_key"]]}
        status = await client.post(path, headers=headers, json=body)
        pending = status.json()["items"][0]
        assert pending["state"] == "dispatching"
        assert pending["reason"] == "example_review_settlement_pending"
        async with store.sessions() as db:
            call = (await db.scalars(select(ModelCall))).one()
            assert call.metrics is None  # Status is still strictly read-only.
        if trigger == "costs":
            costs = await client.get("/v1/model-costs/overview", headers=headers)
            assert costs.json()["total"]["unknown_calls"] == 0
        else:
            replay = await post(client, settings, [row])
            assert replay.status_code == 200
        status = await client.post(path, headers=headers, json=body)
        settled = status.json()["items"][0]
        assert settled["attempt_id"] == pending["attempt_id"]
        if observed:
            assert settled["state"] == "succeeded" and settled["verdict"] == "consistent"
        else:
            assert settled["state"] == "not_sent" and settled["recoverable"]
    async with store.sessions() as db:
        bill = (await db.scalars(select(ModelCall))).one()
        assert (bill.input_tokens, bill.output_tokens) == ((9, 2) if observed else (0, 0))
    assert call_count == 1


async def test_cost_overview_reconciles_expired_unsent_without_recovery(
    store, settings, monkeypatch
):
    async def forbidden(*args, **kwargs):
        pytest.fail("reading status or costs must not call the provider")

    monkeypatch.setattr(gateway, "complete_entry_assistant", forbidden)
    keys = ["a" * 64, "b" * 64]
    attempts = []
    for key in keys:
        result = await example_review_store.reserve(
            store,
            example_review.batch_id([key]),
            key,
            {key: key},
            {},
            None,
            {"model": "deepseek-flash"},
            2400,
            lambda _: True,
        )
        assert result is not None
        attempts.append(result[0])
    assert await example_review_store.begin_dispatch(store, attempts[1], [keys[1]], lambda: False)
    async with store.sessions.begin() as db:
        await db.execute(
            update(example_review_store.ReviewItem)
            .where(example_review_store.ReviewItem.key.in_(keys))
            .values(deadline=datetime.now(UTC) - timedelta(seconds=1))
        )
    headers = {
        "Authorization": "Bearer " + settings.api_token.get_secret_value(),
        "X-TSZ-Entry-Assistant-Profile": PROFILE,
        "X-TSZ-Ledger-Version": "2",
    }
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(create_app(settings, store)), base_url="http://agent.test"
    ) as client:
        status = await client.post(
            PATH.replace("review-examples-v2", "review-status-v2"),
            json={"keys": keys},
            headers=headers,
        )
        assert status.status_code == 200
        assert {row["review_key"]: row["state"] for row in status.json()["items"]} == {
            keys[0]: "not_sent",
            keys[1]: "unknown",
        }
        async with store.sessions() as db:
            assert (await db.get(ModelCall, attempts[0])).metrics is None
        first = await client.get("/v1/model-costs/overview", headers=headers)
        assert first.status_code == 200, first.text
        assert first.json()["total"]["unknown_calls"] == 1
        again = await client.get("/v1/model-costs/overview", headers=headers)
        for key in ("unknown_calls", "priced_calls", "total_calls", "estimated_cost_cny"):
            assert again.json()["total"][key] == first.json()["total"][key]
    async with store.sessions() as db:
        assert (await db.get(ModelCall, attempts[0])).estimated_cost_cny == 0
        assert (await db.get(ModelCall, attempts[1])).metrics is None
