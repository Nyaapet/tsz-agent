import asyncio
from datetime import UTC, datetime, timedelta
from uuid import UUID, uuid4

import httpx
import pytest
from alembic.config import Config
from alembic.migration import MigrationContext
from alembic.operations import Operations
from alembic.script import ScriptDirectory
from sqlalchemy import select
from sqlalchemy.exc import OperationalError
from test_example_review_v2 import PATH, PROFILE, active, item, post
from test_supervisor import request

from tsz_agent.app import create_app
from tsz_agent.storage import ModelCall
from tsz_agent.supervisor import example_review_store, gateway, runtime, workflow
from tsz_agent.supervisor.lexicon import Material, Proposals, SenseContext, View

ADVANCE = "/v2/lexicon/entry-assistant/direct/advance"
STATUS = PATH.replace("review-examples-v2", "review-status-v2")


def client_for(store, settings):
    return httpx.AsyncClient(
        transport=httpx.ASGITransport(create_app(settings, store)),
        base_url="http://agent.test",
        headers={
            "Authorization": "Bearer " + settings.api_token.get_secret_value(),
            "X-TSZ-Entry-Assistant-Profile": PROFILE,
            "X-TSZ-Ledger-Version": "2",
        },
    )


def transient_commit_error():
    return OperationalError(None, None, OSError(), connection_invalidated=True)


def translated_scope(examples):
    body = request(["translations"])
    body.scope.examples = examples
    body.materials = [Material(source="有道", locator="", excerpt="", status="no_match")]
    return body


async def test_late_generation_settles_usage_without_reopening_expired_step(store):
    actor, run_id = uuid4(), uuid4()
    initial = runtime.Execution[str](
        run_id=run_id, done=False, steps=[runtime.Step(section="definitions", state="pending")]
    )
    snapshot, section, _ = await runtime.claim(
        store, actor, "same", "entry-assistant:test", initial, {}, run_limit=12
    )
    assert section == "definitions"
    call_id = await runtime.reserve_paid_call(store, run_id, section, 32, 2400, "deepseek-flash")
    async with store.sessions.begin() as db:
        run = await db.get(runtime.SupervisorRun, run_id, with_for_update=True)
        run.deadline = datetime.now(UTC) - timedelta(seconds=1)
    previous, _, _ = await runtime.claim(
        store, actor, "same", "entry-assistant:test", initial, {}, run_limit=12
    )
    assert previous["steps"][0]["error"] == "result_unknown"
    view = runtime.Execution[str].model_validate(snapshot)
    view.steps[0].state = "completed"
    evidence = {
        str(call_id): {
            "model": "deepseek-flash",
            "input_tokens": 3,
            "output_tokens": 2,
            "duration_ms": 1,
        }
    }
    assert await runtime.finish_direct(store, view, view.steps[0], {}, evidence) == previous
    assert await runtime.finish_direct(store, view, view.steps[0], {}, evidence) == previous
    async with store.sessions() as db:
        call = await db.get(ModelCall, call_id)
        assert (call.input_tokens, call.output_tokens) == (3, 2)


async def test_reserve_commit_error_does_not_leave_generation_billed_unknown(
    store, settings, monkeypatch
):
    settings = active(settings)
    original = runtime.reserve_paid_call
    payload = translated_scope(["See you tomorrow."]).model_dump(mode="json")

    async def lost(*args, **kwargs):
        assert await original(*args, **kwargs)
        raise transient_commit_error()

    async def never(*args, **kwargs):
        pytest.fail("model must not be called before reservation confirmation")

    monkeypatch.setattr(runtime, "reserve_paid_call", lost)
    monkeypatch.setattr(gateway, "complete_entry_assistant", never)
    async with client_for(store, settings) as client:
        once = await client.post(ADVANCE, json=payload)
        assert once.status_code in {200, 503}
        replay = await client.post(ADVANCE, json=payload)
        assert replay.json()["steps"][0]["error"] != "result_unknown"
    async with store.sessions() as db:
        bill = (await db.scalars(select(ModelCall))).one()
        assert bill.estimated_cost_cny == 0


async def test_review_dispatch_commit_error_allows_recovery_without_call(
    store, settings, monkeypatch
):
    original = example_review_store.begin_dispatch

    async def lost(*args, **kwargs):
        assert await original(*args, **kwargs)
        raise transient_commit_error()

    async def never(*args, **kwargs):
        pytest.fail("model must not be called before dispatch confirmation")

    monkeypatch.setattr(example_review_store, "begin_dispatch", lost)
    monkeypatch.setattr(gateway, "complete_entry_assistant", never)
    settings = active(settings)
    sample = item("A")
    async with client_for(store, settings) as client:
        once = await post(client, settings, [sample])
        assert once.status_code in {200, 503}
        result = (await client.post(STATUS, json={"keys": [sample["review_key"]]})).json()["items"][
            0
        ]
        assert result["state"] == "not_sent" and result["recoverable"]
    async with store.sessions() as db:
        bill = await db.get(ModelCall, UUID(result["attempt_id"]))
        assert bill.estimated_cost_cny == 0


async def test_not_sent_with_persisted_intent_can_be_replayed_before_expiry(
    store, settings, monkeypatch
):
    async def unavailable(*args, **kwargs):
        raise TimeoutError

    async def never(*args, **kwargs):
        pytest.fail("settling must not dispatch")

    settings = active(settings)
    sample = item("A")
    monkeypatch.setattr(gateway, "complete_entry_assistant", never)
    async with client_for(store, settings) as client:
        with monkeypatch.context() as blocked:
            blocked.setattr(example_review_store, "begin_dispatch", unavailable)
            blocked.setattr(example_review_store, "stop_before_send", unavailable)
            assert (await post(client, settings, [sample])).status_code == 503
        pending = (await client.post(STATUS, json={"keys": [sample["review_key"]]})).json()[
            "items"
        ][0]
        assert pending["reason"] == "example_review_settlement_pending"
        settled = (await post(client, settings, [sample])).json()["items"][0]
        assert settled["attempt_id"] == pending["attempt_id"]
        assert settled["recoverable"] and settled["state"] == "not_sent"


async def test_ledger_skips_expired_unsent_attempt_with_locked_bill(store, settings):
    key = item("A")["review_key"]
    claim = await example_review_store.reserve(
        store, key, key, {key: key}, {}, None, {"model": "deepseek-flash"}, 2400, lambda _: True
    )
    attempt, _ = claim
    async with store.sessions.begin() as db:
        row = await db.get(example_review_store.ReviewItem, ("", key), with_for_update=True)
        row.deadline = datetime.now(UTC) - timedelta(seconds=1)
    async with client_for(store, settings) as client:
        async with store.sessions.begin() as blocking:
            await blocking.get(ModelCall, attempt, with_for_update=True)
            result = await asyncio.wait_for(client.get("/v1/model-costs/overview"), 1)
            assert result.status_code == 200
            assert result.json()["total"]["unknown_calls"] == 1
        result = await client.get("/v1/model-costs/overview")
        assert result.json()["total"]["unknown_calls"] == 0


async def test_ledger_continues_after_a_pending_review_bill_is_locked(store, settings, monkeypatch):
    from test_example_review_v2 import batch_key

    async def completed(*args, **kwargs):
        return {"checks": [{"index": 0, "verdict": "consistent"}]}, {
            "model": "deepseek-flash",
            "input_tokens": 4,
            "output_tokens": 2,
        }

    async def fail(*args, **kwargs):
        raise TimeoutError

    settings = active(settings)
    pending = sorted([item("A"), item("B")], key=lambda row: batch_key([row]))
    monkeypatch.setattr(gateway, "complete_entry_assistant", completed)
    async with client_for(store, settings) as client:
        with monkeypatch.context() as blocked:
            blocked.setattr(example_review_store, "finish", fail)
            for row in pending:
                assert (await post(client, settings, [row])).status_code == 503
        async with store.sessions.begin() as blocking:
            first = await blocking.get(
                example_review_store.ReviewItem, ("", pending[0]["review_key"])
            )
            await blocking.get(ModelCall, first.attempt_id, with_for_update=True)
            costs = await asyncio.wait_for(client.get("/v1/model-costs/overview"), 1)
            assert costs.status_code == 200
            status = await client.post(
                STATUS, json={"keys": [row["review_key"] for row in pending]}
            )
            assert {row["review_key"]: row["state"] for row in status.json()["items"]} == {
                pending[0]["review_key"]: "dispatching",
                pending[1]["review_key"]: "succeeded",
            }


async def test_downgrade_refuses_pending_generation_accounting(store):
    rev = ScriptDirectory.from_config(Config("alembic.ini")).get_revision("0012_example_review_v2")
    assert rev is not None
    run_id = uuid4()
    async with store.sessions.begin() as db:
        db.add(
            runtime.SupervisorRun(
                id=run_id,
                actor=uuid4(),
                fingerprint="a" * 64,
                version="entry-assistant:test",
                view={},
                receipts={"_direct_finalization": {"calls": {}}},
            )
        )

    def downgrade(connection):
        with Operations.context(MigrationContext.configure(connection)):
            rev.module.downgrade()

    try:
        async with store.engine.connect() as db:
            try:
                with pytest.raises(RuntimeError, match="pending direct generation settlement"):
                    await db.run_sync(downgrade)
            finally:
                await db.rollback()
    finally:
        async with store.sessions.begin() as db:
            await db.delete(await db.get(runtime.SupervisorRun, run_id))


async def test_replay_does_not_settle_an_unrelated_pending_attempt_in_reused_batch(
    store, settings, monkeypatch
):
    a, b = item("A"), item("B")
    settings = active(settings)
    writes = []
    original_finish = example_review_store.finish

    async def completion(*args, **kwargs):
        return {"checks": [{"index": 0, "verdict": "consistent"}]}, {
            "model": "deepseek-flash",
            "input_tokens": 1,
            "output_tokens": 2,
        }

    async def blocked(store, batch, attempt, keys, **kwargs):
        writes.extend(keys)
        if b["review_key"] in keys:
            raise TimeoutError
        await original_finish(store, batch, attempt, keys, **kwargs)

    monkeypatch.setattr(gateway, "complete_entry_assistant", completion)
    monkeypatch.setattr(example_review_store, "finish", blocked)
    async with client_for(store, settings) as client:
        first = await post(client, settings, [a])
        assert first.status_code == 200
        assert (await post(client, settings, [a, b])).status_code == 503
        writes.clear()
        replay = await post(client, settings, [a])
        assert replay.status_code == 200 and replay.json() == first.json()
        assert writes == []


@pytest.mark.parametrize("usage", [(0, 0), (62, None)])
async def test_review_settles_independent_usage_and_recovers_proven_zero(
    store, settings, monkeypatch, usage
):
    prompt, output = usage
    calls = []

    def provider(_):
        calls.append(1)
        content = (
            '{"checks":[]}'
            if len(calls) == 1
            else '{"checks":[{"index":0,"verdict":"consistent"}]}'
        )
        return httpx.Response(
            200,
            json={
                "model": "deepseek-flash",
                "usage": {"prompt_tokens": prompt, "completion_tokens": output},
                "choices": [{"finish_reason": "stop", "message": {"content": content}}],
            },
        )

    monkeypatch.setattr(
        gateway, "_direct_http", lambda: httpx.AsyncClient(transport=httpx.MockTransport(provider))
    )
    settings = active(settings)
    sample = item("A")
    async with client_for(store, settings) as client:
        response = await post(client, settings, [sample])
        row = response.json()["items"][0]
        charges = (await client.get("/v1/model-calls")).json()
        assert charges["summary"]["input_tokens"] == prompt
        assert charges["summary"]["output_tokens"] == output
        assert charges["summary"]["usage_observed_calls"] == (1 if output is not None else 0)
        assert charges["items"][0]["input_tokens"] == prompt
        assert charges["items"][0]["output_tokens"] == output
        if output == 0:
            assert row["state"] == "failed_unbilled" and row["recoverable"]
            args = {"recover": [{"review_key": row["review_key"], "attempt_id": row["attempt_id"]}]}
            new = (await post(client, settings, [sample], **args)).json()["items"][0]
            assert new["state"] == "succeeded" and new["attempt_id"] != row["attempt_id"]
            assert (await post(client, settings, [sample], **args)).json()["items"][0] == new
            assert len(calls) == 2
        else:
            assert row["state"] == "failed_observed" and not row["recoverable"]
            assert len(calls) == 1


async def test_translation_splits_long_output_and_combines_cache_evidence(settings):
    body = translated_scope(["a" * 500] * 24)
    view = View(
        run_id=body.scope.run_id,
        base_revision=body.scope.base_revision,
        snapshot_id=body.scope.snapshot_id,
        done=False,
        steps=[],
        proposals=Proposals(),
        sources=[],
    )
    calls = []

    async def provider(_, __, context, **kwargs):
        count = len(context["examples"])
        calls.append(count)
        assert count <= 4
        return {"items": [{"example": i, "text": "译文"} for i in range(count)]}, {
            "input_tokens": 100,
            "output_tokens": 200,
            "cache_hit_tokens": 60,
            "cache_miss_tokens": 40,
        }

    response, receipt = await workflow.infer(
        settings, body.scope, "translations", view, complete=provider, entry_assistant=True
    )
    assert [row["example"] for row in response["items"]] == list(range(24))
    assert (receipt["input_tokens"], receipt["cache_hit_tokens"], receipt["cache_miss_tokens"]) == (
        len(calls) * 100,
        len(calls) * 60,
        len(calls) * 40,
    )


def test_multi_call_cache_counts_are_unknown_if_any_part_is_missing():
    receipt = {
        "input_tokens": 100,
        "output_tokens": 20,
        "cache_hit_tokens": 60,
        "cache_miss_tokens": 40,
    }
    workflow.add_token_usage(receipt, {"input_tokens": 100, "output_tokens": 20})
    assert (receipt["input_tokens"], receipt["cache_hit_tokens"], receipt["cache_miss_tokens"]) == (
        200,
        None,
        None,
    )


async def test_translation_refuses_over_budget_batches_before_first_request(
    store, settings, monkeypatch
):
    body = translated_scope(["a" * 500] * 8)
    original = runtime.claim

    async def limited(*args, **kwargs):
        result = await original(*args, **kwargs)
        async with store.sessions.begin() as db:
            run = await db.get(runtime.SupervisorRun, body.scope.run_id, with_for_update=True)
            run.receipts = {
                **run.receipts,
                "_direct_budget": {"requests": 15, "input_bytes": 512, "max_output_tokens": 36000},
            }
        return result

    async def never(*args, **kwargs):
        pytest.fail("all batches must fit before reserving the first one")

    monkeypatch.setattr(runtime, "claim", limited)
    monkeypatch.setattr(gateway, "complete_entry_assistant", never)
    async with client_for(store, active(settings)) as client:
        reply = await client.post(ADVANCE, json=body.model_dump(mode="json"))
        assert reply.status_code == 200
        assert reply.json()["steps"][0]["error"] == "entry_assistant_budget_exhausted"
    async with store.sessions() as db:
        assert (await db.scalars(select(ModelCall))).first() is None


def test_translation_reference_keeps_nonempty_sense_after_blank_slots():
    body = translated_scope(["She likes bass."])
    body.scope.senses = [SenseContext(pos="noun", gloss="")] * 4 + [
        SenseContext(pos="noun", gloss="鲈鱼")
    ]
    view = View(
        run_id=body.scope.run_id,
        base_revision=body.scope.base_revision,
        snapshot_id=body.scope.snapshot_id,
        done=False,
        steps=[],
        proposals=Proposals(),
        sources=[],
    )
    context = workflow.translation_context(body.scope, view, "instruction", 0, 1)
    assert context["reference_senses"] == [{"pos": "noun", "gloss": "鲈鱼"}]


async def test_direct_scope_conflict_is_profiled(store, settings, monkeypatch):
    body = translated_scope(["See you tomorrow."])

    async def completion(*args, **kwargs):
        return {"items": [{"example": 0, "text": "明天见。"}]}, {"model": "deepseek-flash"}

    monkeypatch.setattr(gateway, "complete_entry_assistant", completion)
    async with client_for(store, active(settings)) as client:
        assert (await client.post(ADVANCE, json=body.model_dump(mode="json"))).status_code == 200
        body.scope.headword = "yesterday"
        conflict = await client.post(ADVANCE, json=body.model_dump(mode="json"))
        assert conflict.status_code == 409 and conflict.json()["code"] == "run_scope_changed"
        assert conflict.headers["X-TSZ-Entry-Assistant-Profile"] == PROFILE
