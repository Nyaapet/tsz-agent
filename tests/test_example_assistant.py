import asyncio
import json
from copy import deepcopy
from uuid import UUID, uuid4

import pytest
from candidate_chat import chat_client
from pydantic import SecretStr
from sqlalchemy import select
from test_example_candidates import EXAMPLES, SOURCE, generation, translated_items
from test_supervisor import new_run

from tsz_agent.storage import ModelCall
from tsz_agent.supervisor import gateway, workflow
from tsz_agent.supervisor.lexicon import Input
from tsz_agent.supervisor.runtime import SupervisorRun

PATH = "/v2/lexicon/example-assistant"


@pytest.fixture
async def chat(store, settings, monkeypatch):
    settings.supervisor_enabled = True
    settings.deepseek_api_key = SecretStr("offline-test")
    settings.supervisor_model_url = "http://127.0.0.1:1"
    body = generation()

    async def generate(settings, instruction, context, **kwargs):
        items = translated_items() if "example_options" in context else EXAMPLES
        return {"items": items}, {"model": "deepseek-flash"}

    monkeypatch.setattr(gateway, "complete", generate)
    await workflow.advance(store, settings, body, mode="shared")
    payload = {
        "request_id": str(uuid4()),
        "candidate_revision": 2,
        "source_run_id": str(body.scope.run_id),
        "generation": new_run(body, actor_id=uuid4()).model_dump(mode="json"),
        "target": {"index": 1},
        "question": "请改成疑问句并补上译文。",
        "history": [{"role": "user", "content": "这是名词吗？"}],
        "current": {"text": "Tomorrow is Monday.", "level": "A1", "translation": ""},
    }
    proposal = {
        "result_type": "proposal",
        "answer": "将系动词提前。",
        "changes": [
            {"field": "text", "before": "Tomorrow is Monday.", "after": "Is tomorrow Monday?"},
            {"field": "level", "before": "A1", "after": "A2"},
            {"field": "translation", "before": "", "after": "明天是星期一吗？"},
        ],
        "source_indices": [0],
    }
    async with chat_client(store, settings, monkeypatch, payload, proposal) as state:
        client, *_ = state
        client.headers["x-tsz-next-section-candidates"] = "v1"
        yield state


async def test_example_assistant_requires_section_capability_before_spending(chat):
    client, body, _, calls, _ = chat
    del client.headers["x-tsz-next-section-candidates"]
    assert (await client.post(PATH, json=body)).status_code == 422
    assert not calls


async def test_original_index_and_edited_copy_are_bound_to_one_question(chat, store):
    client, body, proposal, calls, _ = chat
    response = await client.post(PATH, json=body)
    assert response.status_code == 200, response.text
    assert response.json() == {
        "request_id": body["request_id"],
        "candidate_revision": 2,
        "result_type": "proposal",
        "answer": proposal["answer"],
        "changes": proposal["changes"],
        "sources": [SOURCE],
    }
    assert (await client.post(PATH, json=body)).json() == response.json()
    current = deepcopy(body)
    scope = current["generation"]["scope"]
    scope["meanings"] = scope.pop("senses")
    replay = await client.post(PATH, json=current, headers={"X-TSZ-Meaning": "v1"})
    assert replay.json() == response.json()
    conflict = await client.post(PATH, json={**body, "target": {"index": 0}})
    assert conflict.status_code == 409 and conflict.json()["code"] == "run_scope_changed"
    assert len(calls) == 1 and "tools" not in calls[0]
    context = json.loads(calls[0]["messages"][1]["content"])
    assert context["original"] == {
        "text": "Tomorrow is Sunday.",
        "level": "A1",
        "translation": "明天是星期天。",
    }
    assert context["pre_a1_allowed"] is False
    assert context["current"] == body["current"]
    assert context["history"] == body["history"] and context["target"] == {"index": 1}
    assert context["sense"] == {"pos": "noun", "gloss": "明天"}
    assert EXAMPLES[0]["text"] not in str(context)
    assert not ({"actor_id", "entry_id", "request_id"} & context.keys())
    lookup = await client.post("/v2/lexicon/candidates", json=body["generation"])
    candidate = lookup.json()["candidate"]
    assert candidate["result"]["proposals"]["examples"] == EXAMPLES
    async with store.sessions() as db:
        run = await db.get(SupervisorRun, UUID(body["request_id"]))
        bill = (await db.scalars(select(ModelCall))).one()
    assert (bill.input_tokens, bill.output_tokens) == (15, 8)
    assert run.receipts["_direct_budget"]["requests"] == 1
    assert all(
        value not in str((run.view, run.receipts))
        for value in (body["question"], proposal["answer"], body["current"]["text"])
    )


async def test_legacy_example_candidate_without_preferences_or_translation(chat, store, settings):
    client, body, proposal, calls, _ = chat
    del body["generation"]["scope"]["example_options"]
    fresh = Input.model_validate(body["generation"])
    await workflow.advance(store, settings, fresh, mode="shared")
    body["source_run_id"] = str(fresh.scope.run_id)
    proposal.update(result_type="answer", changes=[], source_indices=[])
    response = await client.post(PATH, json=body)
    assert response.status_code == 200 and not response.json()["changes"]
    context = json.loads(calls[0]["messages"][1]["content"])
    assert context["original"]["translation"] == ""


async def test_invalid_and_stale_targets_cannot_spend(chat, store, settings):
    client, body, _, calls, _ = chat
    for key, value in [("source_run_id", str(uuid4())), ("target", {"index": 2})]:
        response = await client.post(PATH, json={**body, key: value})
        assert response.status_code == 409 and response.json()["code"] == "candidate_stale"
    for key, value in [("scene", "改场景"), ("snapshot_id", "b" * 64), ("medium", "zh-Hant")]:
        changed = deepcopy(body)
        scope = changed["generation"]["scope"]
        (scope["example_options"] if key == "scene" else scope)[key] = value
        response = await client.post(PATH, json=changed)
        assert response.status_code == 409 and response.json()["code"] == "candidate_stale"
    for current in (
        {"text": " "},
        {"level": "A3"},
        {"text": "x" * 501},
        {"translation": "\n"},
        {"translation": "y" * 501},
    ):
        changed = {**body, "current": {**body["current"], **current}}
        assert (await client.post(PATH, json=changed)).status_code == 422
    for overrides in (
        {"target": {"index": -1}},
        {"target": {"index": True}},
        {"request_id": str(UUID(int=0))},
        {"history": body["history"] * 7},
        {"question": " "},
    ):
        assert (await client.post(PATH, json={**body, **overrides})).status_code == 422
    bad_scope = deepcopy(body)
    del bad_scope["generation"]["scope"]["example_options"]
    bad_scope["generation"]["scope"]["senses"] *= 2
    assert (await client.post(PATH, json=bad_scope)).status_code == 422
    settings.supervisor_enabled = False
    assert not (await client.get("/v2/lexicon/capability")).json()["example_review"]
    assert (await client.post(PATH, json=body)).status_code == 503
    settings.supervisor_enabled = True
    del client.headers["x-tsz-next-shared-candidates"]
    assert (await client.post(PATH, json=body)).status_code == 422
    del client.headers["Authorization"]
    assert (await client.post(PATH, json=body)).status_code == 401
    assert not calls
    async with store.sessions() as db:
        assert await db.scalar(select(ModelCall)) is None


@pytest.mark.parametrize(
    "invalid",
    [
        {"changes": [{"field": "sense", "before": "", "after": "0"}]},
        {"changes": [{"field": "level", "before": "A1", "after": "A2"}] * 2},
        {
            "changes": [
                {
                    "field": "text",
                    "before": "Tomorrow is Sunday.",
                    "after": "Is it Sunday tomorrow?",
                }
            ]
        },
        {"changes": [{"field": "translation", "before": "", "after": " "}]},
        {"changes": [{"field": "level", "before": "A1", "after": "A1"}]},
        {"changes": [{"field": "level", "before": "A1", "after": "B3"}]},
        {"changes": [{"field": "level", "before": "A1", "after": "Pre-A1"}]},
        {"changes": [{"field": "translation", "before": "", "after": "x" * 501}]},
        {"result_type": "answer"},
        {"changes": []},
        {"source_indices": [1]},
    ],
    ids=[
        "illegal",
        "duplicate",
        "before",
        "empty",
        "unchanged",
        "level",
        "unrequested_intro",
        "length",
        "answer",
        "missing",
        "source",
    ],
)
async def test_model_may_only_propose_valid_changes_to_current_copy(chat, store, invalid):
    client, body, proposal, calls, _ = chat
    proposal.update(invalid)
    for _ in range(2):
        response = await client.post(PATH, json=body)
        assert response.status_code == 503 and response.json()["code"] == "invalid_output"
    async with store.sessions() as db:
        bill = (await db.scalars(select(ModelCall))).one()
    assert (bill.input_tokens, bill.output_tokens) == (15, 8) and len(calls) == 1


@pytest.mark.parametrize("refresh", [True, False])
async def test_stale_and_unknown_replies_do_not_trigger_another_charge(
    chat, store, settings, refresh
):
    client, body, proposal, calls, provider = chat
    if not refresh:
        proposal.clear()
    started, release = provider.block = (asyncio.Event(), asyncio.Event())
    first = asyncio.create_task(client.post(PATH, json=body))
    try:
        await asyncio.wait_for(started.wait(), 3)
        duplicate = await client.post(PATH, json=body)
        assert duplicate.status_code == 409 and duplicate.json()["code"] == "request_in_progress"
        if refresh:
            fresh = Input.model_validate(body["generation"])
            await workflow.advance(store, settings, fresh, mode="shared", force_refresh=True)
    finally:
        release.set()
    for response in (await first, await client.post(PATH, json=body)):
        assert response.status_code == (409 if refresh else 503)
        assert response.json()["code"] == ("candidate_stale" if refresh else "result_unknown")
    async with store.sessions() as db:
        bill = (await db.scalars(select(ModelCall))).one()
    assert len(calls) == 1
    if refresh:
        assert (bill.input_tokens, bill.output_tokens) == (15, 8)
    else:
        assert bill.estimated_cost_cny is None


async def test_example_assistant_keeps_single_dispatch_on_malformed_json(chat):
    client, body, _, calls, provider = chat
    provider.replies = [("{", "stop")]
    response = await client.post(PATH, json=body)
    assert response.status_code == 503 and response.json()["code"] == "invalid_output"
    assert len(calls) == 1


def test_pre_a1_example_options():
    from tsz_agent.supervisor.lexicon import ExampleOptions

    levels = ["Pre-A1", "A1", "A2", "B1", "B2", "C1", "C2"]
    options = ExampleOptions(count=7, levels=levels, scene="", requirements="", translate=True)
    assert options.levels == levels
