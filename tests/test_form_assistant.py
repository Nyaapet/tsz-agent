import asyncio
import json
from copy import deepcopy
from uuid import UUID, uuid4

import httpx
import pytest
from pydantic import SecretStr
from sqlalchemy import select
from test_supervisor import new_run, request

from tsz_agent.app import create_app
from tsz_agent.storage import ModelCall
from tsz_agent.supervisor import gateway, workflow
from tsz_agent.supervisor.lexicon import Input, Material
from tsz_agent.supervisor.runtime import SupervisorRun

PATH = "/v2/lexicon/form-assistant"
POS = "phrase_verbal_constituent"
SLOT = "phrase_past_participle"
SOURCE = {
    "source": "智能词库",
    "locator": "entry@published-1",
    "excerpt": "make up · made up",
    "status": "found",
}


def form(code, spelling, phonetic):
    variant = {"spelling": spelling, "dict_phonetic": phonetic}
    return {"form_type": code, "is_regular": False, "uk": variant, "us": variant.copy()}


@pytest.fixture
async def chat(store, settings, monkeypatch):
    settings.supervisor_enabled = True
    settings.deepseek_api_key = SecretStr("offline-test")
    settings.supervisor_model_url = "http://127.0.0.1:1"
    body = request(["forms"])
    body.scope.headword = "make up"
    body.scope.catalog = {POS: ["base", "phrase_past", SLOT, "phrase_gerund"]}
    body.materials = [
        Material.model_validate(SOURCE),
        Material(source="有道", locator="", excerpt="", status="no_match"),
    ]
    forms = [
        form("base", "make up", "/meɪk ʌp/"),
        form("phrase_past", "made up", "/meɪd ʌp/"),
        form(SLOT, "made up", "/meɪd ˈʌp/"),
    ]

    async def generate(*args, **kwargs):
        return {"items": [{"pos": POS, "forms": forms}]}, {"model": "deepseek-flash"}

    monkeypatch.setattr(gateway, "complete", generate)
    original = await workflow.advance(store, settings, body, mode="shared")
    assert original.proposals.forms[0].forms[2].form_type == SLOT
    current = deepcopy(forms[2])
    current["us"]["dict_phonetic"] = "/ˈmeɪd ʌp/"
    payload = {
        "request_id": str(uuid4()),
        "candidate_revision": 2,
        "source_run_id": str(body.scope.run_id),
        "generation": new_run(body, actor_id=uuid4()).model_dump(mode="json"),
        "target": {"pos": POS, "form_type": SLOT, "dialect": "us", "field": "dict_phonetic"},
        "question": "只调整美音，给出依据。",
        "history": [{"role": "user", "content": "这是过去分词吗？"}],
        "current": current,
    }
    proposal = {
        "result_type": "proposal",
        "answer": "可按动词短语的读法核对。",
        "changes": [
            {
                "dialect": "us",
                "field": "dict_phonetic",
                "before": "/ˈmeɪd ʌp/",
                "after": "/meɪd ʌp/",
            }
        ],
        "source_indices": [0],
    }
    calls = []

    async def provider(req):
        calls.append(json.loads(req.content))
        if event := getattr(provider, "block", None):
            event[0].set()
            await event[1].wait()
        if not proposal:
            return httpx.Response(502)
        return httpx.Response(
            200,
            json={
                "model": "deepseek-flash",
                "choices": [
                    {"finish_reason": "stop", "message": {"content": json.dumps(proposal)}}
                ],
                "usage": {"prompt_tokens": 15, "completion_tokens": 8},
            },
        )

    monkeypatch.setattr(
        gateway, "_direct_http", lambda: httpx.AsyncClient(transport=httpx.MockTransport(provider))
    )
    headers = {
        "Authorization": "Bearer " + settings.api_token.get_secret_value(),
        "x-tsz-next-shared-candidates": "v1",
    }
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(create_app(settings, store)),
        headers=headers,
        base_url="http://agent.test",
    ) as client:
        yield client, payload, proposal, calls, provider


async def test_only_addressed_form_is_consulted_and_replay_does_not_bill_twice(
    chat, store, settings
):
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
    conflict = await client.post(PATH, json={**body, "question": "换个问题"})
    assert conflict.status_code == 409 and conflict.json()["code"] == "run_scope_changed"
    assert len(calls) == 1 and "tools" not in calls[0]
    context = json.loads(calls[0]["messages"][1]["content"])
    assert (
        context["current"] == body["current"]
        and context["original"]["us"]["dict_phonetic"] == "/meɪd ˈʌp/"
    )
    assert [row["form_type"] for row in context["related_forms"]] == ["base", "phrase_past"]
    assert context["history"] == body["history"] and context["target"] == body["target"]
    assert context["sources"] == [SOURCE]
    assert not ({"actor_id", "entry_id", "request_id"} & context.keys())
    async with store.sessions() as db:
        run = await db.get(SupervisorRun, UUID(body["request_id"]))
        bill = (await db.scalars(select(ModelCall))).one()
    assert (bill.input_tokens, bill.output_tokens) == (15, 8)
    assert run.receipts["_direct_budget"]["requests"] == 1
    stored = str((run.view, run.receipts))
    assert all(
        value not in stored
        for value in (
            body["question"],
            proposal["answer"],
            body["history"][0]["content"],
            "/ˈmeɪd ʌp/",
        )
    )
    settings.supervisor_run_limit = 1
    assert (await client.post(PATH, json={**body, "request_id": str(uuid4())})).status_code == 429
    assert len(calls) == 1


@pytest.mark.parametrize(
    "case",
    [
        "run",
        "slot",
        "snapshot",
        "long_pos",
        "changed_regular",
        "type",
        "field",
        "section",
        "history",
        "blank",
        "header",
        "auth",
    ],
)
async def test_rejects_mismatched_or_untrusted_context_before_spending(chat, case):
    client, body, _, calls, _ = chat
    expected = 422
    if case == "run":
        body["source_run_id"] = str(uuid4())
        expected = 409
    elif case == "slot":
        body["target"]["form_type"] = body["current"]["form_type"] = "phrase_gerund"
        expected = 409
    elif case == "snapshot":
        body["generation"]["scope"]["snapshot_id"] = "b" * 64
        expected = 409
    elif case == "long_pos":
        body["target"]["pos"] = "x" * 81
    elif case == "changed_regular":
        body["current"]["is_regular"] = True
        expected = 409
    elif case == "type":
        body["current"]["form_type"] = "phrase_past"
    elif case == "field":
        del body["target"]["field"]
    elif case == "section":
        body["generation"]["scope"]["sections"] = ["grammar"]
    elif case == "history":
        body["history"] *= 7
    elif case == "blank":
        body["question"] = "   "
    elif case == "header":
        del client.headers["x-tsz-next-shared-candidates"]
    else:
        del client.headers["Authorization"]
        expected = 401
    response = await client.post(PATH, json=body)
    assert response.status_code == expected and not calls


@pytest.mark.parametrize(
    "case",
    [
        "scope",
        "before",
        "empty",
        "duplicate",
        "answer",
        "no_changes",
        "fake",
        "index",
        "multi_ipa",
        "write",
    ],
)
async def test_invalid_model_output_preserves_usage_and_fails_closed(chat, store, case):
    client, body, proposal, calls, _ = chat
    change = proposal["changes"][0]
    if case == "scope":
        change.update(dialect="uk", before="/meɪd ˈʌp/")
    elif case == "before":
        change["before"] = "/meɪd ˈʌp/"
    elif case == "empty":
        change["after"] = " "
    elif case == "duplicate":
        proposal["changes"] *= 2
    elif case == "answer":
        proposal["result_type"] = "answer"
    elif case == "no_changes":
        proposal["changes"] = []
    elif case == "fake":
        proposal["sources"] = [SOURCE]
    elif case == "index":
        proposal["source_indices"] = [1]
    elif case == "multi_ipa":
        change["after"] = "/a/ or /b/"
    else:
        change["field"] = "actual_pron"
    for _ in range(2):
        response = await client.post(PATH, json=body)
        assert response.status_code == 503 and response.json()["code"] == "invalid_output"
    async with store.sessions() as db:
        bill = (await db.scalars(select(ModelCall))).one()
    assert (bill.input_tokens, bill.output_tokens) == (15, 8) and len(calls) == 1


async def test_no_evidence_cannot_be_cited(chat, store, settings):
    client, body, proposal, calls, _ = chat
    generation = Input.model_validate(body["generation"])
    generation.materials = generation.materials[1:]
    await workflow.advance(store, settings, generation, mode="shared")
    body["generation"] = generation.model_dump(mode="json")
    body["source_run_id"] = str(generation.scope.run_id)
    invalid = await client.post(PATH, json=body)
    assert invalid.status_code == 503 and invalid.json()["code"] == "invalid_output"
    assert json.loads(calls[0]["messages"][1]["content"])["sources"] == []
    body["request_id"] = str(uuid4())
    body["target"] = {"pos": POS, "form_type": SLOT}
    proposal.update(
        result_type="insufficient_evidence",
        answer="现有资料未列出美音。",
        changes=[],
        source_indices=[],
    )
    response = await client.post(PATH, json=body)
    assert response.status_code == 200
    assert response.json()["sources"] == [] and response.json()["changes"] == []


async def test_inflight_and_unknown_are_never_redispatched(chat, store):
    client, body, proposal, calls, provider = chat
    proposal.clear()
    started, release = provider.block = (asyncio.Event(), asyncio.Event())
    first = asyncio.create_task(client.post(PATH, json=body))
    try:
        await asyncio.wait_for(started.wait(), 3)
        duplicate = await client.post(PATH, json=body)
        assert duplicate.status_code == 409 and duplicate.json()["code"] == "request_in_progress"
    finally:
        release.set()
    for response in (await first, await client.post(PATH, json=body)):
        assert response.status_code == 503 and response.json()["code"] == "result_unknown"
    async with store.sessions() as db:
        bill = (await db.scalars(select(ModelCall))).one()
    assert bill.estimated_cost_cny is None and len(calls) == 1


async def test_late_result_is_discarded_after_refresh_but_usage_is_preserved(chat, store, settings):
    client, body, _, calls, provider = chat
    started, release = provider.block = (asyncio.Event(), asyncio.Event())
    first = asyncio.create_task(client.post(PATH, json=body))
    try:
        await asyncio.wait_for(started.wait(), 3)
        fresh = Input.model_validate(body["generation"])
        await workflow.advance(store, settings, fresh, mode="shared", force_refresh=True)
    finally:
        release.set()
    for response in (await first, await client.post(PATH, json=body)):
        assert response.status_code == 409 and response.json()["code"] == "candidate_stale"
    async with store.sessions() as db:
        bill = (await db.scalars(select(ModelCall))).one()
    assert (bill.input_tokens, bill.output_tokens) == (15, 8) and len(calls) == 1


async def test_new_process_with_no_reply_cache_does_not_resend(chat, store, settings):
    client, body, _, calls, _ = chat
    assert (await client.post(PATH, json=body)).status_code == 200
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(create_app(settings, store)),
        headers=client.headers,
        base_url="http://agent.test",
    ) as restarted:
        replay = await restarted.post(PATH, json=body)
    assert replay.status_code == 409 and replay.json()["code"] == "request_expired"
    assert len(calls) == 1


async def test_input_budget_is_checked_before_reserving_bill(chat, store, monkeypatch):
    client, body, _, calls, _ = chat
    monkeypatch.setattr(gateway, "ENTRY_ASSISTANT_INPUT_LIMIT", 1024)
    response = await client.post(PATH, json=body)
    assert response.status_code == 503 and response.json()["code"] == "entry_assistant_input_limit"
    async with store.sessions() as db:
        assert await db.scalar(select(ModelCall)) is None
    assert not calls
