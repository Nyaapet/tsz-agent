"""HTTP negotiation must leave persisted jobs, provider data and lexicon evidence alone."""

import json
from copy import deepcopy
from types import SimpleNamespace

import httpx
import pytest
from pydantic import SecretStr
from test_feedback import approved, generate
from test_supervisor import request

from tsz_agent.app import create_app
from tsz_agent.clients.tsz import TaskError, TszClient
from tsz_agent.supervisor import workflow
from tsz_agent.supervisor.runtime import SupervisorRun

V1 = {"X-TSZ-Meaning": "v1"}
ADVANCE = "/v2/lexicon/advance"


def service(settings, store):
    return httpx.AsyncClient(
        transport=httpx.ASGITransport(create_app(settings, store)),
        headers={"Authorization": "Bearer " + settings.api_token.get_secret_value()},
        base_url="http://agent.test",
    )


def bodies():
    old = request(["groups"]).model_dump(mode="json")
    old["scope"].update(
        headword="sense",
        catalog={"noun": ["base"], "senses": ["sense"]},
        examples=["A sense of meaning."],
        senses=[{"pos": "noun", "gloss": "senses"}],
        example_sense_hints=[{"example": 0, "senses": [0]}],
    )
    old["materials"] = [
        {"source": "有道", "locator": "sense", "excerpt": '{"sense":0}', "status": "found"}
    ]
    new = deepcopy(old)
    scope = new["scope"]
    scope["meanings"] = scope.pop("senses")
    del scope["example_sense_hints"]
    scope["example_meaning_hints"] = [{"example": 0, "meanings": [0]}]
    return old, new


@pytest.mark.parametrize("new_first", [True, False])
async def test_generation_replay_and_candidate_read_negotiate_each_response(
    store, settings, monkeypatch, new_first
):
    settings.supervisor_enabled = True
    settings.deepseek_api_key = SecretStr("local-test-only")
    old, new = bodies()
    calls = []

    async def infer(_settings, scope, section, _view):
        calls.append((scope.model_dump(mode="json"), section))
        return {"items": [{"sense": 0, "name_zh": "词义", "name_en": "sense"}]}, {}

    monkeypatch.setattr(workflow, "infer", infer)
    async with service(settings, store) as client:
        client.headers["x-tsz-next-section-candidates"] = "v1"
        for current in (new_first, not new_first):
            response = await client.post(
                ADVANCE, headers=V1 if current else {}, json=new if current else old
            )
            assert response.status_code == 200, response.text
            assert response.headers.get("x-tsz-meaning") == ("v1" if current else None)
            assert "x-tsz-meaning" in response.headers["vary"].lower()
            view = response.json()
            assert view["sources"] == old["materials"]
            assert view["done"] and view["requires_human_review"]
            assert view["proposals"]["groups"] == [
                {"meaning" if current else "sense": 0, "name_zh": "词义", "name_en": "sense"}
            ]
            assert ("meanings" in view["proposals"]) is current
            assert ("senses" in view["proposals"]) is not current
        candidate = await client.post("/v2/lexicon/candidates", headers=V1, json=new)
        result = candidate.json()["candidate"]["result"]
        assert result["proposals"]["groups"][0]["meaning"] == 0
        assert result["sources"] == old["materials"]
    assert calls == [(old["scope"], "groups")]
    async with store.sessions() as db:
        saved = await db.get(SupervisorRun, old["scope"]["run_id"])
        assert saved.view["proposals"]["groups"][0]["sense"] == 0


async def test_section_and_step_use_negotiated_names(store, settings, monkeypatch):
    settings.supervisor_enabled = True
    settings.deepseek_api_key = SecretStr("local-test-only")
    _, body = bodies()
    body["scope"].update(sections=["meanings", "groups"], meanings=[], example_meaning_hints=[])

    async def infer(*args):
        return {"items": []}, {}

    monkeypatch.setattr(workflow, "infer", infer)
    async with service(settings, store) as client:
        first = await client.post(ADVANCE, headers=V1, json=body)
        assert first.status_code == 200
        assert first.json()["steps"][0]["section"] == "meanings"
        second = await client.post(ADVANCE, headers=V1, json=body)
        assert second.json()["steps"][1]["error"] == "missing_meanings"


async def test_strict_version_and_index_validation_precedes_generation(settings):
    old, new = bodies()
    async with service(settings, SimpleNamespace()) as client:
        # Disabled generation distinguishes a well-formed request from validation failures.
        for headers, body in [({}, old), (V1, new)]:
            assert (await client.post(ADVANCE, headers=headers, json=body)).status_code == 503
        for headers, body in [
            (V1, old),
            ({}, new),
            ({"X-TSZ-Meaning": "v2"}, old),
            ([("X-TSZ-Meaning", "v1"), ("X-TSZ-Meaning", "v1")], new),
        ]:
            assert (await client.post(ADVANCE, headers=headers, json=body)).status_code == 422
        for fields in [
            {"senses": []},
            {"sections": ["senses"]},
            {"example_sense_hints": []},
            {"example_meaning_hints": [{"example": 0, "senses": [0]}]},
            {"example_meaning_hints": [{"example": 0, "meanings": [0], "senses": [0]}]},
            {"example_meaning_hints": [{"example": 0, "meanings": [1]}]},
            {"example_meaning_hints": [{"example": 0, "meanings": [False]}]},
        ]:
            invalid = {**new, "scope": {**new["scope"], **fields}}
            assert (await client.post(ADVANCE, headers=V1, json=invalid)).status_code == 422
        duplicate = json.dumps(new).replace('"meanings": [0]', '"meanings": [], "meanings": [0]')
        response = await client.post(
            ADVANCE, headers={**V1, "content-type": "application/json"}, content=duplicate
        )
        assert response.status_code == 422
        client.headers.pop("authorization")
        for unauthenticated in (new, old):
            assert (await client.post(ADVANCE, headers=V1, json=unauthenticated)).status_code == 401


def as_current(candidate):
    source = candidate["source"]
    source["meaning_id"] = source.pop("sense_id")
    return candidate


async def test_historical_draft_and_feedback_replay_share_source_identity(
    store, settings, context, pool
):
    run = await generate(store, settings, context, pool)
    event = approved(run, context, pool).model_dump(mode="json")
    new = deepcopy(event)
    as_current(new["example"]["target"])
    for candidate in new["example"]["distractors"]:
        as_current(candidate)
    async with service(settings, store) as client:
        path = f"/v1/runs/{run.id}"
        original = (await client.get(path)).json()
        expected = deepcopy(original)
        question = expected["result"]["question"]
        as_current(question["target"])
        for item in question["options"]:
            as_current(item["candidate"])
        assert (await client.get(path, headers=V1)).json() == expected
        assert (await client.post(path + "/cancel", headers=V1)).json() == expected
        assert (await client.get(path)).json() == original
        submit = "/v1/review-events"
        assert (await client.post(submit, headers=V1, json=event)).status_code == 422
        assert (await client.post(submit, json=event)).json() == {"applied": True}
        assert (await client.post(submit, headers=V1, json=new)).json() == {"applied": False}
        new["comment"] = "sense_id"
        assert (await client.post(submit, headers=V1, json=new)).status_code == 409


def test_openapi_negotiates_declared_keys_and_resolves_component_refs(settings):
    spec = create_app(settings, SimpleNamespace()).openapi()
    models = spec["components"]["schemas"]
    assert "meanings" in models["Scope"]["required"]
    assert "meanings" in models["Scope"]["properties"]["sections"]["items"]["enum"]
    assert "meaning_id" in models["SourceRef"]["required"]
    assert "meaning" in models["Example"]["required"]
    assert "sense" not in json.dumps(models).lower()
    params = spec["paths"][ADVANCE]["post"]["parameters"]
    assert any(p.get("name", "").lower() == "x-tsz-meaning" for p in params)

    def check(value):
        if isinstance(value, dict):
            if "$ref" in value:
                target = spec
                for part in value["$ref"].split("/")[1:]:
                    target = target[part]
            for item in value.values():
                check(item)
        elif isinstance(value, list):
            for item in value:
                check(item)

    check(spec)


async def test_versioned_source_client_uses_meaning_id_in_both_directions(context, pool):
    current = context.model_dump(mode="json")
    as_current(current["target"])
    items = [as_current(candidate.model_dump(mode="json")) for candidate in pool]

    def handle(req):
        assert req.headers["x-tsz-meaning"] == "v1"
        if req.method == "GET":
            return httpx.Response(200, json=current)
        body = json.loads(req.content)
        if "target_source" in body:
            assert body["target_source"] == current["target"]["source"]
        else:
            assert [c["source"] for c in body["items"]] == [c["source"] for c in items]
        return httpx.Response(200, json={"items": items})

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(handle), base_url="http://tsz.test", headers=V1
    ) as http:
        client = TszClient(http)
        request_id = context.external_request_id
        assert await client.context(request_id) == context
        assert await client.candidates(request_id, context) == pool
        await client.check_sources(request_id, pool)
        current["target"]["source"]["sense_id"] = str(context.target.source.sense_id)
        with pytest.raises(TaskError, match="source_contract_invalid"):
            await client.context(request_id)
