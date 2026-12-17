import json
from copy import deepcopy
from functools import partial

import httpx
import pytest
from openai import AsyncOpenAI, OpenAIError
from pydantic import SecretStr

from tsz_agent.app import create_app
from tsz_agent.supervisor import gateway

BASE = "/v2/learning/multiselect"


@pytest.fixture
def body():
    return {
        "word": "seed",
        "prompt": "seed + object",
        "part_of_speech": "verb",
        "positives": [
            {
                "id": "P01",
                "definition": "在土中播种",
                "example": "Seed the field.",
                "visible": True,
            },
            {"id": "P02", "definition": "从果蔬中去籽", "example": None, "visible": True},
            {"id": "P03", "definition": "使感情萌生", "example": None, "visible": False},
        ],
        "other_meanings": ["将选手排为种子选手"],
    }


@pytest.fixture
def candidates():
    return [
        {"id": "C01", "word": "water", "definition": "给植物浇水", "example": None},
        {"id": "C02", "word": "plant", "definition": "栽种；种植", "example": None},
    ]


@pytest.fixture
def result():
    return {
        "pause": False,
        "reviews": [
            {
                "id": "C01",
                "verdict": "eligible",
                "checks": [
                    {"positive_id": positive, "verdict": "distinct"}
                    for positive in ("P01", "P02", "P03")
                ],
            },
            {
                "id": "C02",
                "verdict": "reject",
                "checks": [
                    {"positive_id": "P01", "verdict": "overlap"},
                    {"positive_id": "P02", "verdict": "distinct"},
                    {"positive_id": "P03", "verdict": "uncertain"},
                ],
            },
        ],
    }


def client(settings, *, enabled=True, key=True, authenticated=True):
    active = settings.model_copy(
        update={
            "multiselect_review_enabled": enabled,
            "deepseek_api_key": SecretStr("model-key-for-mocked-call") if key else None,
        }
    )
    headers = (
        {"Authorization": f"Bearer {active.api_token.get_secret_value()}"} if authenticated else {}
    )
    return httpx.AsyncClient(
        transport=httpx.ASGITransport(create_app(active)),
        base_url="http://agent.test",
        headers=headers,
    )


@pytest.mark.parametrize(
    "enabled,key,authenticated,status",
    [(True, True, False, 401), (False, True, True, 503), (True, False, True, 503)],
)
async def test_multiselect_guards_before_provider(
    settings, monkeypatch, body, enabled, key, authenticated, status
):
    async def fail(*args, **kwargs):
        raise AssertionError("provider must remain idle")

    monkeypatch.setattr(gateway, "complete", fail)
    async with client(settings, enabled=enabled, key=key, authenticated=authenticated) as http:
        assert (await http.post(f"{BASE}/expand", json=body)).status_code == status


async def test_expansion_and_review_preserve_source_ids(
    settings, monkeypatch, body, candidates, result
):
    expansion = {
        "queries": [
            {"positive_id": row["id"], "terms": [{"en": "water plants", "zh": "浇水"}]}
            for row in body["positives"]
        ]
    }
    calls = []

    async def complete(settings, instruction, context, **kwargs):
        calls.append(context)
        return (result if "candidates" in context else expansion), {"input_tokens": 1}

    monkeypatch.setattr(gateway, "complete", complete)
    async with client(settings) as http:
        response = await http.post(f"{BASE}/expand", json=body)
        assert response.status_code == 200
        assert response.json() == expansion
        response = await http.post(f"{BASE}/review", json={**body, "candidates": candidates})
        assert response.status_code == 200
        assert response.json() == result
    assert calls == [body, {**body, "candidates": candidates}]


@pytest.mark.parametrize(
    "alteration",
    [
        "missing_check",
        "duplicate_check",
        "wrong_id",
        "padded_candidate_id",
        "padded_positive_id",
        "unsafe",
        "missing_row",
        "duplicate_row",
        "paused_eligible",
    ],
)
async def test_invalid_review_fails_closed(
    settings, monkeypatch, body, candidates, result, alteration
):
    rows = result["reviews"]
    checks = rows[0]["checks"]
    if alteration == "missing_check":
        checks.pop()
    if alteration == "duplicate_check":
        checks[-1] = deepcopy(checks[0])
    if alteration == "wrong_id":
        rows[0]["id"] = "C99"
    if alteration == "padded_candidate_id":
        rows[0]["id"] = " C01 "
    if alteration == "padded_positive_id":
        checks[0]["positive_id"] = " P01 "
    if alteration == "unsafe":
        checks[-1]["verdict"] = "uncertain"
    if alteration == "missing_row":
        rows.pop()
    if alteration == "duplicate_row":
        rows[-1] = deepcopy(rows[0])
    if alteration == "paused_eligible":
        result["pause"] = True

    async def complete(*args, **kwargs):
        return result, {}

    monkeypatch.setattr(gateway, "complete", complete)
    async with client(settings) as http:
        response = await http.post(f"{BASE}/review", json={**body, "candidates": candidates})
    assert response.status_code == 503
    assert response.json()["code"] == "model_output_invalid"
    assert "给植物浇水" not in response.text


@pytest.mark.parametrize(
    "reply_kind", ["valid", "duplicate_pause", "duplicate_verdict", "truncated", "missing_content"]
)
async def test_review_validates_provider_json(
    settings, monkeypatch, body, candidates, result, reply_kind
):
    content = json.dumps(result)
    if reply_kind == "duplicate_pause":
        content = '{"pause": true, ' + content[1:]
    if reply_kind == "duplicate_verdict":
        content = content.replace(
            '"verdict": "eligible"', '"verdict": "reject", "verdict": "eligible"', 1
        )
    if reply_kind == "missing_content":
        content = None
    finish_reason = "length" if reply_kind == "truncated" else "stop"

    def provider(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "id": "test-completion",
                "created": 0,
                "model": "local-test-model",
                "object": "chat.completion",
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": finish_reason,
                        "message": {"role": "assistant", "content": content},
                    }
                ],
            },
        )

    transport = httpx.MockTransport(provider)
    async with httpx.AsyncClient(transport=transport) as model_client:
        monkeypatch.setattr(gateway, "AsyncOpenAI", partial(AsyncOpenAI, http_client=model_client))
        async with client(settings) as http:
            response = await http.post(f"{BASE}/review", json={**body, "candidates": candidates})

    if reply_kind == "valid":
        assert response.status_code == 200
        assert response.json() == result
    else:
        assert response.status_code == 503
        assert response.json()["code"] == "model_output_invalid"


async def test_provider_error_is_sanitized(settings, monkeypatch, body):
    async def complete(*args, **kwargs):
        raise OpenAIError("private provider message and lexical evidence")

    monkeypatch.setattr(gateway, "complete", complete)
    async with client(settings) as http:
        response = await http.post(f"{BASE}/expand", json=body)
    assert response.status_code == 503
    assert response.json()["code"] == "multiselect_review_unavailable"
    assert "private provider message" not in response.text


async def test_review_describes_selecting_all_valid_meanings(
    settings, monkeypatch, body, candidates
):
    async def complete(settings, instruction, context, **kwargs):
        assert "multiple correct options are expected" in instruction
        assert "Opposite meanings" in instruction
        assert "for every candidate verdict" in instruction
        return {"pause": True, "reviews": []}, {}

    monkeypatch.setattr(gateway, "complete", complete)
    async with client(settings) as http:
        response = await http.post(f"{BASE}/review", json={**body, "candidates": candidates})
    assert response.status_code == 200
    assert response.json() == {"pause": True, "reviews": []}


async def test_pause_without_per_candidate_rows(settings, monkeypatch, body, candidates):
    async def complete(*args, **kwargs):
        return {"pause": True, "reviews": []}, {}

    monkeypatch.setattr(gateway, "complete", complete)
    async with client(settings) as http:
        response = await http.post(f"{BASE}/review", json={**body, "candidates": candidates})
    assert response.status_code == 200
    assert response.json() == {"pause": True, "reviews": []}


async def test_expansion_requests_hidden_positives(settings, monkeypatch, body):
    async def complete(settings, instruction, context, **kwargs):
        assert "visible=false" in instruction
        assert "avoid the target word" in instruction
        assert "neighboring actions" in instruction
        assert {row["id"] for row in context["positives"] if not row["visible"]} == {"P03"}
        return {
            "queries": [
                {"positive_id": row["id"], "terms": [{"en": "sow seeds", "zh": "播种"}]}
                for row in context["positives"]
            ]
        }, {}

    monkeypatch.setattr(gateway, "complete", complete)
    async with client(settings) as http:
        response = await http.post(f"{BASE}/expand", json=body)
    assert response.status_code == 200
    assert {row["positive_id"] for row in response.json()["queries"]} == {"P01", "P02", "P03"}


@pytest.mark.parametrize(
    "result",
    [None, {"queries": [{"positive_id": "P01", "terms": [{"en": "sow", "zh": "播种"}]}]}],
)
async def test_invalid_expansion_fails_closed(settings, monkeypatch, body, result):
    async def complete(*args, **kwargs):
        return result, {}

    monkeypatch.setattr(gateway, "complete", complete)
    async with client(settings) as http:
        response = await http.post(f"{BASE}/expand", json=body)
    assert response.status_code == 503
    assert response.json()["code"] == "model_output_invalid"


@pytest.mark.parametrize(
    "alteration", ["positive_ids", "candidate_ids", "candidate_count", "padded_positive_id"]
)
async def test_malformed_request_does_not_call_model(
    settings, monkeypatch, body, candidates, alteration
):
    async def fail(*args, **kwargs):
        raise AssertionError("provider must remain idle")

    if alteration == "positive_ids":
        body["positives"][1]["id"] = body["positives"][0]["id"]
    if alteration == "candidate_ids":
        candidates[1]["id"] = candidates[0]["id"]
    if alteration == "candidate_count":
        candidates = [dict(candidates[0], id=f"C{i:02}") for i in range(13)]
    if alteration == "padded_positive_id":
        body["positives"][0]["id"] = " P01 "
    monkeypatch.setattr(gateway, "complete", fail)
    async with client(settings) as http:
        response = await http.post(f"{BASE}/review", json={**body, "candidates": candidates})
    assert response.status_code == 422
    assert response.json()["code"] == "invalid_request"


async def test_single_meaning_requires_explicit_wordlist_mode(
    settings, monkeypatch, body, candidates, result
):
    legacy = deepcopy(body)
    body["prompt"] = body["word"]
    body["positives"] = body["positives"][:1]
    candidates = candidates[:1]
    result["reviews"] = result["reviews"][:1]
    for row in result["reviews"]:
        row["checks"] = row["checks"][:1]
    expansion = {"queries": [{"positive_id": "P01", "terms": [{"en": "water", "zh": "浇水"}]}]}
    calls = []

    async def complete(settings, instruction, context, **kwargs):
        calls.append(instruction)
        return (result if "candidates" in context else expansion), {}

    monkeypatch.setattr(gateway, "complete", complete)
    async with client(settings) as http:
        assert (await http.post(f"{BASE}/expand", json=body)).status_code == 422
        assert (
            await http.post(f"{BASE}/review", json={**legacy, "candidates": candidates})
        ).status_code == 422
        assert not calls
        body["scope"] = "wordlist"
        assert (await http.post(f"{BASE}/expand", json=body)).json() == expansion
        reply = await http.post(f"{BASE}/review", json={**body, "candidates": candidates})
        assert reply.json() == result
        body["positives"][0]["visible"] = False
        assert (await http.post(f"{BASE}/expand", json=body)).status_code == 422
        assert len(calls) == 2
        assert "multiple correct options" not in calls[1]
        assert "multiple-select" not in calls[1]
        assert "single-choice" in calls[1]
        assert "both directions" in calls[1]


@pytest.mark.parametrize("direction", ["en_to_zh", "zh_to_en"])
async def test_wordlist_ranking_returns_only_the_supplied_permutation(
    settings, monkeypatch, body, candidates, direction
):
    payload = {
        **body,
        "scope": "wordlist",
        "direction": direction,
        "level": "B1",
        "positives": body["positives"][:1],
        "candidates": candidates,
    }
    calls = []
    result = {"ordered_ids": ["C02", "C01"], "suitable_count": 1}

    async def complete(settings, instruction, context, **kwargs):
        assert kwargs["reject_duplicate_keys"]
        assert "ordered_ids" in instruction
        calls.append(context)
        return result, {}

    monkeypatch.setattr(gateway, "complete", complete)
    async with client(settings) as http:
        response = await http.post(f"{BASE}/rank", json=payload)
        assert response.status_code == 200
        assert response.json() == result
        assert calls == [payload]
        for bad in [
            {"ordered_ids": ["C01", "C01"]},
            {"ordered_ids": ["C01"]},
            {"ordered_ids": ["C01", "C09"]},
            {"ordered_ids": ["C02", " C01"]},
            {"suitable_count": 3},
            {"suitable_count": True},
            {"word": "invented"},
        ]:
            original = result.copy()
            result.update(bad)
            invalid = await http.post(f"{BASE}/rank", json=payload)
            assert invalid.status_code == 503 and invalid.json()["code"] == "model_output_invalid"
            result.clear()
            result.update(original)
        for override in [
            {"scope": None},
            {"level": "Z1"},
            {"user_id": "x"},
            {"candidates": [candidates[0]]},
            {"candidates": [candidates[0], candidates[0]]},
        ]:
            assert (
                await http.post(f"{BASE}/rank", json={**payload, **override})
            ).status_code == 422
        assert len(calls) == 8
    async with client(settings, enabled=False) as http:
        assert (await http.post(f"{BASE}/rank", json=payload)).status_code == 503
        assert len(calls) == 8
