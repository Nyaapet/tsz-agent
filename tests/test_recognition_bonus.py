from uuid import uuid4

import httpx
import pytest
from pydantic import SecretStr

from tsz_agent.app import create_app
from tsz_agent.supervisor import gateway
from tsz_agent.supervisor.recognition import Input


def case():
    pairs = [("pear", "梨"), ("banana", "香蕉"), ("orange", "橙子"), ("peach", "桃子")]
    return dict(
        request_id=str(uuid4()),
        us="apple",
        gb="apple",
        level="A1",
        pos="noun",
        definitions=["苹果"],
        english=["a round fruit"],
        equivalents=["苹果"],
        excluded=[],
        examples=[],
        categories=["食品饮料"],
        preferred_category="食品饮料",
        profile=dict(
            short_definition="苹果", topic="食品饮料", neighbors=[], avoid=[], independent=True
        ),
        pool=[(x, x, label) for x, label in pairs],
        syntax={"sub_pos": "N-COUNT", "frames": ["an apple"]},
        pool_syntax=[{"sub_pos": "N-COUNT", "frames": []}] * 4,
        substitution_policy="bonus",
        peer_evidence=[{"glosses": [label], "english": []} for x, label in pairs],
    )


def test_bonus_prefers_attested_fit_without_requiring_or_promoting_weak_options():
    from tsz_agent.supervisor.recognition_bonus import order_candidates
    from tsz_agent.supervisor.recognition_stems import allowed

    b = Input.model_validate(case())
    text = ("I ate an apple.", "I ate an apple.")
    assert allowed(b, text) == [1, 2, 3, 4]
    assert allowed(b.model_copy(update={"substitution_policy": "required"}), text) == [3]
    ranked, points = order_candidates(
        b, text, [1, 2, 3, 4], {"core": [1, 2, 3], "reserve": [4], "fits": [1, 2, 3, 4]}
    )
    assert ranked == [3, 1, 2, 4] and points == [3]
    ranked, points = order_candidates(
        b, text, [1, 2, 3, 4], {"core": [1, 2], "reserve": [3, 4], "fits": [3]}
    )
    assert ranked[:2] == [1, 2] and points == [3]


@pytest.mark.parametrize(
    "problem", ["none", "poor", "conflict", "wrong-source", "wrong-target", "ambiguous", "bad-stem"]
)
async def test_substitution_bonus_keeps_all_hard_checks(settings, store, monkeypatch, problem):
    settings = settings.model_copy(
        update={"supervisor_enabled": True, "deepseek_api_key": SecretStr("test-key")}
    )
    seen = []

    async def direct(cfg, prompt, context, *, selection, **kwargs):
        seen.append(context)
        if "stems" in context:
            value = {"valid": "1" * len(context["stems"])}
        elif "eligible" in context:
            value = {"core": [1, 2, 3], "reserve": [], "fits": [3]}
        elif "options" in context:
            value = {
                "translations": ["苹果", "香蕉"] if problem == "ambiguous" else ["苹果"],
                "natural": 1,
                "conflicts": [],
            }
        elif "cases" in context:
            value = {"groups": []}
        elif "sentences" in context:
            value = {"readings": ["橙子" if problem == "wrong-target" else "苹果"]}
        elif "cards" in context:
            rows = context["cards"]
            ids = [r["id"] for r in rows]
            target = next(r["id"] for r in rows if r["word"][0] == "apple")
            peer = next(i for i in ids if i != target)
            value = {
                "grounded": [
                    n
                    for n in ids
                    if not (problem == "wrong-source" and n == peer)
                    and not (problem == "wrong-target" and n == target)
                ],
                "members": [target, peer] if problem == "poor" else ids,
                "concept": "水果",
                "outliers": [],
                "conflicts": [[peer, target]] if problem == "conflict" else [],
            }
        else:
            value = {"frames": ["I ate a ____."] if problem == "bad-stem" else ["I ate an ____."]}
        return value, {"model": "deepseek-flash", "input_tokens": 98, "output_tokens": 34}

    monkeypatch.setattr(gateway, "complete_direct", direct)
    headers = {"Authorization": "Bearer " + settings.api_token.get_secret_value()}
    body = case()
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=create_app(settings)),
        base_url="http://test",
        headers=headers,
    ) as client:
        response = await client.post("/v2/lexicon/recognition", json=body)
        assert response.status_code == 200, response.text
        v = response.json()
        assert v["requires_human_review"]
        assert (not v["warnings"]) == (problem == "none")
        if problem == "none":
            assert v["us_sentence"] == "I ate an apple." and set(v["choices"]) == {1, 2, 3}
            assert v["assessment"]["substitution_bonus"] == [3]
            count = len(seen)
            assert (await client.post("/v2/lexicon/recognition", json=body)).json() == v
            assert count == len(seen)
        if problem == "bad-stem":
            assert not any("eligible" in x for x in seen)
