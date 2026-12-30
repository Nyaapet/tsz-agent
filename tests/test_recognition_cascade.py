from uuid import uuid4

import httpx
import pytest
from pydantic import SecretStr

from tsz_agent.app import create_app
from tsz_agent.supervisor import gateway
from tsz_agent.supervisor.recognition import Input


def payload():
    rows = [("train", "火车"), ("bus", "公交车"), ("truck", "货车"), ("bike", "自行车")]
    return dict(
        request_id=str(uuid4()),
        us="taxi",
        gb="taxi",
        level="A1",
        pos="noun",
        definitions=["出租车"],
        english=["a car you pay to travel in"],
        equivalents=["出租车"],
        excluded=[],
        examples=[],
        categories=["交通方式"],
        profile=dict(
            short_definition="出租车", topic="交通方式", neighbors=[], avoid=[], independent=True
        ),
        pool=[(x, x, t) for x, t in rows],
        syntax={"sub_pos": "N-COUNT", "frames": ["take a taxi"]},
        pool_syntax=[{"sub_pos": "N-COUNT", "frames": []}] * 4,
        substitution_policy="cascade",
        peer_evidence=[{"glosses": [t], "english": []} for _, t in rows],
    )


@pytest.mark.parametrize(
    "scenario", ["strict", "fallback", "leak", "weak", "invalid", "conflict", "adaptive"]
)
async def test_cascade_is_ordered_blind_and_bounded(settings, store, monkeypatch, scenario):
    settings = settings.model_copy(
        update={"supervisor_enabled": True, "deepseek_api_key": SecretStr("test-key")}
    )
    calls = []

    async def mock(cfg, prompt, context, *, selection, **kwargs):
        calls.append(context)
        if "stems" in context:
            result = {"valid": "1" * len(context["stems"])}
        elif "masked_sentences" in context:
            assert set(context) == {"masked_sentences", "choices"}
            assert "taxi" not in str(context).lower()
            assert all(t.count("____") == 1 for t in context["masked_sentences"])
            assert {v[1] for v in context["choices"]} >= {"出租车"}
            result = {"possible": [1, 2, 3, 4], "cue": "none", "why": "四个词都可能出现在车站"}
            if scenario == "leak":
                result.update(possible=[2], cue="context")
            if scenario == "invalid":
                result.update(possible=[1, 1, 3, 4])
            if scenario == "adaptive" and len([c for c in calls if "masked_sentences" in c]) == 1:
                result.update(possible=[1], cue="context")
        elif "eligible" in context:
            result = {
                "dimension": "物品" if scenario == "weak" else "出行工具",
                "links": [[i, "同属常见出行工具，可在车站见到"] for i in range(1, 5)],
                "reserve": [],
                "fits": [1, 2, 3],
            }
        elif "options" in context:
            result = {
                "translations": ["出租车", "公交车", "火车"]
                if scenario == "conflict"
                else ["出租车"],
                "natural": 1,
                "conflicts": [],
            }
        elif "rows" in context:
            result = {
                "aligned": [1, 2, 3, 4],
                "natural": [1, 2, 3, 4] if scenario != "fallback" else [],
                "members": [1, 2, 3, 4],
                "concept": "交通工具",
                "conflicts": [],
            }
        elif "cards" in context:
            result = {
                "members": [1, 2, 3, 4],
                "concept": "交通工具",
                "conflicts": [],
                "outliers": [],
                "grounded": [1, 2, 3, 4],
            }
        elif "sentences" in context:
            result = {
                "readings": [
                    {
                        "train": "火车",
                        "bus": "公交车",
                        "taxi": "出租车",
                        "truck": "货车",
                        "bike": "自行车",
                    }[v[0]]
                    for v in context["sentences"]
                ]
            }
        else:
            result = {"frames": ["I saw the ____ at the station."]}
        return result, {"model": "deepseek-flash", "input_tokens": 90, "output_tokens": 25}

    monkeypatch.setattr(gateway, "complete_direct", mock)
    headers = {"Authorization": "Bearer " + settings.api_token.get_secret_value()}
    raw = payload()
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=create_app(settings)),
        base_url="http://test",
        headers=headers,
    ) as client:
        r = await client.post("/v2/lexicon/recognition", json=raw)
        assert r.status_code == 200, r.text
        q = r.json()
        assert q["requires_human_review"]
        route = q["assessment"]["route"]
        assert bool(q["warnings"]) == (scenario in {"leak", "weak", "invalid", "conflict"})
        if scenario == "strict":
            assert route == "strict" and not any("cards" in c for c in calls)
        if scenario in {"fallback", "adaptive"}:
            assert route == "bonus"
            assert [v["path"] for v in q["assessment"]["attempts"]] == ["strict", "bonus"]
        if scenario == "adaptive":
            first, second = q["assessment"]["attempts"]
            assert set(first["choices"]) != set(second["choices"])
        if scenario in {"strict", "fallback", "leak", "invalid", "adaptive"}:
            assert any("masked_sentences" in c for c in calls)
        assert len(calls) <= 12
        n = len(calls)
        assert (await client.post("/v2/lexicon/recognition", json=raw)).json() == q
        assert len(calls) == n


@pytest.mark.parametrize(
    ("word", "sentence", "labels"),
    [
        ("one", "My family lives in one small house.", ["一", "三", "五", "十"]),
        ("hundred", "The hall can hold one hundred people.", ["一百", "五", "八", "十"]),
        ("itself", "The cat can wash itself.", ["它自己", "她自己", "他们自己", "你自己"]),
    ],
)
def test_known_answer_cues_cannot_be_overridden(word, sentence, labels):
    from tsz_agent.supervisor.recognition_cascade import obvious_cue

    assert obvious_cue(word, sentence, labels)
    assert not obvious_cue("seven", "I have seven books.", ["七", "六", "八", "九"])


def test_only_explicit_and_unique_relationships_can_support_a_choice():
    from tsz_agent.supervisor.recognition_cascade import links

    assert links({"dimension": "物品", "links": [[1, "物品"], [2, "物品"]]}, [1, 2]) == {}
    assert (
        links(
            {
                "dimension": "交通方式",
                "links": [[1, "同词性"], [2, "都是名词"], [9, "同为出行工具"]],
            },
            [1, 2],
        )
        == {}
    )
    with pytest.raises(ValueError):
        links(
            {"dimension": "交通方式", "links": [[1, "都是城市交通工具"], [1, "同为出行工具"]]},
            [1, 2],
        )
    assert Input.model_validate(payload()).substitution_policy == "cascade"


@pytest.mark.parametrize(
    ("word", "sentence"),
    [
        ("fortune", "He made a fortune in real estate."),
        ("fortune", "They are making a small fortune."),
        ("attention", "Please pay attention to the lesson."),
        ("pop", "My sister listens to pop music every morning."),
        ("decision", "We have to make a decision."),
        ("plus", "Two plus three equals five."),
    ],
)
def test_fixed_expression_removed_before_ranking(word, sentence):
    from tsz_agent.supervisor.recognition_cascade import obvious_cue
    from tsz_agent.supervisor.recognition_stems import valid_target

    body = Input.model_validate(dict(payload(), us=word, gb=word))
    assert "固定" in valid_target(body, (sentence, sentence))
    assert obvious_cue(word, sentence, ["甲", "乙", "丙", "丁"])


def test_collocation_boundaries_allow_neutral_examples():
    from tsz_agent.supervisor.recognition_cascade import obvious_cue

    labels = ["财富", "收入", "开支", "财产"]
    assert not obvious_cue("fortune", "They talked about his fortune.", labels)
    assert not obvious_cue("pop", "Do you like pop?", labels)
    assert not obvious_cue("pop", "They heard a pop nearby.", labels)


@pytest.mark.parametrize("extra", ["taxi's seats", "taxi’s seats", "taxi-driver", "new-taxi"])
def test_lingering_answer_is_not_visible_to_masked_review(extra):
    from tsz_agent.supervisor.recognition_cascade import masked_payload
    from tsz_agent.supervisor.recognition_plans import Plan
    from tsz_agent.supervisor.recognition_stems import valid_target

    body = Input.model_validate(payload())
    frame = f"The driver opened the taxi and checked the {extra}."
    plan = Plan(us_sentence=frame, gb_sentence=frame, choices=[1, 2, 3])
    with pytest.raises(ValueError):
        masked_payload(body, body.profile, plan, 0)
    assert valid_target(body, (frame, frame))
