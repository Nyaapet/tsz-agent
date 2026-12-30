from uuid import uuid4

import httpx
import pytest
from pydantic import SecretStr

from tsz_agent.app import create_app
from tsz_agent.supervisor import gateway
from tsz_agent.supervisor.recognition import Input, generate


def data():
    return dict(
        request_id=str(uuid4()),
        us="museum",
        gb="museum",
        level="A1",
        pos="noun",
        definitions=["博物馆"],
        english=["a place to see exhibits"],
        equivalents=["博物馆"],
        excluded=[],
        examples=[],
        categories=["服务场所"],
        preferred_category="服务场所",
        profile=dict(
            short_definition="博物馆", topic="服务场所", neighbors=[], avoid=[], independent=True
        ),
        pool=[
            ("school", "school", "学校"),
            ("cinema", "cinema", "电影院"),
            ("factory", "factory", "工厂"),
            ("cafe", "cafe", "咖啡馆"),
            ("bank", "bank", "银行"),
        ],
        syntax={"sub_pos": "N-COUNT", "frames": ["visit a museum"]},
        pool_syntax=[{"sub_pos": "N-COUNT", "frames": []}] * 5,
        history={
            "us_sentence": "We walked past the museum.",
            "gb_sentence": "We walked past the museum.",
            "previous": ["school", "cinema", "bank"],
            "labels": ["学校", "电影院", "银行"],
        },
    )


async def test_separate_stem_lock_and_only_replace_the_failed_slot(settings, store, monkeypatch):
    phases = []
    settings = settings.model_copy(
        update={"supervisor_enabled": True, "deepseek_api_key": SecretStr("test-key")}
    )

    async def direct(cfg, instruction, context, *, selection, **kwargs):
        phases.append(context)
        if "stems" in context:
            assert "pool" not in context and "visit a museum" in str(context)
            value = {"valid": "1" * len(context["stems"])}
        elif "eligible" in context:
            assert context["sentences"] == ["We walked past the museum."] * 2
            value = {"ranked": [1, 2, 3, 4, 5], "keep": [1, 2]}
        elif "options" in context:
            value = {"translations": ["博物馆"], "natural": 1, "conflicts": []}
        elif "rows" in context:
            ids = [r["id"] for r in context["rows"] if r["word"][0] != "cinema"]
            value = {
                "aligned": ids,
                "natural": [1, 2, 3, 4],
                "concept": "市内去处",
                "members": ids,
                "conflicts": [],
            }
        elif "sentences" in context:
            value = {"readings": ["地点"] * 4}
        else:
            assert "pool" not in context and "visit a museum" in str(context)
            value = {"frames": ["We visited the ____ yesterday."]}
        return value, {"model": "deepseek-flash", "input_tokens": 120, "output_tokens": 20}

    monkeypatch.setattr(gateway, "complete_direct", direct)
    headers = {"Authorization": "Bearer " + settings.api_token.get_secret_value()}
    body = data()
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=create_app(settings)),
        base_url="http://test",
        headers=headers,
    ) as client:
        resp = await client.post("/v2/lexicon/recognition", json=body)
        assert resp.status_code == 200, resp.text
        v = resp.json()
        assert v["choices"] == [1, 4, 3] and v["warnings"] == [] and v["requires_human_review"]
        assert v["us_sentence"] == body["history"]["us_sentence"]
        assert v["assessment"]["attempts"][0]["failed"] == [2]
        assert v["assessment"]["attempts"][1]["choices"] == [1, 4, 3]
        count = len(phases)
        assert count <= 9
        again = await client.post("/v2/lexicon/recognition", json=body)
        assert again.json() == v and len(phases) == count


@pytest.mark.parametrize(
    ("word", "text", "sub"),
    [
        ("actor", "He is a actor.", "N-COUNT"),
        ("one", "We ate one apples.", "NUM"),
        ("could", "She can could swim.", "V-MOD"),
        ("ourselves", "They can do it by ourselves.", "PRON-REFLEXIVE"),
        ("stair", "The stair is near the door.", "N-PLURAL"),
        ("be", "I be in London.", "V-LINK"),
        ("tomorrow", "We met tomorrow.", "ADV-SIMPLE"),
        ("anymore", "We anymore go there.", "ADV-SIMPLE"),
        ("exam", "I have a exam.", "N-COUNT"),
        ("who", "The book who he wrote was good.", "PRON-RELATIVE"),
        ("not", "They not eat here.", "ADV-NEGATIVE"),
        ("hour", "I need a hour.", "N-COUNT"),
    ],
)
def test_published_grammar_guards(word, text, sub):
    from tsz_agent.supervisor.recognition_stems import grammar_error

    assert grammar_error(word, text, sub)


@pytest.mark.parametrize(
    ("word", "text", "sub"),
    [
        ("hour", "It took an hour.", "N-COUNT"),
        ("university", "She works at a university.", "N-COUNT"),
        ("actor", "The actor smiled.", "N-COUNT"),
        ("could", "I could hear the music.", "V-MOD"),
        ("be", "I want to be a teacher.", "V-LINK"),
        ("ourselves", "We did it by ourselves.", "PRON-REFLEXIVE"),
        ("one", "One more day is fine.", "NUM"),
    ],
)
def test_irregular_an_and_control_stems(word, text, sub):
    from tsz_agent.supervisor.recognition_stems import grammar_error

    assert not grammar_error(word, text, sub)


async def test_no_approved_stem_never_bills_options_or_recycles_answer(
    settings, store, monkeypatch
):
    from tsz_agent.supervisor import recognition_stems as stems

    async def fake(store, cfg, key, phase, prompt, payload):
        if phase == "stem-plan":
            return {"frames": ["There is a ____ here."]}
        assert phase == "stem-check"
        return {"valid": "0" * len(payload["stems"])}

    monkeypatch.setattr(stems, "_call", fake)
    body = Input.model_validate(data())
    r = await generate(store, settings, body)
    assert not r.choices and r.warnings and not r.us_sentence


def test_witness_checks_must_name_conflict_and_validate_ids():
    from tsz_agent.supervisor.recognition import Attempt
    from tsz_agent.supervisor.recognition_plans import map_pairs
    from tsz_agent.supervisor.recognition_witness import match_flags, usage_flags

    answer = match_flags(
        {"translations": ["博物馆"], "natural": 1, "conflicts": []},
        ["食堂", "车站", "博物馆", "医院"],
    )
    assert answer.match == "0010" and answer.distinct
    with pytest.raises(ValueError):
        match_flags(
            {"translations": ["展览馆"], "natural": 1, "conflicts": []},
            ["食堂", "车站", "博物馆", "医院"],
        )
    result = {
        "aligned": [1, 2, 3, 4],
        "natural": [1, 2, 3, 4],
        "concept": "市内场所",
        "members": [1, 3, 4],
        "conflicts": [[2, 4]],
    }
    checked = usage_flags(result)
    assert checked.role == "1011" and checked.overlap
    trace = Attempt(choices=[11, 12, 13])
    map_pairs(trace, checked.conflicts, [13, 12, 11, 0])
    assert trace.failed == [12]
    for field, val in [
        ("members", [1, 2, 2]),
        ("conflicts", [[2, 2]]),
        ("natural", [0, 1, 2]),
        ("aligned", [1, True, 3, 4]),
    ]:
        with pytest.raises(ValueError):
            usage_flags({**result, field: val})
    assert usage_flags({**result, "concept": "物品"}).role == "0000"


async def test_group_can_only_adjudicate_clean_sense_doubt(store, settings, monkeypatch):
    from tsz_agent.supervisor import recognition_stems as stems
    from tsz_agent.supervisor.recognition import Profile
    from tsz_agent.supervisor.recognition_plans import Plan

    body = Input.model_validate(data())
    assert isinstance(body.profile, Profile)

    async def positive(*args, **kwargs):
        return Plan(
            choices=[2, 3, 4],
            us_sentence="We walked past the museum.",
            gb_sentence="We walked past the museum.",
        )

    monkeypatch.setattr(stems, "reconsider", positive)
    assert await stems.resolve_role(store, settings, body, body.profile, []) is None
    other = Plan(
        choices=[1, 2, 3],
        us_sentence="We walked past the museum.",
        gb_sentence="We walked past the museum.",
    )
    assert await stems.resolve_role(store, settings, body, body.profile, [other]) is None


@pytest.mark.parametrize(
    ("pos", "target", "sub", "sentence", "other", "other_sub", "ok"),
    [
        ("verb", "must", "V-MOD", "You must be quiet.", "run", "V-I", False),
        ("verb", "must", "V-MOD", "You must be quiet.", "should", "V-MOD", True),
        ("verb", "read", "V-T-MONO", "Please read the letter.", "would", "V-MOD", False),
        ("adverb", "where", "ADV-INTERROGATIVE", "Where can I go?", "then", "ADV-SIMPLE", False),
        (
            "pronoun",
            "mine",
            "PRON-POSSESSIVE",
            "That book is mine.",
            "something",
            "PRON-INDEFINITE",
            False,
        ),
        (
            "pronoun",
            "herself",
            "PRON-REFLEXIVE",
            "She can help herself.",
            "anyone",
            "PRON-INDEFINITE",
            False,
        ),
    ],
)
def test_peers_obey_the_bound_syntactic_role(pos, target, sub, sentence, other, other_sub, ok):
    from tsz_agent.supervisor.recognition_stems import allowed

    raw = data()
    raw.update(
        us=target,
        gb=target,
        pos=pos,
        syntax={"sub_pos": sub, "frames": []},
        pool=[(other, other, "候选")],
        pool_syntax=[{"sub_pos": other_sub, "frames": []}],
    )
    assert bool(allowed(Input.model_validate(raw), (sentence, sentence))) == ok


@pytest.mark.parametrize(
    ("regional", "expected"),
    [
        ({"S1": {"us": 1, "gb": 1}}, True),
        ({"S1": {"us": 1, "gb": 0}}, False),
        ({"S1": {"us": 1}}, False),
        ({"S1": {"us": 1, "gb": 1}, "S2": {"us": 1, "gb": 1}}, False),
        ({"S2": {"us": 1, "gb": 1}}, False),
    ],
)
async def test_stem_pair_recovery_binds_both_locales_to_exact_ids(
    store, settings, monkeypatch, regional, expected
):
    from tsz_agent.supervisor import recognition_stems as stems
    from tsz_agent.supervisor.recognition import Assessment

    raw = data()
    raw["anchor"] = {k: v for k, v in raw["history"].items() if k != "labels"}
    body = Input.model_validate(raw)
    assert body.profile
    calls = []

    async def provider(store, cfg, key, phase, prompt, payload):
        calls.append(phase)
        if phase == "stem-check":
            return {"valid": "11"}
        assert set(payload["sentences_by_id"]) == {"S1"}
        return regional

    monkeypatch.setattr(stems, "_call", provider)
    audit = Assessment()
    result = await stems.select_stem(store, settings, body, body.profile, audit)
    assert (result is not None) == expected
    assert calls == ["stem-check", "stem-by-locale"] and audit.locale_recheck


async def test_repeated_stem_repair_can_only_select_a_new_checked_frame(
    store, settings, monkeypatch
):
    from tsz_agent.supervisor import recognition_stems as stems
    from tsz_agent.supervisor.recognition import Assessment

    raw = data()
    raw["history"]["reframe"] = True
    body = Input.model_validate(raw)
    assert body.profile

    async def fake(store, cfg, key, phase, prompt, payload):
        if phase == "stem-plan":
            assert "eligible" not in payload
            return {
                "frames": [
                    "We walked past the ____.",
                    "We went to the ____.",
                    "The ____ opens tomorrow.",
                ]
            }
        if phase == "stem-check":
            assert all("walked past" not in a for a, b in payload["stems"])
            return {"valid": "01"}
        pytest.fail(phase)

    monkeypatch.setattr(stems, "_call", fake)
    audit = Assessment()
    selected = await stems.select_stem(store, settings, body, body.profile, audit)
    assert selected and selected[0] == ("The museum opens tomorrow.",) * 2
    assert audit.stem == "generated" and audit.screened == 2


def test_intervening_attempt_does_not_relicense_the_oldest_failed_set():
    from tsz_agent.supervisor.recognition_stems import combination

    raw = data()
    raw["original"] = {
        "us_sentence": "We saw the museum.",
        "gb_sentence": "We saw the museum.",
        "previous": ["cafe", "school", "cinema"],
    }
    body = Input.model_validate(raw)
    assert body.profile
    plan = combination(
        body, body.profile, ("We saw the museum.",) * 2, [1, 2, 4, 5], {}, set(), set()
    )
    assert plan and set(plan.choices) == {1, 2, 5}
