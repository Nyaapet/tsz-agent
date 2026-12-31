import pytest
from test_recognition_cascade import payload

from tsz_agent.api.problems import Problem
from tsz_agent.supervisor import recognition_cascade as cascade
from tsz_agent.supervisor import recognition_stems as stems
from tsz_agent.supervisor import recognition_teaching as teaching
from tsz_agent.supervisor.recognition import Assessment, Attempt, Input, prepare_profile
from tsz_agent.supervisor.recognition_plans import Plan


def target(word, pos, sub, frames=()):
    obj = payload()
    obj.update(us=word, gb=word, pos=pos, syntax=dict(sub_pos=sub, frames=list(frames)))
    return Input.model_validate(obj)


def test_only_well_formed_links_survive_local_format_errors():
    vote = {
        "dimension": "动物活动",
        "links": [
            [1, "同为宠物而物种不同", "可在家养"],
            [2, "同为野生猫科动物"],
            [2, "同为不同科目的动物"],
            [3, "同属草原上的动物"],
            [True, "臆造的无效编号"],
            [4, "同属家中饲养的动物", {}],
        ],
    }
    assert cascade.links(vote, [1, 2, 3, 4]) == {1: "同为宠物而物种不同", 3: "同属草原上的动物"}


@pytest.mark.parametrize(
    "word,pos,sub,sentence",
    [
        ("shine", "verb", "V-I", "The sun shine every day."),
        ("start", "verb", "V-T-MONO", "My brother start work now."),
        ("brush", "noun", "N-COUNT", "I need brush for cleaning my shoes."),
        ("painter", "noun", "N-COUNT", "They hired a painter to paint it."),
        ("winner", "noun", "N-COUNT", "The winner won a prize."),
        ("sun", "noun", "N-SING", "The sun rises in the east."),
        ("ski", "noun", "N-COUNT", "A pair of ski is useful."),
        ("toilet", "noun", "N-COUNT", "Please flush the toilet."),
    ],
)
def test_reject_bad_surface_before_call(word, pos, sub, sentence):
    assert stems.valid_target(target(word, pos, sub), (sentence, sentence))


@pytest.mark.parametrize(
    "word,pos,sub,sentence",
    [
        ("if", "conjunction", "CONJ", "If it rains, we will stay inside."),
        ("although", "conjunction", "CONJ", "Although it was late, he stayed."),
        ("shine", "verb", "V-I", "The stars shine every day."),
        ("brush", "noun", "N-COUNT", "I need a brush for cleaning my shoes."),
        ("start", "verb", "V-I", "My brothers start work now."),
    ],
)
def test_grammatical_phrases_can_be_reviewed(word, pos, sub, sentence):
    assert not stems.valid_target(target(word, pos, sub), (sentence, sentence))


def test_mass_exception_must_match_an_attested_frame():
    obj = target("hurry", "noun", "N-UNCOUNT-MASS", ["in a hurry"])
    assert not stems.valid_target(obj, ("I am in a hurry.",) * 2)
    assert stems.valid_target(obj, ("I bought a hurry.",) * 2)
    assert stems.valid_target(target("hurry", "noun", "N-UNCOUNT-MASS"), ("I am in a hurry.",) * 2)


async def test_full_sentence_and_count_noun_repair_need_a_real_vote(settings, monkeypatch):
    obj = target("brush", "noun", "N-COUNT")
    audit = Assessment()

    async def call(store, cfg, key, phase, instruction, ctx):
        if phase == "stem-plan":
            return {
                "frames": [
                    "I need ____ for cleaning my shoes.",
                    "She brought my brush to school.",
                    "My brush is a ____.",
                ]
            }
        assert ("I need a brush for cleaning my shoes.",) * 2 in ctx["stems"]
        assert ("She brought my brush to school.",) * 2 in ctx["stems"]
        return {"valid": "0" * len(ctx["stems"])}

    monkeypatch.setattr(stems, "_call", call)
    assert await stems.select_stem(None, settings, obj, obj.profile, audit) is None
    assert audit.screened == 2


async def test_preposition_profile_keeps_attested_context_only_gloss(settings, monkeypatch):
    obj = target("on", "preposition", "PREP")
    obj.equivalents = ["在……上"]

    async def call(*args):
        return dict(
            short_definition="在……上", topic="位置", neighbors=[], avoid=[], independent=True
        )

    monkeypatch.setattr("tsz_agent.supervisor.recognition._call", call)
    result = await prepare_profile(None, settings, obj)
    assert not result.independent and result.short_definition == "在……上"


async def test_negative_usage_needs_new_blind_vote_with_all_checks(settings, monkeypatch):
    obj = Input.model_validate(payload())
    step = Attempt(choices=[1, 2, 3])
    plan = Plan(choices=step.choices, us_sentence="I saw the taxi.", gb_sentence="I saw the taxi.")
    phases = []

    async def call(store, cfg, key, phase, prompt, data):
        phases.append(phase)
        assert "answer" not in data and "short_definition" not in data
        if phase == "independent-answer-v1":
            return dict(accept=["出租车"], reject=["火车", "公交车", "货车"], uncertain=[], usage=0)
        return dict(
            accept=["出租车"],
            reject=["火车", "公交车", "货车"],
            uncertain=[],
            usage=1,
            grammar=1,
            regional=1,
            level=1,
            distinct=1,
            coherent=1,
        )

    monkeypatch.setattr(teaching, "_call", call)
    assert not await teaching.confirm(None, settings, obj, obj.profile, plan, step)
    assert len(set(phases)) == 2 and step.confirmed_label == "出租车"


async def test_relation_retry_keeps_the_original_phase_and_ledger(settings, monkeypatch):
    obj = Input.model_validate(payload())

    async def select(*args, **kw):
        return ("I saw the taxi.",) * 2, [1, 2, 3, 4]

    phases = []

    async def call(store, cfg, key, phase, prompt, data):
        phases.append(phase)
        if len(phases) == 1:
            raise Problem(422, "recognition_repairable_output")
        return dict(
            dimension="客运工具",
            links=[[1, "同样可载客但行驶在轨道上"], [2, "载客数量和路线均有不同"]],
            fits=[],
            reserve=[],
        )

    monkeypatch.setattr(cascade, "_call", call)
    monkeypatch.setattr(cascade, "select_stem", select)
    result = await cascade.cascade(None, settings, obj, obj.profile)
    assert len(set(phases)) == 2 and result.assessment.dimension == "客运工具" and result.warnings


def test_reserve_comes_from_same_axis_without_fabricating_links():
    from tsz_agent.supervisor.recognition import TeachingGroup

    groups = [TeachingGroup(name="同类交通", peers=[1, 2, 4])]
    links = {1: "城市交通", 2: "同属交通"}
    assert teaching.rank(groups, [1, 2, 3], links, []) == [1, 2, 4, 3]
    assert set(links) == {1, 2}


async def test_adjudicate_all_pairs_must_be_independent_and_fail_closed(settings, monkeypatch):
    obj = Input.model_validate(payload())
    plan = Plan(choices=[1, 2, 3], us_sentence="We saw the taxi.", gb_sentence="We saw the taxi.")
    flags = dict(answer="1000", role="1111", grounded="1111")
    step = Attempt(
        choices=plan.choices,
        links={1: "轨道交通", 2: "公路运输"},
        slot_flags=flags,
        conflicts=[[0, 2]],
        failed=[2],
    )
    calls = []

    async def call(store, cfg, key, phase, prompt, data):
        assert set(data) == {"labels"}
        calls.append(phase)
        return (
            {"pairs": ["parallel"] * 6, "outliers": []}
            if len(calls) == 3
            else {"pairs": ["parallel"] * 5 + ["overlap"], "outliers": []}
        )

    monkeypatch.setattr(teaching, "_call", call)
    assert not await teaching.recheck_pairs(None, settings, obj, obj.profile, step, 0)
    step.slot_flags["answer"] = "1100"
    assert not await teaching.recheck_pairs(None, settings, obj, obj.profile, step, 1)
    assert len(calls) == 1
    step.slot_flags["answer"] = "1000"
    step.slot_flags["grounded"] = "1101"
    assert not await teaching.recheck_pairs(None, settings, obj, obj.profile, step, 1)
    assert len(calls) == 1
    step.slot_flags["grounded"] = "1111"
    assert not await teaching.recheck_pairs(None, settings, obj, obj.profile, step, 1)
    assert await teaching.recheck_pairs(None, settings, obj, obj.profile, step, 1)


def test_attested_reading_beats_same_text_in_excluded_sense():
    from tsz_agent.supervisor.recognition_plans import contextual_conflict

    assert not contextual_conflict("____ book is here.", "那个", "那", ["那"], ["那个", "那"])
    assert contextual_conflict("____ book is here.", "那个", "这", ["这"], ["那个", "那"])
    assert contextual_conflict("We play ____.", "排球", "排球", ["排球运动"], ["排球"])


@pytest.mark.parametrize("votes,ok", [([1, 1, 1, 1], True), ([0, 0, 0, 0], False), ([1, 1], False)])
async def test_mask_disagreement_requires_blind_itemized_recheck(settings, monkeypatch, votes, ok):
    obj = Input.model_validate(payload())
    plan = Plan(choices=[1, 2, 3], us_sentence="We saw the taxi.", gb_sentence="We saw the taxi.")
    step = Attempt(
        choices=plan.choices,
        links={1: "轨道交通", 2: "公共交通", 3: "运输工具"},
        slot_flags={"role": "1111", "answer": "1000"},
    )

    async def call(store, cfg, key, phase, prompt, data):
        assert set(data) == {"masked_sentences", "choices"} and "taxi" not in str(data)
        if phase == "masked-v1-0":
            return {"possible": [1, 2], "cue": "none", "why": "都是合理的交通工具"}
        return {"plausible": votes, "cue": "none", "why": "四种交通工具都可以看见"}

    monkeypatch.setattr(cascade, "_call", call)
    try:
        issues = await cascade.masked_test(None, settings, obj, obj.profile, plan, 0, step)
    except ValueError:
        assert not ok
        return
    assert (not issues) == ok
    if ok:
        assert set(step.mask_possible) == {0, 1, 2, 3}


@pytest.mark.parametrize(
    ("model", "failure", "allowed"),
    [
        ("another-model", "entry_assistant_model_mismatch", False),
        ("deepseek-flash", "model_incomplete", False),
        ("deepseek-flash", "model_json_invalid", True),
    ],
)
async def test_settlement_distinguishes_repairable_output_on_replay(
    settings, store, monkeypatch, model, failure, allowed
):
    from pydantic import SecretStr

    from tsz_agent.supervisor import gateway, recognition

    cfg = settings.model_copy(
        update={"supervisor_enabled": True, "deepseek_api_key": SecretStr("fixture")}
    )
    obj = Input.model_validate(payload())
    phases = []

    async def call(cfg, prompt, data, **kwargs):
        phases.append(prompt)
        return None, dict(
            model=model,
            input_tokens=10,
            output_tokens=12,
            failure_code=failure,
            completion_observed=True,
        )

    monkeypatch.setattr(gateway, "complete_direct", call)
    for _ in range(2):
        with pytest.raises(Problem) as err:
            await recognition._call(store, cfg, obj.request_id, "zh-relations-v1", "check", {})
        assert err.value.code == (
            "recognition_repairable_output" if allowed else "recognition_invalid_output"
        )
    assert len(phases) == 1


async def test_specialist_budget_is_scoped_and_replay_is_free(settings, store, monkeypatch):
    from pydantic import SecretStr

    from tsz_agent.supervisor import gateway, recognition

    cfg = settings.model_copy(
        update={"supervisor_enabled": True, "deepseek_api_key": SecretStr("fixture")}
    )
    obj = Input.model_validate(payload())
    obj.profile.role_only = True
    calls = []

    async def provider(cfg, prompt, data, **kwargs):
        calls.append(prompt)
        return {}, dict(model="deepseek-flash", input_tokens=10, output_tokens=12)

    async def attempt(store, cfg, body, profile):
        for n in range(11):
            await recognition._call(store, cfg, body.request_id, f"retry-{n}", "question", {})

    monkeypatch.setattr(gateway, "complete_direct", provider)
    monkeypatch.setattr(cascade, "cascade", attempt)
    for _ in range(2):
        with pytest.raises(Problem) as err:
            await recognition.generate(store, cfg, obj)
        assert err.value.code == "recognition_budget"
        assert recognition.stages_left.get() is None
        assert len(calls) == 10


async def test_known_consonant_sound_on_repaired_template(settings, monkeypatch):
    obj = target("uniform", "noun", "N-COUNT")
    audit = Assessment()

    async def call(store, cfg, key, phase, instruction, ctx):
        if phase == "stem-plan":
            return {"frames": ["I need ____ for school."]}
        assert ("I need a uniform for school.",) * 2 in ctx["stems"]
        return {"valid": "1"}

    monkeypatch.setattr(stems, "_call", call)
    assert await stems.select_stem(None, settings, obj, obj.profile, audit)
