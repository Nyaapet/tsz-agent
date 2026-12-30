from uuid import uuid4

import httpx
import pytest
from pydantic import SecretStr
from sqlalchemy import select

from tsz_agent.app import create_app
from tsz_agent.storage import ModelCall
from tsz_agent.supervisor import gateway

PATH = "/v2/lexicon/recognition"


async def test_choice_suggestions_are_bounded_review_only_and_replayed(
    settings, store, monkeypatch
):
    settings = settings.model_copy(
        update={"supervisor_enabled": True, "deepseek_api_key": SecretStr("test-key")}
    )
    requests = []

    async def generate(config, instruction, context, *, selection, **kwargs):
        requests.append(context)
        if "pool" in context:
            answer = {
                "category": "urban_places",
                "short_definition": "学校",
                "us_sentence": "I visited the school today.",
                "gb_sentence": "I visited the school today.",
                "common_text": True,
                "choices": [1, 2, 3],
                "warnings": [],
            }
        elif "masked" in context:
            assert "school" not in context["masked"][0]
            assert "correct" not in context
            assert ("theater", "theatre", "剧院") in context["choices"]
            answer = {"fits": "1111", "role": "1111"}
        else:
            answer = {
                "match": "".join("1" if text == "学校" else "0" for text in context["options"]),
                "natural": 1,
                "distinct": 1,
            }
        return answer, {"model": "deepseek-flash", "input_tokens": 60, "output_tokens": 20}

    monkeypatch.setattr(gateway, "complete_direct", generate)
    headers = {"Authorization": "Bearer " + settings.api_token.get_secret_value()}
    body = {
        "request_id": str(uuid4()),
        "us": "school",
        "gb": "school",
        "pos": "noun",
        "level": "A1",
        "definitions": ["学校"],
        "english": ["a place to study"],
        "equivalents": [],
        "excluded": [],
        "categories": ["urban_places"],
        "pool": [
            ["bank", "bank", "银行"],
            ["theater", "theatre", "剧院"],
            ["hospital", "hospital", "医院"],
        ],
        "examples": [],
    }
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(create_app(settings, store)), base_url="http://agent.test"
    ) as client:
        assert (await client.post(PATH, json=body)).status_code == 401
        first = await client.post(PATH, json=body, headers=headers)
        assert first.status_code == 200, first.text
        assert first.json()["requires_human_review"] is True
        assert first.json()["choices"] == [1, 2, 3]
        assert (await client.post(PATH, json=body, headers=headers)).json() == first.json()
        assert (
            await client.post(PATH, json=dict(body, us="modified"), headers=headers)
        ).status_code == 409
    assert len(requests) == 3
    async with store.sessions() as session:
        calls = list(await session.scalars(select(ModelCall)))
        assert len(calls) == 3 and all(r.input_tokens == 60 for r in calls)


@pytest.mark.parametrize("not_sent", [True, False])
async def test_retry_only_dispatches_when_provider_confirmed_no_send(
    settings, store, monkeypatch, not_sent
):
    settings = settings.model_copy(
        update={"supervisor_enabled": True, "deepseek_api_key": SecretStr("test-key")}
    )
    sent = []

    async def unavailable(*args, **kwargs):
        sent.append(1)
        raise gateway.DirectProviderError("offline", not_sent=not_sent)

    monkeypatch.setattr(gateway, "complete_direct", unavailable)
    headers = {"Authorization": "Bearer " + settings.api_token.get_secret_value()}
    request = dict(
        request_id=str(uuid4()),
        us="school",
        gb="school",
        pos="noun",
        level="A1",
        definitions=["学校"],
        english=[],
        equivalents=[],
        excluded=[],
        categories=["urban_places"],
        pool=[],
        examples=[],
    )
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(create_app(settings, store)), base_url="http://agent.test"
    ) as client:
        assert (await client.post(PATH, json=request, headers=headers)).status_code == 503
        assert (await client.post(PATH, json=request, headers=headers)).status_code == (
            503 if not_sent else 409
        )
        assert len(sent) == (2 if not_sent else 1)


async def test_downgrade_protects_recognition_billing_evidence(store):
    from alembic.config import Config
    from alembic.migration import MigrationContext
    from alembic.operations import Operations
    from alembic.script import ScriptDirectory
    from sqlalchemy import text

    revision = ScriptDirectory.from_config(Config("alembic.ini")).get_revision("0014_recognition")
    assert revision is not None

    def run(connection):
        with Operations.context(MigrationContext.configure(connection)):
            revision.module.downgrade()

    async with store.engine.connect() as db:
        await db.execute(
            text(
                "INSERT INTO agent_recognition_calls(request_id,phase,fingerprint,call_id) VALUES (:id,'compose','test',:call)"
            ),
            {"id": uuid4(), "call": uuid4()},
        )
        with pytest.raises(RuntimeError, match="retained recognition"):
            await db.run_sync(run)


async def test_pool_prepare_then_retry_only_a_rejected_combination(settings, store, monkeypatch):
    settings = settings.model_copy(
        update={"supervisor_enabled": True, "deepseek_api_key": SecretStr("isolated")}
    )
    sent = []

    async def infer(config, instruction, context, *, selection, **kwargs):
        sent.append(context)
        if "pool" in context:
            answer = {
                "plans": [
                    {
                        "choices": [1, 2, 3],
                        "frame": "We walked past the ____ today.",
                    },
                    {
                        "choices": [3, 4, 2],
                        "frame": "We met outside the ____ today.",
                    },
                ]
            }
        elif "masked" in context:
            assert "school" not in context["masked"][0]
            answer = {"fits": "1111", "role": "1111", "aligned": "1111", "overlap": 0}
        elif "sentences" in context:
            assert "学校" not in str(context)
            answer = {"readings": ["甲", "乙", "丙", "丁"]}
        elif "options" in context:
            answer = {
                "match": "1111"
                if "walked" in context["s"][0]
                else "".join("1" if x == "学校" else "0" for x in context["options"]),
                "natural": 1,
                "distinct": 1,
            }
        else:
            answer = {
                "short_definition": "学校",
                "topic": "公共场所",
                "neighbors": ["museum", "hospital", "bank"],
                "avoid": ["academy"],
                "independent": True,
            }
        return answer, {"model": "deepseek-flash", "input_tokens": 80, "output_tokens": 30}

    monkeypatch.setattr(gateway, "complete_direct", infer)
    headers = {"Authorization": "Bearer " + settings.api_token.get_secret_value()}
    body = dict(
        request_id=str(uuid4()),
        us="school",
        gb="school",
        level="A1",
        pos="noun",
        definitions=["学校"],
        equivalents=[],
        excluded=[],
        english=[],
        examples=[],
    )
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(create_app(settings, store)), base_url="http://agent.test"
    ) as client:
        profile = await client.post(PATH + "/profile", json=body, headers=headers)
        assert profile.status_code == 200, profile.text
        assert profile.json()["requires_human_review"] is True
        assert "pool" not in sent[0]
        request = dict(
            body,
            profile=profile.json(),
            pool=[
                ["bank", "bank", "银行"],
                ["hospital", "hospital", "医院"],
                ["museum", "museum", "博物馆"],
                ["shop", "shop", "商店"],
            ],
            categories=["urban_places"],
            preferred_category="urban_places",
        )
        res = await client.post(PATH, json=request, headers=headers)
        assert res.status_code == 200, res.text
        assert res.json()["choices"] == [3, 4, 2] and res.json()["warnings"] == []
        assert res.json()["short_definition"] == "学校"
        assert res.json()["requires_human_review"] is True
        assert (await client.post(PATH, json=request, headers=headers)).json() == res.json()
    # A known multi-answer plan must not incur a substitution call.
    assert len(sent) == 6
    assert ["masked" in e for e in sent] == [False, False, False, False, False, True]


def test_rejects_literal_region_codes_even_when_target_occurs_once():
    from tsz_agent.supervisor.recognition import Input, Profile
    from tsz_agent.supervisor.recognition_plans import Plan, checked_options

    p = Profile(short_definition="一", topic="数量单位", neighbors=[], avoid=[], independent=True)
    body = Input(
        request_id=uuid4(),
        us="one",
        gb="one",
        pos="numeral",
        level="A1",
        definitions=["一"],
        english=[],
        excluded=[],
        equivalents=[],
        examples=[],
        categories=["数量单位"],
        pool=[("two", "two", "二"), ("six", "six", "六"), ("ten", "ten", "十")],
    )
    bad = Plan(
        choices=[1, 2, 3],
        us_sentence="Can us bring one more chair?",
        gb_sentence="Can gb bring one more chair?",
    )
    with pytest.raises(ValueError):
        checked_options(body, p, bad)


def test_authoritative_regional_forms_fill_one_shared_slot():
    from tsz_agent.supervisor.recognition import Input
    from tsz_agent.supervisor.recognition_plans import Frame

    body = Input(
        request_id=uuid4(),
        us="color",
        gb="colour",
        pos="noun",
        level="A1",
        definitions=["颜色"],
        english=[],
        equivalents=[],
        excluded=[],
        examples=[],
        pool=[],
        categories=["颜色形状"],
    )
    p = Frame(choices=[1, 2, 3], frame="I like this ____.").realize(body)
    assert p.us_sentence == "I like this color." and p.gb_sentence == "I like this colour."
    for bad in ("A ____ful card.", "A ____ is a ____.", "Please choose one."):
        with pytest.raises(ValueError):
            Frame(choices=[1, 2, 3], frame=bad).realize(body)


@pytest.mark.parametrize(
    ("peer", "definition", "frame"),
    [
        ("coach", "长途客车", "The new ____ read the list of names."),
        ("line", "线", "I read the same ____ twice yesterday."),
        ("bank", "银行", "They sat on the ____ of the river."),
    ],
)
async def test_substitution_must_fit_the_selected_meaning(
    settings, store, monkeypatch, peer, definition, frame
):
    from tsz_agent.supervisor import recognition_plans as plans
    from tsz_agent.supervisor.recognition import Input, Profile

    info = Profile(short_definition="校长", topic="职业", neighbors=[], avoid=[], independent=True)
    body = Input(
        request_id=uuid4(),
        us="principal",
        gb="principal",
        pos="noun",
        level="A2",
        definitions=["校长"],
        english=[],
        equivalents=[],
        excluded=[],
        examples=[],
        categories=["职业"],
        pool=[(peer, peer, definition), ("teacher", "teacher", "老师"), ("pupil", "pupil", "学生")],
    )

    async def judge(store, config, key, phase, instruction, context):
        if "options" in context:
            return {
                "match": "".join("1" if x == "校长" else "0" for x in context["options"]),
                "natural": 1,
                "distinct": 1,
            }
        if "readings" not in context and "choices" not in context:
            assert definition not in str(context)
            return {"readings": ["甲", "乙", "丙", "丁"]}
        return {
            "fits": "1111",
            "role": "1111",
            "aligned": "".join("0" if v[2] == definition else "1" for v in context["choices"]),
            "overlap": 0,
        }

    monkeypatch.setattr(plans, "_call", judge)
    plan = plans.Frame(choices=[1, 2, 3], frame=frame).realize(body)
    issues = await plans.evaluate(store, settings, body, info, plan, 0)
    assert any("义项" in v for v in issues)


async def test_prevalidated_frame_is_checked_without_paid_generation_or_answer_hint(
    settings, store, monkeypatch
):
    from tsz_agent.supervisor import recognition_plans as plans
    from tsz_agent.supervisor.recognition import Input, Profile

    seen = []

    async def judge(store, config, key, phase, instruction, context):
        seen.append(phase)
        if phase.startswith("sense-"):
            return dict(
                match="".join("1" if x == "网球" else "0" for x in context["options"]),
                natural=1,
                distinct=1,
            )
        if phase.startswith("read-"):
            assert not any(x in str(context) for x in ("网球", "排球", "棒球", "足球"))
            return {"readings": ["球类运动"] * 4}
        if phase.startswith("substitute-"):
            return dict(aligned="1111", fits="1111", role="1111", overlap=0)
        pytest.fail(f"unexpected paid phase {phase}")

    monkeypatch.setattr(plans, "_call", judge)
    info = Profile(short_definition="网球", topic="运动", neighbors=[], avoid=[], independent=True)
    body = Input(
        request_id=uuid4(),
        us="tennis",
        gb="tennis",
        pos="noun",
        level="A1",
        definitions=["网球"],
        english=[],
        equivalents=[],
        excluded=[],
        examples=[],
        categories=["运动"],
        profile=info,
        pool=[
            ("soccer", "soccer", "足球"),
            ("baseball", "baseball", "棒球"),
            ("volleyball", "volleyball", "排球"),
        ],
        patterns=[{"frame": "They play ____ after class.", "choices": [3, 1, 2]}],
    )
    result = await plans.assemble(store, settings, body, info)
    assert result.us_sentence == "They play tennis after class."
    assert result.choices == [3, 1, 2] and not result.warnings and result.requires_human_review
    assert seen == ["sense-0", "read-0", "substitute-0"]


@pytest.mark.parametrize(
    ("aligned", "peers", "passes"),
    [("1111", [1, 2, 3, 4], True), ("1111", [1, 2], False), ("1101", [1, 2, 3, 4], False)],
)
async def test_group_recheck_needs_three_explicit_members_and_no_conflicted_sense(
    settings, store, monkeypatch, aligned, peers, passes
):
    from tsz_agent.supervisor import recognition_plans as plan
    from tsz_agent.supervisor.recognition import Input, Profile

    seen = []

    async def infer(store, cfg, key, phase, instruction, context):
        seen.append(phase)
        if phase.startswith("sense-"):
            return dict(
                match="".join("1" if x == "向东" else "0" for x in context["options"]),
                natural=1,
                distinct=1,
            )
        if phase.startswith("read-"):
            return dict(readings=["向东", "向西", "向南", "向北"])
        if phase.startswith("substitute-"):
            return dict(aligned=aligned, role="0000", fits="1111", overlap=0)
        if phase == "group-check":
            assert "target" not in str(context)
            return {"groups": [{"plan": 1, "members": peers, "concept": "行驶的地理方向"}]}
        return {"plans": []}

    monkeypatch.setattr(plan, "_call", infer)
    profile = Profile(
        short_definition="向东", topic="方向", neighbors=[], avoid=[], independent=True
    )
    body = Input(
        request_id=uuid4(),
        us="east",
        gb="east",
        pos="adverb",
        level="A2",
        definitions=["向东"],
        english=[],
        equivalents=[],
        excluded=[],
        examples=[],
        categories=["方向"],
        profile=profile,
        pool=[("west", "west", "向西"), ("north", "north", "向北"), ("south", "south", "向南")],
        patterns=[dict(frame="They drove ____ along the coast.", choices=[1, 2, 3])],
    )
    result = await plan.assemble(store, settings, body, profile)
    assert (not result.warnings) == passes
    assert seen.count("group-check") == int(aligned == "1111")


def test_direction_slot_cannot_claim_a_noun_reading_after_a_motion_verb():
    from tsz_agent.supervisor.recognition import Input, Profile
    from tsz_agent.supervisor.recognition_plans import Frame, checked_options

    p = Profile(short_definition="东", topic="方向", neighbors=[], avoid=[], independent=True)
    body = Input(
        request_id=uuid4(),
        us="east",
        gb="east",
        pos="noun",
        level="A2",
        definitions=["东"],
        english=[],
        equivalents=[],
        excluded=[],
        examples=[],
        categories=["方向"],
        profile=p,
        pool=[("west", "west", "西"), ("north", "north", "北"), ("south", "south", "南")],
    )
    with pytest.raises(ValueError):
        checked_options(
            body, p, Frame(choices=[1, 2, 3], frame="The room faces ____.").realize(body)
        )
    assert (
        len(
            checked_options(
                body,
                p,
                Frame(choices=[1, 2, 3], frame="The wind came from the ____.").realize(body),
            )
        )
        == 4
    )


@pytest.mark.parametrize(
    ("assigned", "reading", "others", "expected"),
    [
        ("货车车厢", "卡车", ["卡车；货车"], True),
        ("确信的", "自信的", ["自信的"], True),
        ("银行", "银行", ["银行家", "河岸"], False),
        ("向东", "向东（行驶）", ["东部"], False),
        ("电子邮件", "邮件", ["电子邮箱"], False),
        ("银行", "河岸；河边", ["河岸"], True),
        ("教练", "长途客车", ["长途客车"], True),
    ],
)
def test_an_exact_competing_sense_vetoes_even_a_positive_model_vote(
    assigned, reading, others, expected
):
    from tsz_agent.supervisor.recognition_plans import contradicts

    assert contradicts(assigned, reading, others) == expected


def test_short_sports_reading_cannot_hide_a_thing_activity_mismatch():
    from tsz_agent.supervisor.recognition_plans import contextual_conflict

    assert contextual_conflict("They play ____ after school.", "排球", "排球", ["排球运动", "排球"])
    assert not contextual_conflict(
        "They play ____ after school.", "排球运动", "排球", ["排球（球）", "排球"]
    )
    assert not contextual_conflict("Please put the ____ here.", "排球", "排球", ["排球运动"])
    assert not contextual_conflict("They play ____ after school.", "足球", "足球", [])


def test_broad_place_concept_never_pairs_with_a_specific_location():
    from tsz_agent.supervisor.recognition_plans import location_overlap

    assert location_overlap(["城市", "地方", "王国", "海滩"])
    assert location_overlap(["教室", "车库", "场所", "书房"])
    assert not location_overlap(["城市", "村庄", "海滩", "山谷"])


async def test_group_plans_shared_once_only_bind_existing_terms(settings, store, monkeypatch):
    settings = settings.model_copy(
        update={"supervisor_enabled": True, "deepseek_api_key": SecretStr("test-key")}
    )
    sent = []

    async def model(cfg, prompt, data, *, selection, **kwargs):
        sent.append(data)
        return {
            "plans": [
                {"frame": "We met at the ____ after class.", "members": [1, 2, 3, 4]},
                {"frame": "We met by the ____.", "members": [1, 2, 3, 9]},
                {"frame": "No valid slot.", "members": [1, 2, 3, 4]},
                {"frame": "This ____ closes at four.", "members": [2, 2, 1, 4]},
            ]
        }, {"model": "deepseek-flash", "input_tokens": 80, "output_tokens": 30}

    monkeypatch.setattr(gateway, "complete_direct", model)
    req = dict(
        request_id=str(uuid4()),
        pos="noun",
        level="A1",
        topic="服务场所",
        terms=[
            ["school", "school", "学校"],
            ["bank", "bank", "银行"],
            ["cinema", "cinema", "电影院"],
            ["shop", "shop", "商店"],
        ],
        targets=[1, 2],
    )
    headers = {"Authorization": "Bearer " + settings.api_token.get_secret_value()}
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(create_app(settings, store)), base_url="http://agent.test"
    ) as client:
        path = PATH + "/group"
        assert (await client.post(path, json=req)).status_code == 401
        a = await client.post(path, json=req, headers=headers)
        assert a.status_code == 200, a.text
        assert a.json() == {
            "plans": [{"frame": "We met at the ____ after class.", "members": [1, 2, 3, 4]}],
            "requires_human_review": True,
        }
        assert (await client.post(path, json=req, headers=headers)).json() == a.json()
        assert (
            await client.post(path, json=dict(req, targets=[2, 3]), headers=headers)
        ).status_code == 409
    assert len(sent) == 1


@pytest.mark.parametrize(
    ("pos", "frame", "words", "expected"),
    [
        ("conjunction", "____ they ran.", ["until", "if", "and", "though"], False),
        (
            "conjunction",
            "She stayed ____ the rain stopped.",
            ["until", "when", "although", "if"],
            True,
        ),
        ("preposition", "The children ran ____.", ["during", "between", "from", "against"], False),
        ("determiner", "Please bring ____ books.", ["each", "every", "all", "no"], False),
        ("determiner", "Please bring ____ books.", ["many", "several", "more", "enough"], True),
        ("pronoun", "____ is here.", ["they", "she", "I", "we"], False),
        ("pronoun", "____ can help us.", ["he", "she", "they", "you"], True),
        ("pronoun", "____ called me.", ["herself", "she", "he", "myself"], False),
    ],
)
def test_grammar_role_guards(pos, frame, words, expected):
    from tsz_agent.supervisor.recognition_groups import compatible_slot

    assert compatible_slot(pos, frame, words) == expected


async def test_group_supplement_only_for_uncovered_members_and_all_references_checked(
    store, settings, monkeypatch
):
    from tsz_agent.supervisor import recognition_groups as cg

    seen = []

    async def direct(store, cfg, key, phase, system, data):
        seen.append(phase)
        if phase == "semantic-group":
            return {
                "plans": [
                    {"frame": "They passed the ____ again.", "members": [1, 3, 4, 5]},
                    {"frame": "They saw the ____.", "members": [2, 3]},
                ]
            }
        assert data["missing"] == [2]
        return {
            "plans": [
                {"target": 2, "others": [3, 4, 5], "frame": "We went to the ____ yesterday."},
                {"target": 1, "others": [3, 4, 5], "frame": "We met outside the ____."},
                {"target": 2, "others": [1, 2, 4], "frame": "They passed the ____ today."},
            ]
        }

    monkeypatch.setattr(cg, "_call", direct)
    q = cg.GroupInput(
        request_id=uuid4(),
        pos="noun",
        level="A1",
        topic="服务场所",
        terms=[
            ("bank", "bank", "银行"),
            ("hospital", "hospital", "医院"),
            ("cinema", "cinema", "电影院"),
            ("museum", "museum", "博物馆"),
            ("school", "school", "学校"),
        ],
        targets=[1, 2],
    )
    result = await cg.generate(store, settings, q)
    assert seen == ["semantic-group", "group-complete"]
    assert [p.members for p in result.plans] == [[1, 3, 4, 5], [2, 3, 4, 5]]


async def test_role_frames_never_dispatch_free_generation(store, settings, monkeypatch):
    from tsz_agent.supervisor import recognition_plans as plans
    from tsz_agent.supervisor.recognition import Input, Profile

    p = Profile(
        short_definition="她",
        topic="指代",
        neighbors=[],
        avoid=[],
        independent=False,
        role_only=True,
    )
    query = Input(
        request_id=uuid4(),
        us="she",
        gb="she",
        pos="pronoun",
        level="A1",
        definitions=["她"],
        equivalents=[],
        english=[],
        excluded=[],
        examples=[],
        pool=[("you", "you", "你"), ("he", "he", "他"), ("it", "it", "它")],
        categories=["指代"],
        profile=p,
        patterns=[],
    )

    async def unexpected(*args, **kwargs):
        pytest.fail("No usable slot must not incur a model call")

    monkeypatch.setattr(plans, "_call", unexpected)
    result = await plans.assemble(store, settings, query, p)
    assert result.warnings and not result.choices


@pytest.mark.parametrize(
    ("risk", "changed", "expected"),
    [(False, False, True), (False, True, False), (True, False, False)],
)
async def test_screening_skips_risky_or_obsolete_evidence(
    store, settings, monkeypatch, risk, changed, expected
):
    from tsz_agent.supervisor import recognition_screen as screening

    seen = []

    async def provider(store, cfg, key, phase, prompt, data):
        seen.append(data["rows"])
        return {"same_role": 1, "aligned": 1, "natural": 1, "confusable": 1, "overlap": 0}

    monkeypatch.setattr(screening, "_call", provider)
    result = await screening.screen(
        store,
        settings,
        uuid4(),
        screening.Pair(
            first=("my", "my", "我的"),
            second=("your", "your", "你的"),
            sentence="Please bring my notebook.",
            pos="determiner",
            risk=risk,
            changed=changed,
        ),
    )
    assert (result == "suggest") is expected
    assert len(seen) == int(expected)
    if expected:
        assert {r[-1] for r in seen[0]} == {
            "Please bring my notebook.",
            "Please bring your notebook.",
        }
    assert not screening.accepts(
        {"same_role": 1, "aligned": 1, "natural": 1, "confusable": 1, "overlap": 1}
    )
    assert not screening.accepts({"same_role": 1, "aligned": 1, "natural": 1, "overlap": 0})


def test_pinned_repair_rejects_same_options_and_keeps_both_dialects():
    from tsz_agent.supervisor.recognition import Anchor
    from tsz_agent.supervisor.recognition_plans import replacements

    anchor = Anchor(
        us_sentence="We saw the theater.",
        gb_sentence="We saw the theatre.",
        previous=["park", "cinema", "school"],
    )
    pool = [(w, w, w) for w in ["park", "cinema", "school", "museum", "bank"]]
    result = replacements(
        anchor, pool, [[2, 1, 3], [0, 1, 2], [1, 1, 2], [4, 5, 6], [1, 2, 4], [4, 2, 1], [5, 4, 1]]
    )
    assert [r.choices for r in result] == [[1, 2, 4], [5, 4, 1]]
    assert all(
        r.us_sentence == anchor.us_sentence and r.gb_sentence == anchor.gb_sentence for r in result
    )


@pytest.mark.parametrize(
    ("pos", "frame", "words", "expected"),
    [
        ("pronoun", "Please call ____ tomorrow.", ["she", "he", "they", "you"], False),
        ("pronoun", "____ of the players will travel.", ["each", "most", "several", "both"], True),
        (
            "pronoun",
            "____ of the players will travel.",
            ["each", "most", "everyone", "both"],
            False,
        ),
        ("determiner", "We will need ____ water.", ["more", "few", "less", "enough"], False),
        (
            "conjunction",
            "I will wait ____ the bus arrives.",
            ["if", "when", "until", "though"],
            True,
        ),
        ("conjunction", "I will wait ____ the next bus.", ["if", "when", "until", "though"], False),
    ],
)
def test_functional_slots_do_not_mix_clauses_case_or_mass_nouns(pos, frame, words, expected):
    from tsz_agent.supervisor.recognition_groups import compatible_slot

    assert compatible_slot(pos, frame, words) is expected


async def test_repair_only_changes_distractors_then_runs_all_three_checks(
    store, settings, monkeypatch
):
    from tsz_agent.supervisor import recognition_plans as plans
    from tsz_agent.supervisor.recognition import Anchor, Input, Profile

    phases = []

    async def judge(store, cfg, key, phase, prompt, context):
        phases.append(phase)
        if phase == "replace-options":
            assert context["sentences"] == ["We saw the theater.", "We saw the theatre."]
            return {"choices": [[3, 2, 1], [1, 2, 4]], "us_sentence": "Never use this sentence."}
        if phase == "sense-0":
            return {
                "match": "".join("1" if w == "剧院" else "0" for w in context["options"]),
                "natural": 1,
                "distinct": 1,
            }
        if phase == "read-0":
            return {"readings": ["场所"] * 4}
        if phase == "substitute-0":
            return {"aligned": "1111", "fits": "1111", "role": "1111", "overlap": 0}
        pytest.fail(phase)

    monkeypatch.setattr(plans, "_call", judge)
    profile = Profile(
        short_definition="剧院", topic="服务场所", neighbors=[], avoid=[], independent=False
    )
    body = Input(
        request_id=uuid4(),
        us="theater",
        gb="theatre",
        pos="noun",
        level="A2",
        definitions=["剧院"],
        english=[],
        equivalents=[],
        excluded=[],
        examples=[],
        categories=["服务场所"],
        profile=profile,
        anchor=Anchor(
            us_sentence="We saw the theater.",
            gb_sentence="We saw the theatre.",
            previous=["museum", "cinema", "bank"],
        ),
        pool=[
            ("museum", "museum", "博物馆"),
            ("cinema", "cinema", "电影院"),
            ("bank", "bank", "银行"),
            ("school", "school", "学校"),
        ],
    )
    result = await plans.assemble(store, settings, body, profile)
    assert result.choices == [1, 2, 4] and result.requires_human_review and not result.warnings
    assert (result.us_sentence, result.gb_sentence) == (
        "We saw the theater.",
        "We saw the theatre.",
    )
    assert phases == ["replace-options", "sense-0", "read-0", "substitute-0"]


def test_spatial_slot_rejects_among_two_and_allows_multiple_objects():
    from tsz_agent.supervisor.recognition_groups import compatible_slot

    words = ["among", "in", "on", "beside"]
    assert not compatible_slot("preposition", "We hid ____ the two boxes.", words)
    assert compatible_slot("preposition", "We hid ____ the boxes.", words)
