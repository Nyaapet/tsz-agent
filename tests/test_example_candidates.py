from uuid import uuid4

import pytest
from pydantic import ValidationError
from test_supervisor import new_run, request

from tsz_agent.storage import Conflict
from tsz_agent.supervisor import gateway, workflow
from tsz_agent.supervisor.lexicon import Input, Proposals, validate_rows

OPTIONS = {
    "count": 2,
    "levels": ["A1", "A2"],
    "scene": "周末",
    "requirements": "包含对话",
    "translate": True,
}
EXAMPLES = [
    {"sense": 0, "level": "A2", "text": "Shall we meet tomorrow?"},
    {"sense": 0, "level": "A1", "text": "Tomorrow is Sunday."},
]
TRANSLATIONS = [
    {"example": 0, "text": "我们明天见面好吗？"},
    {"example": 1, "text": "明天是星期天。"},
]
SOURCE = {"source": "有道", "locator": "entry@1", "excerpt": "tomorrow · 明天", "status": "found"}


def generation(**updates):
    data = request(["examples"]).model_dump(mode="json")
    data["scope"].update(senses=[{"pos": "noun", "gloss": "明天"}], example_options=OPTIONS)
    data["scope"].update(updates)
    data["materials"] = [SOURCE]
    return Input.model_validate(data)


def translated_items():
    return [
        {**example, "translation": translation["text"]}
        for example, translation in zip(EXAMPLES, TRANSLATIONS, strict=True)
    ]


@pytest.mark.parametrize(
    "invalid",
    [
        {"count": 0},
        {"count": 13},
        {"count": True},
        {"count": "2"},
        {"scene": "x" * 501},
        {"requirements": "x" * 501},
        {"levels": ["A1", "A1"]},
        {"levels": ["B3"]},
        {"translate": 1},
        {"unexpected": True},
    ],
)
def test_preference_validation(invalid):
    with pytest.raises(ValidationError):
        generation(example_options={**OPTIONS, **invalid})


@pytest.mark.parametrize(
    "invalid",
    [
        {"example_options": None},
        {"example_options": {"count": 1}},
        {"sections": ["grammar"]},
        {"sections": ["examples", "translations"]},
        {"senses": []},
        {"senses": [{"pos": "noun", "gloss": "明天"}] * 2},
        {"examples": ["Tomorrow is Sunday."]},
    ],
)
def test_preferences_require_one_empty_examples_section_and_one_sense(invalid):
    with pytest.raises(ValidationError):
        generation(**invalid)


async def test_translations_share_the_call_and_survive_candidate_reuse(
    store, settings, monkeypatch
):
    body = generation()
    calls = []

    async def generate(settings, instruction, context, **kwargs):
        calls.append(context)
        return {"items": translated_items()}, {"model": "deepseek-flash"}

    monkeypatch.setattr(gateway, "complete", generate)
    first = await workflow.advance(store, settings, body, mode="shared")
    assert first.requires_human_review and [s.section for s in first.steps] == ["examples"]
    assert first.proposals.model_dump()["examples"] == EXAMPLES
    assert first.proposals.model_dump()["translations"] == TRANSLATIONS
    assert (await workflow.advance(store, settings, body, mode="shared")) == first
    other = new_run(body, actor_id=uuid4())
    candidate = (await workflow.lookup(store, settings, other, mode="shared")).candidate
    assert candidate.source_run_id == body.scope.run_id
    assert candidate.result.proposals == first.proposals
    reused = await workflow.advance(store, settings, other, mode="shared")
    assert reused.proposals == first.proposals
    assert len(calls) == 1 and calls[0]["example_options"] == OPTIONS
    assert (calls[0]["target"], calls[0]["medium"]) == ("en-GB", "zh-Hans")
    for update in (
        {"count": 1},
        {"levels": []},
        {"scene": ""},
        {"requirements": ""},
        {"translate": False},
    ):
        changed = body.model_copy(deep=True)
        changed.scope.example_options = body.scope.example_options.model_copy(update=update)
        assert (await workflow.lookup(store, settings, changed, mode="shared")).candidate is None
        with pytest.raises(Conflict, match="run_scope_changed"):
            await workflow.advance(store, settings, changed, mode="shared")
    legacy = body.model_dump()
    del legacy["scope"]["example_options"]
    legacy = Input.model_validate(legacy)
    assert "example_options" not in legacy.scope.model_dump()
    assert (await workflow.lookup(store, settings, legacy, mode="shared")).candidate is None


async def test_untranslated_examples_do_not_require_extra_fields_or_calls(
    store, settings, monkeypatch
):
    body = generation(example_options={**OPTIONS, "translate": False, "levels": [], "count": 12})
    calls = []

    async def generate(settings, instruction, context, **kwargs):
        calls.append(context)
        return {"items": EXAMPLES}, {"model": "deepseek-flash"}

    monkeypatch.setattr(gateway, "complete", generate)
    first = await workflow.advance(store, settings, body, mode="shared")
    assert first.proposals.model_dump()["examples"] == EXAMPLES and not first.proposals.translations
    assert len(calls) == 1 and calls[0]["example_options"]["levels"] == []
    with pytest.raises(ValueError):
        validate_rows("examples", {"items": translated_items()}, body.scope, Proposals())


@pytest.mark.parametrize(
    "invalid",
    [
        {"sense": 1},
        {"sense": False},
        {"level": "B1"},
        {"text": "bad\nline"},
        {"translation": " "},
        {"translation": "x" * 501},
        {"example": 0},
        "excess",
        "missing",
    ],
)
def test_generated_examples_obey_requested_scope(invalid):
    scope = generation().scope
    rows = translated_items()
    if invalid == "excess":
        rows.append(rows[0].copy())
    elif invalid == "missing":
        del rows[0]["translation"]
    else:
        rows[0].update(invalid)
    with pytest.raises(ValueError):
        validate_rows("examples", {"items": rows}, scope, Proposals())


def test_pre_a1_examples_require_explicit_request():
    rows = translated_items()
    for row in rows:
        row["level"] = "Pre-A1"
    scope = generation(example_options={**OPTIONS, "levels": []}).scope
    with pytest.raises(ValueError, match="unrequested_level"):
        validate_rows("examples", {"items": rows}, scope, Proposals())
    scope = generation(example_options={**OPTIONS, "levels": ["Pre-A1"]}).scope
    assert len(validate_rows("examples", {"items": rows}, scope, Proposals())) == len(rows)
