import httpx
import pytest

from tsz_agent.app import create_app
from tsz_agent.supervisor import gateway

PATH = "/v2/lexicon/entry-assistant/review-examples"
ITEMS = [
    {
        "index": 0,
        "kind": "usage",
        "headword": "bank",
        "target_locale": "en-GB",
        "medium_locale": "zh-Hans",
        "example": "I deposited cash at the bank.",
        "part_of_speech": "noun",
        "meanings": ["河岸"],
    },
    {
        "index": 1,
        "kind": "translation",
        "headword": "bank",
        "target_locale": "en-GB",
        "medium_locale": "zh-Hans",
        "example": "We sat on the river bank.",
        "translation": "我们坐在银行里。",
    },
]


@pytest.mark.parametrize(
    "result", ["valid", "duplicate", "unknown", "missing", "invalid_verdict", "long_draft"]
)
async def test_review_examples_only_accepts_complete_verdicts_for_current_indexes(
    settings, monkeypatch, result
):
    settings = settings.model_copy(
        update={"supervisor_enabled": True, "entry_assistant_model": "deepseek-v4.1-flash-free"}
    )
    items = [dict(item) for item in ITEMS]
    if result == "long_draft":
        items[0]["meanings"] = ["词" * 5000]
        items[1]["translation"] = "译" * 5000
    checked = [{"index": 0, "verdict": "mismatch"}, {"index": 1, "verdict": "unclear"}]

    async def complete(_, instruction, context, *, selection):
        assert selection.usage_model() == "opencode/opencode/deepseek-v4.1-flash-free"
        assert context == {"items": items}
        rows = {
            "valid": checked[::-1],
            "long_draft": checked[::-1],
            "duplicate": [checked[0], checked[0]],
            "unknown": [checked[0], {"index": 8, "verdict": "consistent"}],
            "missing": checked[:1],
            "invalid_verdict": [checked[0], {"index": 1, "verdict": "approve"}],
        }[result]
        return {"checks": rows}, {
            "model": selection.usage_model(),
            "model_identity_basis": "opencode_session",
        }

    monkeypatch.setattr(gateway, "complete_entry_assistant", complete)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(create_app(settings)), base_url="http://agent.test"
    ) as client:
        unauthorized = await client.post(PATH, json={"items": items})
        assert unauthorized.status_code == 401
        response = await client.post(
            PATH,
            json={"items": items},
            headers={"Authorization": "Bearer " + settings.api_token.get_secret_value()},
        )
    if result in {"valid", "long_draft"}:
        assert response.status_code == 200, response.text
        assert response.json() == {
            "checks": checked,
            "model": "opencode/opencode/deepseek-v4.1-flash-free",
        }
    else:
        assert response.status_code == 503
        assert response.json()["code"] == "example_review_invalid_output"
