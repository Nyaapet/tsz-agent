"""A teaching axis influences ranking. It never proves a suggestion correct."""

import httpx
import pytest
from pydantic import SecretStr
from test_recognition_cascade import payload

from tsz_agent.app import create_app
from tsz_agent.supervisor import gateway


@pytest.mark.parametrize(
    "case",
    [
        "exact",
        "wrong",
        "missing",
        "repeat",
        "other",
        "uncertain",
        "cross",
        "cross_and_peer",
        "excluded",
        "conflict",
        "foreign",
        "budget",
    ],
)
async def test_teaching_review_is_independent_and_binds_text(settings, store, monkeypatch, case):
    cfg = settings.model_copy(
        update={"supervisor_enabled": True, "deepseek_api_key": SecretStr("fixture")}
    )
    q = payload()
    q["teaching"] = {"version": 1, "groups": [{"name": "市内客运", "peers": [1, 2, 4]}]}
    if case == "excluded":
        q["excluded"] = ["计程费用"]
    if case == "foreign":
        q["teaching"]["groups"][0]["peers"] = [1, 2, 9]
    calls = []

    async def mock(cfg, prompt, context, *, selection, **kwargs):
        calls.append(context)
        if "stems" in context:
            result = {"valid": "" if case == "budget" else "1" * len(context["stems"])}
        elif "sentences_by_id" in context:
            result = {k: {"us": 1, "gb": 1} for k in context["sentences_by_id"]}
        elif "cards" in context:
            result = {
                "grounded": [1, 2, 3, 4],
                "members": [1, 2, 3, 4],
                "conflicts": [],
                "outliers": [],
                "concept": "城市交通工具",
            }
        elif "eligible" in context:
            result = {
                "dimension": "城市道路车辆",
                "links": [
                    [3, "都能运载人或货物上路"],
                    [1, "客运列车有固定路线"],
                    [2, "公交车需要在车站上车"],
                    [4, "自行车是人力骑行"],
                ],
                "reserve": [],
                "fits": [1, 2, 3, 4],
            }
        elif "masked_sentences" in context:
            result = {"possible": [1, 2, 3, 4], "cue": "none", "why": "都可以从车站出发"}
            if case == "budget" and sum("masked_sentences" in c for c in calls) == 1:
                result["possible"] = [1, 1]
        elif "candidates_zh" in context:
            assert case != "budget", "独立盲答超出本次组题预算"
            assert set(context) == {"candidates_zh", "sentences", "target", "level", "pos"}
            assert set(context["candidates_zh"]) == {"出租车", "火车", "公交车", "自行车"}
            result = {
                "accept": ["出租车"],
                "reject": ["火车", "公交车", "自行车"],
                "usage": 1,
                "uncertain": [],
            }
            if case == "wrong":
                result.update(accept=["火车"], reject=["出租车", "公交车", "自行车"])
            if case == "missing":
                result["reject"].pop()
            if case == "repeat":
                result["reject"].append("出租车")
            if case == "other":
                result["reject"][-1] = "轿车"
            if case == "uncertain":
                result["uncertain"] = [result["reject"].pop()]
            if case == "conflict":
                result["usage"] = 0
        elif "options" in context:
            result = {"translations": ["出租车"], "natural": 1, "conflicts": []}
        elif "rows" in context:
            result = {
                "members": [1, 2, 3, 4],
                "concept": "公共出行工具",
                "aligned": [1, 2, 3, 4],
                "natural": [] if case in {"excluded", "cross_and_peer"} else [1, 2, 3, 4],
                "conflicts": [],
            }
        elif "sentences" in context:
            result = {
                "readings": [
                    {
                        "taxi": (
                            "火车"
                            if case in {"cross", "cross_and_peer"}
                            else "计程费用"
                            if case == "excluded"
                            else "出租车"
                        )
                        if len(context["sentences"]) > 1
                        else "出租车",
                        "train": "火车",
                        "bike": "自行车",
                        "bus": "公交车",
                        "truck": "货车",
                    }[s[0]]
                    for s in context["sentences"]
                ]
            }
        else:
            result = {"frames": ["I saw the ____ at the station."]}
        return result, {"model": "deepseek-flash", "input_tokens": 100, "output_tokens": 30}

    monkeypatch.setattr(gateway, "complete_direct", mock)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=create_app(cfg)),
        base_url="http://test",
        headers={"Authorization": "Bearer " + cfg.api_token.get_secret_value()},
    ) as client:
        r = await client.post("/v2/lexicon/recognition", json=q)
        if case == "foreign":
            assert r.status_code == 422 and not calls
            return
        assert r.status_code == 200, r.text
        obj = r.json()
        if case in {"excluded", "cross_and_peer"}:
            assert obj["warnings"] and len(obj["assessment"]["attempts"]) == 1
            assert not any("cards" in c for c in calls)
            return
        if case == "budget":
            assert len(calls) == 12 and sum("masked_sentences" in c for c in calls) == 2
            assert obj["assessment"]["route"] == "held"
            assert "调用额度" in obj["warnings"][0]
            return
        assert (not obj["warnings"]) == (case == "exact")
        last = obj["assessment"]["attempts"][-1]
        assert set(last["choices"]) == {1, 2, 4}
        assert last["teaching_group"] == "市内客运"
        assert (obj["assessment"]["route"] == "strict") == (case == "exact")
        if case == "exact":
            assert last["confirmed_label"] == "出租车"
        n = len(calls)
        answers = [c for c in calls if "candidates_zh" in c]
        assert len(answers) == {"cross": 0, "conflict": 2}.get(case, 1)
        if case == "conflict":
            assert answers[1]["candidates_zh"] == answers[0]["candidates_zh"][::-1]
            assert not last["confirmed_label"]
        assert n <= 12
        assert (await client.post("/v2/lexicon/recognition", json=q)).json() == obj and n == len(
            calls
        )
