import json

import httpx
import pytest
from openai import AsyncOpenAI
from pydantic import SecretStr
from pydantic_ai import UsageLimits
from pydantic_ai.exceptions import (
    ModelConnectionError,
    ModelHTTPError,
    UnexpectedModelBehavior,
    UsageLimitExceeded,
)
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.providers.deepseek import DeepSeekProvider
from test_review_regressions import completion, mocked_model
from test_validators import proposal

from tsz_agent.clients.tsz import TaskError
from tsz_agent.models.deepseek import DeepSeekModel
from tsz_agent.schemas import Usage


async def test_real_sdk_serialization_typed_output_and_usage_without_network(
    settings, generation_data, context, pool
):
    calls = []

    async def respond(request):
        body = json.loads(request.content)
        calls.append(body)
        content = (
            {"proposal": proposal(["c01", "c02", "c03"]).model_dump(mode="json")}
            if len(calls) == 1
            else {"verdict": "needs_revision", "issues": ["题干缺少语境"]}
        )
        return httpx.Response(
            200,
            json={
                "id": "mock-completion",
                "object": "chat.completion",
                "created": 1,
                "model": "deepseek-flash",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": json.dumps(content)},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 40, "completion_tokens": 60, "total_tokens": 100},
            },
        )

    config = settings.model_copy(update={"deepseek_api_key": SecretStr("test-key-no-network")})
    model = DeepSeekModel(config, Usage())
    assert model.provider.client.max_retries == 0
    await model.close()
    http = httpx.AsyncClient(transport=httpx.MockTransport(respond))
    client = AsyncOpenAI(
        api_key="test-key-no-network", base_url="https://deepseek.test", http_client=http
    )
    model.provider = DeepSeekProvider(openai_client=client)
    model.model = OpenAIChatModel(
        "deepseek-flash", provider=model.provider, profile=model.model.profile
    )
    try:
        generated = await model.generate(generation_data)
        reviewed = await model.review(
            {
                "original_prompt": "开始",
                "options": [
                    {"option_id": option, "candidate": c.model_dump(mode="json")}
                    for option, c in zip("ABCD", [context.target, *pool], strict=True)
                ],
            }
        )
        assert [c.candidate_ref for c in generated.distractors] == [c.candidate_ref for c in pool]
        assert reviewed.verdict == "needs_revision"
        assert model.usage().requests == 2
        assert model.usage().input_tokens == 80
        assert model.usage().output_tokens == 120
        assert model.usage().cost is None
        assert [item.phase for item in model.budget.metrics.values()] == ["generate", "review"]
        assert all(c["model"] == "deepseek-flash" for c in calls)
        assert all(c["thinking"]["type"] == "disabled" for c in calls)
        assert all("reasoning_effort" not in c for c in calls)
        outbound = json.dumps(calls, ensure_ascii=False)
        for candidate in [context.target, *pool]:
            assert candidate.spelling in outbound and candidate.definition in outbound
            assert candidate.candidate_ref not in outbound
            assert str(candidate.source.publication_id) not in outbound
            assert candidate.content_fingerprint not in outbound
    finally:
        await model.close()


@pytest.mark.parametrize("phase", ["generate", "review"])
@pytest.mark.parametrize(
    "failure, cause_type, code, retryable, request_count",
    [
        ("connection", ModelConnectionError, "model_unavailable", True, 1),
        (401, ModelHTTPError, "model_unavailable", False, 1),
        (429, ModelHTTPError, "model_unavailable", True, 1),
        (500, ModelHTTPError, "model_unavailable", True, 1),
        ("invalid-output", UnexpectedModelBehavior, "model_output_invalid", False, 2),
        ("usage-limit", UsageLimitExceeded, "model_budget_exceeded", False, 0),
    ],
)
async def test_failure_preserves_task_error_and_request_count(
    settings, generation_data, phase, failure, cause_type, code, retryable, request_count
):
    calls = []

    async def respond(request):
        calls.append(request)
        if failure == "connection":
            raise httpx.ConnectError("synthetic connection failure", request=request)
        if isinstance(failure, int):
            return httpx.Response(failure, json={"error": {"message": "synthetic HTTP error"}})
        return completion({"invalid": True})

    model = await mocked_model(settings, respond)
    if failure == "usage-limit":
        model.limits = UsageLimits(request_limit=0)
    try:
        with pytest.raises(TaskError) as caught:
            if phase == "generate":
                await model.generate(generation_data)
            else:
                await model.review({"original_prompt": "开始"})
        assert caught.value.code == code
        assert caught.value.retryable is retryable
        cause = caught.value.__cause__
        assert isinstance(cause, cause_type)
        assert caught.value.__context__ is cause
        assert caught.value.__suppress_context__
        assert len(calls) == model.usage().requests == request_count
        assert [metric.phase for metric in model.budget.metrics.values()] == [phase] * request_count
    finally:
        await model.close()
