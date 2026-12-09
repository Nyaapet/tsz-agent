"""Bounded model requests and usage receipts shared by supervisor agents."""

import json
from typing import Any, Literal, Protocol

from openai import AsyncOpenAI

from tsz_agent.config import Settings
from tsz_agent.models import opencode
from tsz_agent.schemas import ModelSelection

OUTPUT_LIMIT = 2400


class Completion(Protocol):
    async def __call__(
        self,
        settings: Settings,
        instruction: str,
        context: dict[str, Any],
        *,
        classify_failure: bool = False,
        reject_duplicate_keys: bool = False,
    ) -> tuple[object, dict[str, Any]]: ...


def entry_assistant_selection(settings: Settings) -> ModelSelection | None:
    if not settings.supervisor_enabled or settings.entry_assistant_model is None:
        return None
    return ModelSelection(
        source="opencode", provider_id="opencode", model_id=settings.entry_assistant_model
    )


async def complete_entry_assistant(
    settings: Settings,
    instruction: str,
    context: dict[str, Any],
    *,
    selection: ModelSelection,
    variant: Literal["default", "low"] = "default",
    classify_failure: bool = False,
    reject_duplicate_keys: bool = False,
) -> tuple[object, dict[str, Any]]:
    await opencode.OpenCodeModel.validate_selection(settings, selection, variant=variant)
    prompt = (
        instruction + "\n仅返回 JSON。以下是输入数据：\n" + json.dumps(context, ensure_ascii=False)
    )
    async with opencode.client(settings) as client:
        value = await opencode.generate_text(
            client,
            selection,
            prompt,
            max_output_tokens=OUTPUT_LIMIT,
            verify_response_model=True,
            variant=variant,
        )
    receipt = {
        "model": selection.usage_model(),
        "model_variant": variant,
        "model_identity_basis": "opencode_session",
        "input_tokens": None,
        "output_tokens": None,
    }
    try:
        return json.loads(value, object_pairs_hook=_unique_json_object), receipt
    except ValueError:
        return None, {**receipt, "failure_code": "model_json_invalid"}


def _unique_json_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("duplicate JSON object key")
    return result


async def complete(
    settings: Settings,
    instruction: str,
    context: dict[str, Any],
    *,
    classify_failure: bool = False,
    reject_duplicate_keys: bool = False,
) -> tuple[object, dict[str, Any]]:
    if not settings.deepseek_api_key:
        raise ValueError("model_unavailable")
    async with AsyncOpenAI(
        api_key=settings.deepseek_api_key.get_secret_value(),
        base_url=str(settings.supervisor_model_url),
        max_retries=0,
        timeout=30,
    ) as client:
        reply = await client.chat.completions.create(
            model=settings.deepseek_model,
            messages=[
                {"role": "system", "content": instruction},
                {"role": "user", "content": json.dumps(context, ensure_ascii=False)},
            ],
            response_format={"type": "json_object"},
            max_tokens=OUTPUT_LIMIT,
            extra_body={"thinking": {"type": "disabled"}},
        )
    usage = reply.usage
    receipt = {
        "model": reply.model,
        "input_tokens": usage.prompt_tokens if usage else None,
        "output_tokens": usage.completion_tokens if usage else None,
    }
    if not reply.choices or reply.choices[0].finish_reason != "stop":
        if classify_failure:
            receipt["failure_code"] = "model_incomplete"
        return None, receipt
    try:
        return json.loads(
            reply.choices[0].message.content or "",
            object_pairs_hook=_unique_json_object if reject_duplicate_keys else None,
        ), receipt
    except ValueError:
        if classify_failure:
            receipt["failure_code"] = "model_json_invalid"
        return None, receipt
