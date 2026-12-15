"""Bounded model requests and usage receipts shared by supervisor agents."""

import asyncio
import json
import logging
import os
import re
import ssl
from collections.abc import AsyncGenerator, Awaitable, Callable
from dataclasses import dataclass
from functools import lru_cache
from typing import Any, Literal, Protocol

import httpx
from openai import AsyncOpenAI
from sqlalchemy.exc import DBAPIError, OperationalError
from sqlalchemy.exc import TimeoutError as DatabaseTimeout

from tsz_agent.clients.tsz import TaskError
from tsz_agent.config import Settings
from tsz_agent.schemas import ModelSelection

OUTPUT_LIMIT = 2400
type StudioModel = Literal["deepseek-flash", "deepseek-v4-pro"]
type StudioEffort = Literal["none", "low", "high", "max"]
STUDIO_OUTPUT_LIMIT = 8192
STUDIO_TIMEOUT = 150
logger = logging.getLogger(__name__)
_closing: set[asyncio.Task[None]] = set()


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


ENTRY_ASSISTANT_PROFILE = "deepseek-api-v1"
ENTRY_ASSISTANT_PROFILE_HEADER = "X-TSZ-Entry-Assistant-Profile"
REVIEW_BATCH_HEADER = "X-TSZ-Review-Batch"
ENTRY_ASSISTANT_INPUT_LIMIT = 64 * 1024
ENTRY_ASSISTANT_RESPONSE_LIMIT = 256 * 1024


def _direct_url(settings: Settings) -> httpx.URL | None:
    try:
        url = httpx.URL(settings.supervisor_model_url.rstrip("/") + "/chat/completions")
    except httpx.InvalidURL:
        return None
    if not url.host or url.userinfo or url.query or url.fragment:
        return None
    if url.scheme == "https" or (url.scheme == "http" and url.host in {"127.0.0.1", "::1"}):
        return url
    return None


@lru_cache(maxsize=4)
def _tls_context(cafile: str | None, capath: str | None) -> ssl.SSLContext | bool:
    return ssl.create_default_context(cafile=cafile, capath=capath) if cafile or capath else True


def _verify_tls() -> ssl.SSLContext | bool:
    cafile = os.getenv("SSL_CERT_FILE") or None
    return _tls_context(cafile, None if cafile else os.getenv("SSL_CERT_DIR") or None)


class DirectProviderError(TaskError):
    def __init__(self, code: str, *, not_sent: bool = False):
        super().__init__(code, retryable=False)
        self.not_sent = not_sent


@dataclass
class DirectCall:
    disconnected: Callable[[], bool] | None = None
    may_have_sent: bool = False
    result: tuple[object, dict[str, Any]] | None = None

    async def trace(self, event: str, _: dict[str, Any]) -> None:
        if event == "http11.send_request_headers.started":
            if self.disconnected is not None and self.disconnected():
                raise DirectProviderError("entry_assistant_request_abandoned", not_sent=True)
            self.may_have_sent = True


def retryable_database_error(exc: DBAPIError) -> bool:
    sqlstate = str(getattr(exc.orig, "sqlstate", ""))
    return (
        exc.connection_invalidated
        or sqlstate.startswith("08")
        or (isinstance(exc, OperationalError) and sqlstate in {"40001", "40P01", "55P03", "57014"})
    )


async def persist_receipt[T](operation: Callable[[], Awaitable[T]]) -> T:
    async def bounded() -> T:
        for attempt in range(2):
            try:
                async with asyncio.timeout(5):
                    return await operation()
            except (TimeoutError, DatabaseTimeout, DBAPIError) as exc:
                if isinstance(exc, DBAPIError) and not retryable_database_error(exc):
                    raise
                if attempt == 1:
                    raise TimeoutError from exc
        raise AssertionError("unreachable")

    task = asyncio.create_task(bounded())
    try:
        return await asyncio.shield(task)
    except asyncio.CancelledError:
        # Settlement stays owned until the database answers or the retry expires.
        await asyncio.shield(task)
        raise


def entry_assistant_selection(settings: Settings) -> ModelSelection | None:
    if settings.entry_assistant_model != settings.deepseek_model:
        return None
    return supervisor_selection(settings)


def supervisor_selection(settings: Settings) -> ModelSelection | None:
    if (
        not settings.supervisor_enabled
        or not settings.deepseek_api_key
        or re.fullmatch(r"[A-Za-z0-9._~+/\-]+=*", settings.deepseek_api_key.get_secret_value())
        is None
        or _direct_url(settings) is None
    ):
        return None
    try:
        _verify_tls()
    except (OSError, ValueError):
        return None
    return ModelSelection(source="direct", provider_id="deepseek", model_id=settings.deepseek_model)


def encode_context(context: dict[str, Any]) -> str:
    return json.dumps(context, ensure_ascii=False, separators=(",", ":"))


def entry_assistant_input_size(instruction: str, context: dict[str, Any]) -> int:
    return len(instruction.encode()) + len(encode_context(context).encode())


def _direct_http() -> httpx.AsyncClient:
    return httpx.AsyncClient(
        timeout=30, follow_redirects=False, trust_env=False, http2=False, verify=_verify_tls()
    )


async def complete_entry_assistant(
    settings: Settings,
    instruction: str,
    context: dict[str, Any],
    *,
    selection: ModelSelection,
    classify_failure: bool = False,
    call: DirectCall | None = None,
) -> tuple[object, dict[str, Any]]:
    if selection != entry_assistant_selection(settings):
        raise DirectProviderError("entry_assistant_model_unavailable", not_sent=True)
    return await complete_direct(settings, instruction, context, selection=selection, call=call)


async def complete_direct(
    settings: Settings,
    instruction: str,
    context: dict[str, Any],
    *,
    selection: ModelSelection,
    classify_failure: bool = False,
    call: DirectCall | None = None,
) -> tuple[object, dict[str, Any]]:
    call = call or DirectCall()
    url, key = _direct_url(settings), settings.deepseek_api_key
    if selection != supervisor_selection(settings) or url is None or key is None:
        raise DirectProviderError("entry_assistant_model_unavailable", not_sent=True)
    encoded = encode_context(context)
    if len(instruction.encode()) + len(encoded.encode()) > ENTRY_ASSISTANT_INPUT_LIMIT:
        raise TaskError("entry_assistant_input_limit", retryable=False)
    client = _direct_http()
    response: httpx.Response | None = None
    try:
        try:
            request = client.build_request(
                "POST",
                url,
                headers={
                    "Authorization": f"Bearer {key.get_secret_value()}",
                    "Accept": "application/json",
                    "Accept-Encoding": "identity",
                },
                json={
                    "model": selection.model_id,
                    "messages": [
                        {"role": "system", "content": instruction},
                        {"role": "user", "content": encoded},
                    ],
                    "response_format": {"type": "json_object"},
                    "max_tokens": OUTPUT_LIMIT,
                    "thinking": {"type": "disabled"},
                },
                extensions={"trace": call.trace},
            )
        except (UnicodeError, httpx.InvalidURL) as exc:
            raise DirectProviderError("entry_assistant_not_sent", not_sent=True) from exc
        response = await client.send(request, stream=True)
        response.raise_for_status()
        if response.headers.get("Content-Encoding", "identity").lower() != "identity":
            raise DirectProviderError("entry_assistant_response_encoding")
        # The HTTPX convenience iterators close the response before yielding EOF.
        # Keep the completed result before awaiting connection cleanup.
        data = bytearray()
        if response.is_stream_consumed:
            data.extend(response.content)
        else:
            stream = response.stream
            assert isinstance(stream, httpx.AsyncByteStream)
            async for chunk in stream:
                if len(data) + len(chunk) > ENTRY_ASSISTANT_RESPONSE_LIMIT:
                    raise DirectProviderError("entry_assistant_response_limit")
                data.extend(chunk)
        if len(data) > ENTRY_ASSISTANT_RESPONSE_LIMIT:
            raise DirectProviderError("entry_assistant_response_limit")
        call.result = _direct_result(data, selection.model_id)
    except httpx.HTTPStatusError as exc:
        raise DirectProviderError("entry_assistant_provider_rejected") from exc
    except (httpx.ConnectError, httpx.ConnectTimeout, httpx.PoolTimeout) as exc:
        raise DirectProviderError(
            "entry_assistant_not_sent"
            if not call.may_have_sent
            else "entry_assistant_provider_failure",
            not_sent=not call.may_have_sent,
        ) from exc
    except (httpx.HTTPError, TimeoutError) as exc:
        if call.result is None:
            raise DirectProviderError("entry_assistant_provider_failure") from exc
    finally:
        # Don't make the caller wait for cleanup before it can persist the receipt.
        cleanup = asyncio.create_task(_close_direct(client, response))
        _closing.add(cleanup)
        cleanup.add_done_callback(_closing.discard)
    assert call.result is not None
    return call.result


async def _close_direct(client: httpx.AsyncClient, response: httpx.Response | None) -> None:
    for close in (response.aclose, client.aclose) if response is not None else (client.aclose,):
        try:
            async with asyncio.timeout(1):
                await close()
        except Exception as exc:
            logger.debug("direct_provider_cleanup_failed kind=%s", type(exc).__name__)


def _storable_json(value: object) -> None:
    if isinstance(value, str):
        if "\x00" in value:
            raise ValueError("model_json_invalid")
        value.encode("utf-8")
    elif isinstance(value, list):
        for item in value:
            _storable_json(item)
    elif isinstance(value, dict):
        for key, item in value.items():
            _storable_json(key)
            _storable_json(item)


def _direct_result(data: bytearray, selected_model: str) -> tuple[object, dict[str, Any]]:
    try:
        reply = json.loads(
            data, object_pairs_hook=_unique_json_object, parse_constant=_invalid_constant
        )
    except (ValueError, RecursionError) as exc:
        raise DirectProviderError("entry_assistant_invalid_response") from exc
    if not isinstance(reply, dict):
        raise DirectProviderError("entry_assistant_invalid_response")
    usage = _usage(reply.get("usage"))
    model = reply.get("model")
    if not isinstance(model, str) or not re.fullmatch(r"[A-Za-z0-9._:/-]{1,100}", model):
        model = None
    choices = reply.get("choices")
    choice = choices[0] if isinstance(choices, list) and choices else None
    finish = choice.get("finish_reason") if isinstance(choice, dict) else None
    message = choice.get("message") if isinstance(choice, dict) else None
    content = message.get("content") if isinstance(message, dict) else None
    completed = (
        model is not None
        and finish
        in ("stop", "length", "content_filter", "tool_calls", "insufficient_system_resource")
        and isinstance(content, str)
        and bool(content.strip())
    )
    if usage["input_tokens"] is None and usage["output_tokens"] is None and not completed:
        # An HTTP 200 or an empty usage/choices field cannot prove execution finished.
        raise DirectProviderError("entry_assistant_invalid_response")
    receipt = {
        "model": model,
        "model_identity_basis": "provider_response",
        "completion_observed": completed,
        **usage,
    }
    if model != selected_model:
        return None, {**receipt, "failure_code": "entry_assistant_model_mismatch"}
    if finish != "stop":
        return None, {**receipt, "failure_code": "model_incomplete"}
    try:
        if not isinstance(content, str):
            raise ValueError("model_json_invalid")
        value = json.loads(
            content, object_pairs_hook=_unique_json_object, parse_constant=_invalid_constant
        )
        _storable_json(value)
        return value, receipt
    except (ValueError, RecursionError):
        return None, {**receipt, "failure_code": "model_json_invalid"}


def _usage(data: object) -> dict[str, int | None]:
    usage = data if isinstance(data, dict) else {}
    prompt = _token_count(usage.get("prompt_tokens"))
    output = _token_count(usage.get("completion_tokens"))
    hit = _token_count(usage.get("prompt_cache_hit_tokens"))
    miss = _token_count(usage.get("prompt_cache_miss_tokens"))
    known = hit is not None and miss is not None and prompt == hit + miss
    return {
        "input_tokens": prompt,
        "output_tokens": output,
        "cache_hit_tokens": hit if known else None,
        "cache_miss_tokens": miss if known else None,
    }


def _token_count(value: Any) -> int | None:
    return value if type(value) is int and 0 <= value <= 2**31 - 1 else None


def _invalid_constant(value: str) -> None:
    raise ValueError("invalid JSON constant")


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


async def _stream_events(response: httpx.Response) -> AsyncGenerator[dict[str, Any]]:
    """The direct chat endpoint sends one JSON data line per SSE event."""
    pending = b""
    size = 0
    async for chunk in response.aiter_bytes():
        size += len(chunk)
        if size > 4 * 1024 * 1024:
            raise ValueError("stream_limit")
        lines = (pending + chunk).split(b"\n")
        pending = lines.pop()
        if len(pending) > 512 * 1024:
            raise ValueError("stream_line_limit")
        for line in lines:
            line = line.strip()
            if not line or line.startswith(b":"):
                continue
            if not line.startswith(b"data:"):
                raise ValueError("invalid_event")
            data = line[5:].strip()
            if data == b"[DONE]":
                return
            event = json.loads(
                data.decode(),
                object_pairs_hook=_unique_json_object,
                parse_constant=_invalid_constant,
            )
            if not isinstance(event, dict) or "error" in event:
                raise ValueError("invalid_event")
            yield event
    # A clean HTTP EOF is not evidence that the model completed its answer.
    raise ValueError("missing_terminator")


async def stream_text(
    settings: Settings,
    model: StudioModel,
    instruction: str,
    text: str,
    char_limit: int,
    receipt: dict[str, Any],
    image_urls: list[str],
    *,
    json_mode: bool,
    reasoning_effort: StudioEffort,
) -> AsyncGenerator[str]:
    """Forward only answer text. Keep known usage even if the answer cannot be accepted."""
    url, key = _direct_url(settings), settings.deepseek_api_key
    if (
        url is None
        or key is None
        or supervisor_selection(settings) is None
        or model not in ("deepseek-flash", "deepseek-v4-pro")
        or (image_urls and model != "deepseek-flash")
    ):
        raise DirectProviderError("provider_error", not_sent=True)
    user_content: str | list[dict[str, Any]] = text
    if image_urls:
        user_content = [{"type": "text", "text": text}]
        user_content.extend(
            {"type": "image_url", "image_url": {"url": data_url, "detail": "high"}}
            for data_url in image_urls
        )
    payload: dict[str, Any] = {
        "model": model,
        "messages": [
            {"role": "system", "content": instruction},
            {"role": "user", "content": user_content},
        ],
        "max_tokens": STUDIO_OUTPUT_LIMIT,
        "thinking": {"type": "disabled"},
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if reasoning_effort != "none":
        payload["thinking"] = {"type": "enabled"}
        payload["reasoning_effort"] = reasoning_effort
    if json_mode:
        payload["response_format"] = {"type": "json_object"}
    headers = {
        "Authorization": f"Bearer {key.get_secret_value()}",
        "Content-Type": "application/json",
        "Accept": "text/event-stream",
        "Accept-Encoding": "identity",
    }
    finish = None
    count = 0
    nonblank = False
    invalid = False
    over_budget = False
    request_body = await asyncio.to_thread(lambda: encode_context(payload).encode())
    async with (
        _direct_http() as client,
        client.stream(
            "POST", url, content=request_body, headers=headers, timeout=STUDIO_TIMEOUT
        ) as response,
    ):
        response.raise_for_status()
        if response.headers.get("Content-Encoding", "identity").lower() != "identity":
            raise ValueError("stream_encoding")
        async for event in _stream_events(response):
            if event.get("model") != model:
                invalid = True
                receipt["model"] = None
            else:
                receipt.setdefault("model", model)
            if event.get("usage") is not None:
                usage = _usage(event["usage"])
                if (usage["output_tokens"] or 0) > STUDIO_OUTPUT_LIMIT:
                    over_budget = True
                # A conflicting second receipt must never replace the first observation.
                if any(key in receipt and receipt[key] != value for key, value in usage.items()):
                    invalid = True
                else:
                    receipt.update(usage)
            choices = event.get("choices")
            if choices == [] and event.get("usage") is not None:
                continue
            if not isinstance(choices, list) or len(choices) != 1 or finish is not None:
                raise ValueError("invalid_choices")
            choice = choices[0]
            if not isinstance(choice, dict) or not isinstance(delta := choice.get("delta"), dict):
                raise ValueError("invalid_delta")
            finish = choice.get("finish_reason")
            if delta.get("tool_calls") or delta.get("function_call"):
                invalid = True
            content = delta.get("content")
            if content is not None:
                if not isinstance(content, str):
                    raise ValueError("invalid_content")
                count += len(content)
                nonblank |= bool(content.strip())
                # Drain a rejected response for its final usage event without forwarding more text.
                try:
                    _storable_json(content)
                except ValueError:
                    invalid = True
                if content and not invalid and count <= char_limit:
                    yield content
    if count > char_limit:
        raise DirectProviderError("answer_too_long")
    if finish == "length" or over_budget:
        raise DirectProviderError("output_limit")
    if finish != "stop":
        raise DirectProviderError("model_incomplete")
    if invalid or not nonblank:
        raise DirectProviderError("invalid_output")
