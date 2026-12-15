"""Local, request-scoped accounting and extractive history compression for Studio."""

import gzip
import re
from dataclasses import dataclass, field
from functools import cache
from hashlib import sha256
from importlib.resources import files
from typing import Annotated, Any

from pydantic import Field
from tokenizers import Tokenizer

from tsz_agent.clients.tsz import TaskError

from . import gateway
from .lexicon import Strict

WINDOW = 1_048_576
COMPRESS_AT = (9 * WINDOW + 9) // 10
TARGET = 3 * WINDOW // 4
IMAGE_ALLOWANCE = 1024
TOKENIZER_SHA256 = "c90dfa01249db1be4245780a052ede752e1361c612ac6d08e2bdada7d599476b"
# Prefer a word-to-punctuation boundary from the official pre-tokenizer. Bound even
# single, unbroken inputs, which can otherwise allocate millions of encoding objects.
_BOUNDARY = re.compile(r'(?<=[^\W_])(?=[" ,\n])')
_REVISION = re.compile(
    r"改为|改成|更正|纠正|取消|改用|改回|最终|决定|\b(?:instead|correction|decided)\b", re.I
)
_HIGHLIGHT = re.compile(
    r"确认|确定|必须|禁止|不要|保留|要求|结论|待核|\b(?:must|never|require|agreed)\b",
    re.I,
)
_SENTENCE = re.compile(r"[^。！？!?\n；;]+[。！？!?\n；;]?")


type Count = Annotated[int, Field(ge=0)]


class StudioEstimate(Strict):
    input_tokens: Count
    sent_tokens: Count
    compressed: bool
    window_tokens: Count
    output_tokens: Count
    history_messages: Count
    recent_messages: Count
    excerpt_messages: Count
    fixed_tokens: Count = Field(description="Input with empty history, including image allowance.")
    image_tokens: Count = Field(description="Image allowance already included in fixed_tokens.")


@dataclass(frozen=True)
class PackedContext:
    text: str = field(repr=False)
    input_tokens: int
    sent_tokens: int
    details: StudioEstimate | None = None

    def event(self) -> dict[str, Any]:
        return {
            "type": "context",
            "input_tokens": self.input_tokens,
            "sent_tokens": self.sent_tokens,
            "compressed": self.sent_tokens < self.input_tokens,
        }


@cache
def _tokenizer() -> Tokenizer:
    data = gzip.decompress(
        files("tsz_agent.supervisor").joinpath("deepseek_flash/tokenizer.json.gz").read_bytes()
    )
    if sha256(data).hexdigest() != TOKENIZER_SHA256:
        raise RuntimeError("studio_tokenizer_checksum")
    return Tokenizer.from_buffer(data)


def _costs(values: list[str]) -> list[int]:
    """Count bounded batches without keeping offsets, token IDs or user data between requests."""
    tokenizer = _tokenizer()
    totals: dict[str, int] = dict.fromkeys(values, 0)
    batch: list[str] = []
    owners: list[str] = []
    pending = 0

    def flush() -> None:
        # This native batch method releases the Python GIL, unlike single encode().
        encoded = tokenizer.encode_batch_fast(batch, add_special_tokens=False)
        for owner, item in zip(owners, encoded, strict=True):
            totals[owner] += len(item)
        batch.clear()
        owners.clear()

    for value in totals:
        start = 0
        while start < len(value):
            end = min(len(value), start + 32_768)
            if end < len(value):
                boundary = _BOUNDARY.search(value, start + 24_576, end)
                if boundary:
                    end = boundary.start()
            batch.append(value[start:end])
            owners.append(value)
            pending += end - start
            start = end
            if pending >= 128 * 1024 or len(batch) == 512:
                flush()
                pending = 0
    if batch:
        flush()
    return [totals[value] for value in values]


def estimate(instruction: str, text: str, images: int, json_mode: bool) -> int:
    # Official V4.1 two-message chat framing, thinking disabled. Images are never
    # tokenized as base64. Charge the documented high-detail upper bound per image.
    if json_mode:
        instruction += '\n\n## Response Format:\n\nYou MUST strictly adhere to the following schema to reply:\n{"type": "json_object"}'
    packed = (
        "<｜begin▁of▁sentence｜><｜System｜>"
        + instruction
        + "<｜User｜>"
        + text
        + "\n\n<｜deepseek_image｜>" * images
        + "<｜Assistant｜></think>"
    )
    return _costs([packed])[0] + images * IMAGE_ALLOWANCE


def _excerpt(text: str) -> tuple[int, str]:
    """Keep subject, a decision/correction (even in mid-message), and the conclusion."""
    revision = None
    for match in _REVISION.finditer(text):
        revision = match
    hit = revision or _HIGHLIGHT.search(text)
    priority = 2 if revision else int(hit is not None)
    if len(text) <= 200:
        return priority, text
    parts = [text[:56].strip()]
    if hit:
        start = max(0, hit.start() - 20)
        end = hit.end() + 88
        for sentence in _SENTENCE.finditer(text, max(0, hit.start() - 100), hit.end() + 100):
            if sentence.start() <= hit.start() < sentence.end():
                start = max(start, sentence.start())
                end = min(end, sentence.end())
                break
        if end > 56 and start < len(text) - 48:
            parts.append(text[start:end].strip())
    parts.append(text[-48:].strip())
    return priority, " … ".join(dict.fromkeys(part for part in parts if part))


def _extract(messages: list[dict[str, str]], budget: int) -> list[dict[str, str]]:
    # Repeated answers should not displace unique decisions. Prioritize explicit
    # constraints and user statements, then restore their original chronological order.
    unique: dict[tuple[str, str], int] = {}
    for message in messages:
        priority, snippet = _excerpt(message["content"])
        if snippet:
            unique[(message["role"], snippet)] = priority
    rows = [{"role": role, "content": snippet} for role, snippet in unique]
    costs = _costs([gateway.encode_context(row) for row in rows])
    priorities = list(unique.values())
    ranked = sorted(
        range(len(rows)),
        key=lambda i: (priorities[i], rows[i]["role"] == "user", i),
        reverse=True,
    )
    chosen = []
    for i in ranked:
        if costs[i] + 1 <= budget:
            chosen.append(i)
            budget -= costs[i] + 1
    return [rows[i] for i in sorted(chosen)]


def pack(
    instruction: str,
    context: dict[str, Any],
    images: int,
    json_mode: bool,
    *,
    details: bool = False,
    model: gateway.StudioModel = "deepseek-flash",
    reasoning_effort: gateway.StudioEffort = "none",
) -> PackedContext:
    text = gateway.encode_context(context)
    # Offsets relative to non-thinking Flash. Both thinking markers cost one
    # token. Pro omits the system marker. See deepseek_flash/README.md.
    if model == "deepseek-v4-pro":
        overhead = (79 if reasoning_effort == "max" else 0) - 1
    else:
        overhead = 0 if reasoning_effort == "none" else 25

    def measure(content: str) -> int:
        return estimate(instruction, content, images, json_mode) + overhead

    original = measure(text)
    # A normal uncompressed dispatch needs no separate fixed-input tokenization.
    if original < COMPRESS_AT and not details:
        return PackedContext(text, original, original)

    history: list[dict[str, str]] = context["history"]
    fixed = measure(gateway.encode_context({**context, "history": []})) if history else original

    def packed(content: str, sent: int, recent_count: int, excerpt_count: int) -> PackedContext:
        report = StudioEstimate(
            input_tokens=original,
            sent_tokens=sent,
            compressed=sent < original,
            window_tokens=WINDOW,
            output_tokens=gateway.STUDIO_OUTPUT_LIMIT,
            history_messages=len(history),
            recent_messages=recent_count,
            excerpt_messages=excerpt_count,
            fixed_tokens=fixed,
            image_tokens=images * IMAGE_ALLOWANCE,
        )
        return PackedContext(content, original, sent, report)

    if original < COMPRESS_AT:
        return packed(text, original, len(history), 0)

    # Never summarize the independent editing requirements, current task, rules,
    # sources, image names or explicit continuation. Keep the last exchange verbatim.
    if len(history) <= 2 or fixed >= TARGET:
        raise TaskError("context_limit")
    costs = _costs([gateway.encode_context(row) for row in history])
    recent = 0
    cutoff = len(history)
    for i in reversed(range(len(history))):
        next_size = recent + costs[i] + 1
        if len(history) - cutoff >= 2 and next_size > (TARGET - fixed) * 9 // 10:
            break
        recent = next_size
        cutoff = i
    excerpts = _extract(history[:cutoff], TARGET - fixed - recent - 128)
    if not excerpts:
        raise TaskError("context_limit")
    # Keep both history blocks together, ahead of the word-specific suffix.
    projected: dict[str, Any] = {}
    for key, value in context.items():
        if key == "history":
            projected["earlier_excerpts"] = excerpts
            value = history[cutoff:]
        projected[key] = value
    sent_text = gateway.encode_context(projected)
    sent = measure(sent_text)
    if sent > min(TARGET, WINDOW - gateway.STUDIO_OUTPUT_LIMIT):
        raise TaskError("context_limit")
    return packed(sent_text, sent, len(history) - cutoff, len(excerpts))
