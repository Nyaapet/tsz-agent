"""Shared candidate provenance, per-dispatch billing and short-lived answer replay."""

import asyncio
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Annotated, Any, Literal, Self
from uuid import UUID

from pydantic import Field, StringConstraints, model_validator
from sqlalchemy.exc import SQLAlchemyError

from tsz_agent.clients.tsz import TaskError
from tsz_agent.config import Settings
from tsz_agent.storage import Conflict, Store, digest

from . import candidates, gateway, lexicon, runtime
from .direct import PaidCalls

Text = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=2000)]
Revision = Annotated[int, Field(strict=True, ge=0)]
SourceIndices = Annotated[list[Annotated[int, Field(strict=True, ge=0)]], Field(max_length=16)]


class FormMessage(lexicon.Strict):
    # Preserve the existing OpenAPI component for both assistants.
    role: Literal["user", "assistant"]
    content: Text


class CandidateQuestion(lexicon.Strict):
    request_id: UUID
    source_run_id: UUID
    generation: lexicon.Input
    candidate_revision: Revision
    question: Text
    history: list[FormMessage] = Field(max_length=6)

    @model_validator(mode="after")
    def validate_ids(self) -> Self:
        if not self.request_id.int or not self.source_run_id.int:
            raise ValueError("invalid request or source")
        return self


class CandidateReply(lexicon.Strict):
    result_type: Literal["answer", "proposal", "clarification", "insufficient_evidence"]
    answer: Text

    def cited_sources(
        self, sources: list[lexicon.Material], indices: list[int], *, has_changes: bool
    ) -> list[lexicon.Material]:
        if (
            has_changes != (self.result_type == "proposal")
            or len(set(indices)) != len(indices)
            or any(index >= len(sources) for index in indices)
        ):
            raise ValueError("invalid reply")
        return [sources[i] for i in indices]


@dataclass
class CandidateAssistant[Question: CandidateQuestion, Result]:
    section: Literal["form_assistant", "example_assistant"]
    instruction: str
    target_context: Callable[[Question, lexicon.Proposals], dict[str, Any]]
    validate_reply: Callable[[object, Question, list[lexicon.Material]], Result]
    json_retries: int = 0
    replies: dict[str, Result] = field(default_factory=dict, init=False)

    async def _context_for(
        self, store: Store, settings: Settings, body: Question
    ) -> tuple[dict[str, Any], list[lexicon.Material]]:
        async with store.sessions() as db:
            candidate = await candidates.current(db, settings, body.generation, mode="shared")
        if candidate is None or candidate.source_run_id != body.source_run_id:
            raise Conflict("candidate_stale")
        sources = [
            source
            for source in candidate.result.sources
            if source.status == "found" and source.excerpt.strip()
        ]
        return {
            "headword": body.generation.scope.headword,
            **self.target_context(body, candidate.result.proposals),
            "sources": [source.model_dump() for source in sources],
            "question": body.question,
            "history": [message.model_dump() for message in body.history],
        }, sources

    def remember(self, key: str, result: Result) -> None:
        # Only hold reply contents briefly. The durable run prevents dispatch after eviction.
        if len(self.replies) >= 256:
            self.replies.pop(next(iter(self.replies)))
        self.replies[key] = result
        asyncio.get_running_loop().call_later(300, self.replies.pop, key, None)

    async def ask(
        self,
        store: Store,
        settings: Settings,
        body: Question,
        disconnected: Callable[[], bool],
    ) -> Result:
        model = gateway.supervisor_selection(settings)
        if model is None:
            raise TaskError("generation_unavailable", retryable=True)
        context, sources = await self._context_for(store, settings, body)
        fingerprint = digest(
            {
                "request": body.model_dump(mode="json"),
                "model": model.usage_model(),
                "endpoint": settings.supervisor_model_url,
            }
        )
        initial = runtime.Execution[str](
            run_id=body.request_id,
            done=False,
            steps=[runtime.Step[str](section=self.section, state="pending")],
        )
        snapshot, section, _ = await runtime.claim(
            store,
            body.generation.scope.actor_id,
            fingerprint,
            runtime.ENTRY_ASSISTANT_VERSION + self.section.replace("_", "-") + "-v1",
            initial,
            {"model": model.usage_model(), "max_tokens": gateway.OUTPUT_LIMIT},
            run_limit=settings.supervisor_run_limit,
        )
        view = runtime.Execution[str].model_validate(snapshot)
        step = view.steps[0]
        if section is None:
            if step.state == "running":
                raise Conflict("request_in_progress")
            if step.state == "failed":
                raise TaskError(step.error, retryable=True)
            if fingerprint not in self.replies:
                raise Conflict("request_expired")
            return self.replies[fingerprint]

        timeout = asyncio.timeout(20)
        calls = PaidCalls(
            store, body.request_id, section, model, timeout, disconnected, candidate_assistant=True
        )
        receipt: dict[str, Any] = {}
        result = None
        try:
            async with timeout:
                raw, receipt = await calls(settings, self.instruction, context)
                # Only a completed, unparseable reply warrants another paid call.
                # Keep the same claim and deadline, and never echo malformed output.
                for _ in range(self.json_retries):
                    if (
                        receipt.get("failure_code") != "model_json_invalid"
                        or not receipt.get("completion_observed")
                        or calls.interrupted is not None
                        or timeout.expired()
                    ):
                        break
                    if disconnected():
                        raise TaskError("entry_assistant_request_abandoned", retryable=False)
                    await self._context_for(store, settings, body)
                    instruction = self.instruction + (
                        "\n上次回复的 JSON 格式不合法。请重新作答，只输出一个符合上述结构的 JSON 对象。"
                        "正确转义字符串内的双引号、反斜杠和换行，不要使用代码围栏。"
                    )
                    raw, receipt = await calls(settings, instruction, context)
                result = self.validate_reply(raw, body, sources)
                step.state = "completed"
        except SQLAlchemyError:
            if not receipt:
                raise
            # A failed retry check or reservation must not discard earlier usage.
            step.state, step.error = "failed", "database_unavailable"
        except Conflict:
            # Settle the previous response even if the candidate disappeared before retry.
            step.state, step.error = "failed", "candidate_stale"
        except ValueError:
            step.state, step.error = "failed", "invalid_output"
        except TaskError as exc:
            step.state, step.error = "failed", exc.code
        except (TimeoutError, asyncio.CancelledError) as exc:
            if isinstance(exc, asyncio.CancelledError):
                calls.interrupted = exc
            step.state, step.error = (
                "failed",
                "result_unknown" if calls.unknown_call else "provider_error",
            )

        try:
            finished = await gateway.persist_receipt(
                lambda: runtime.finish_direct(store, view, step, receipt, calls.direct_calls)
            )
        except TimeoutError as exc:
            raise TaskError("result_unknown", retryable=True) from exc
        if calls.interrupted is not None:
            raise calls.interrupted
        final = runtime.Execution[str].model_validate(finished).steps[0]
        if final.error == "candidate_stale":
            raise Conflict(final.error)
        if final.state != "completed" or result is None:
            raise TaskError(final.error or "result_unknown", retryable=True)
        # A refresh by another editor can replace the shared candidate during inference.
        await self._context_for(store, settings, body)
        self.remember(fingerprint, result)
        return result
