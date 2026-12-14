"""Reserve a bounded supervisor call and collect its evidence for durable settlement."""

import asyncio
from collections.abc import Callable
from dataclasses import dataclass, field
from time import perf_counter
from typing import Any
from uuid import UUID, uuid4

from openai import APIError
from sqlalchemy.exc import DBAPIError

from tsz_agent.clients.tsz import TaskError
from tsz_agent.config import Settings
from tsz_agent.schemas import ModelSelection
from tsz_agent.storage import Store

from . import gateway, runtime


@dataclass
class PaidCalls:
    store: Store
    run_id: UUID
    section: str
    entry_model: ModelSelection
    generation_timeout: asyncio.Timeout
    disconnected: Callable[[], bool] | None
    candidate_assistant: bool = False
    direct_calls: dict[str, dict[str, Any] | None] = field(default_factory=dict)
    unknown_call: bool = False
    interrupted: asyncio.CancelledError | None = None

    async def __call__(
        self,
        settings: Settings,
        instruction: str,
        context: dict[str, Any],
        *,
        classify_failure: bool = False,
        reject_duplicate_keys: bool = False,
    ) -> tuple[object, dict[str, Any]]:
        if self.generation_timeout.expired() or self.interrupted is not None:
            raise TimeoutError
        size = gateway.entry_assistant_input_size(instruction, context)
        if size > gateway.ENTRY_ASSISTANT_INPUT_LIMIT:
            raise TaskError("entry_assistant_input_limit", retryable=False)
        call_id = uuid4()
        call_key = str(call_id)
        # Retain the identity even if the reservation commits during cancellation.
        self.direct_calls[call_key] = None
        try:
            reserved = await runtime.reserve_paid_call(
                self.store,
                self.run_id,
                self.section,
                size,
                gateway.OUTPUT_LIMIT,
                self.entry_model.usage_model(),
                call_id=call_id,
            )
        except DBAPIError as exc:
            if not gateway.retryable_database_error(exc):
                raise
            raise TaskError("entry_assistant_reservation_unconfirmed", retryable=False) from exc
        if reserved is None:
            self.direct_calls.pop(call_key)
            raise TaskError("entry_assistant_budget_exhausted", retryable=False)
        if self.disconnected is not None and self.disconnected():
            raise TaskError("entry_assistant_request_abandoned", retryable=False)
        transport = gateway.DirectCall(self.disconnected)
        complete = (
            gateway.complete_direct
            if self.candidate_assistant
            else gateway.complete_entry_assistant
        )
        started = perf_counter()
        try:
            value, usage = await complete(
                settings,
                instruction,
                context,
                selection=self.entry_model,
                classify_failure=classify_failure,
                call=transport,
            )
        except gateway.DirectProviderError as exc:
            if exc.not_sent:
                raise
            self.direct_calls.pop(call_key)
            raise TaskError("result_unknown", retryable=False) from exc
        except asyncio.CancelledError as exc:
            if not self.generation_timeout.expired():
                self.interrupted = exc
            if transport.result is None:
                if transport.may_have_sent:
                    self.unknown_call = True
                    self.direct_calls.pop(call_key)
                raise
            value, usage = transport.result
        except (TaskError, TimeoutError, APIError):
            # A failed provider abstraction may have executed without returning a receipt.
            self.direct_calls.pop(call_key)
            raise
        self.direct_calls[call_key] = {
            **usage,
            "duration_ms": (perf_counter() - started) * 1000,
        }
        return value, usage
