"""Domain-independent supervisor claims, recovery and per-agent receipts."""

import asyncio
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime, timedelta
from typing import Any, Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict
from sqlalchemy import DateTime, Index, String, func, select, text
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import Mapped, mapped_column

from tsz_agent.schemas import ModelCallMetrics
from tsz_agent.storage import (
    Base,
    Conflict,
    ModelCall,
    Store,
    new_service_call,
    settle_service_call_in,
    settle_unsent_call_in,
)

ENTRY_ASSISTANT_VERSION = "entry-assistant:"
STUDIO_VERSION = ENTRY_ASSISTANT_VERSION + "studio-v1"
STUDIO_TEXT_LIMIT = 16 * 1024 * 1024
DIRECT_INPUT_BUDGET = 512 * 1024
_PENDING_DIRECT_FINALIZATION = text("receipts ? '_direct_finalization'")


class AdmissionLimit(Exception):
    pass


class Step[K: str](BaseModel):
    model_config = ConfigDict(extra="forbid")
    section: K
    state: Literal["pending", "running", "completed", "failed"]
    error: str = ""


class Execution[K: str](BaseModel):
    model_config = ConfigDict(extra="forbid")
    run_id: UUID
    done: bool
    steps: list[Step[K]]

    def stored_view(self) -> dict[str, Any]:
        return self.model_dump(mode="json")


class SupervisorRun(Base):
    __tablename__ = "agent_supervisor_runs"
    __table_args__ = (
        Index(
            "ix_agent_supervisor_runs_direct_pending",
            "id",
            postgresql_where=_PENDING_DIRECT_FINALIZATION,
        ),
    )
    id: Mapped[UUID] = mapped_column(primary_key=True)
    actor: Mapped[UUID] = mapped_column(index=True)
    fingerprint: Mapped[str] = mapped_column(String(64))
    version: Mapped[str] = mapped_column(String(60))
    created: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    deadline: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    view: Mapped[dict[str, Any]] = mapped_column(JSONB)
    receipts: Mapped[dict[str, Any]] = mapped_column(JSONB)


def stop_after_failure[K: str](run: SupervisorRun, view: Execution[K]) -> None:
    if run.version.startswith(ENTRY_ASSISTANT_VERSION) and any(
        step.state == "failed" for step in view.steps
    ):
        for step in view.steps:
            if step.state == "pending":
                step.state, step.error = "failed", "earlier_step_failed"


async def claim[K: str](
    store: Store,
    actor: UUID,
    fingerprint: str,
    version: str,
    initial: Execution[K],
    reservation: dict[str, Any],
    *,
    run_limit: int,
    lease_seconds: int = 60,
    reuse: Callable[[AsyncSession], Awaitable[tuple[Execution[K], dict[str, Any]] | None]]
    | None = None,
    restore_completed: Callable[[dict[str, Any], dict[str, Any]], None] | None = None,
) -> tuple[dict[str, Any], K | None, str | None]:
    async with store.sessions.begin() as db:
        # Serialize admission per editor, including concurrent first requests.
        await db.execute(text("SELECT pg_advisory_xact_lock(:key)"), {"key": actor.int % (2**63)})
        run = await db.get(SupervisorRun, initial.run_id, with_for_update=True)
        now = datetime.now(UTC)
        if run is None:
            entry_assistant = SupervisorRun.version.startswith(ENTRY_ASSISTANT_VERSION)
            recent = await db.scalar(
                select(func.count())
                .select_from(SupervisorRun)
                .where(
                    SupervisorRun.actor == actor,
                    entry_assistant
                    if version.startswith(ENTRY_ASSISTANT_VERSION)
                    else ~entry_assistant,
                    SupervisorRun.created > now - timedelta(minutes=10),
                )
            )
            if (recent or 0) >= run_limit:
                raise AdmissionLimit
            reused = await reuse(db) if reuse is not None else None
            view, receipts = reused if reused is not None else (initial, {})
            run = SupervisorRun(
                id=initial.run_id,
                actor=actor,
                fingerprint=fingerprint,
                version=version,
                view=view.stored_view(),
                receipts=receipts,
                deadline=None,
            )
            db.add(run)
        elif run.fingerprint != fingerprint or run.version != version:
            raise Conflict("run_scope_changed")
        await reconcile_direct_run(db, run)
        view = type(initial).model_validate(run.view)
        for step in view.steps:
            if step.state == "running":
                if run.deadline and run.deadline > now:
                    return view.model_dump(mode="json"), None, None
                step.state, step.error = "failed", "result_unknown"
        stop_after_failure(run, view)
        pending = next((s for s in view.steps if s.state == "pending"), None)
        if pending is None:
            view.done = True
            run.view = view.stored_view()
            snapshot = view.model_dump(mode="json")
            if restore_completed is not None:
                restore_completed(snapshot, run.receipts)
            return snapshot, None, None
        section = pending.section
        pending.state = "running"
        run.deadline = now + timedelta(seconds=lease_seconds)
        run.view = view.stored_view()
        retry_reason = run.receipts.get(section, {}).get("retry_reason")
        run.receipts = {
            **run.receipts,
            section: {
                **reservation,
                **({"retry_reason": retry_reason} if retry_reason is not None else {}),
                "state": "reserved",
            },
        }
    return (
        view.model_dump(mode="json"),
        section,
        retry_reason if isinstance(retry_reason, str) else None,
    )


def _available_budget(budget: dict[str, int], *, studio: bool = False) -> bool:
    # Studio checks the request's text bytes before packing. Leave room for its
    # server-owned system prompt and message headers without changing other runs.
    input_budget = STUDIO_TEXT_LIMIT + 64 * 1024 if studio else DIRECT_INPUT_BUDGET
    return (
        budget["requests"] <= 16
        and budget["input_bytes"] <= input_budget
        and budget["max_output_tokens"] <= 38_400
    )


def _add_budget(
    previous: dict[str, int], requests: int, input_bytes: int, output: int
) -> dict[str, int]:
    return {
        "requests": previous.get("requests", 0) + requests,
        "input_bytes": previous.get("input_bytes", 0) + input_bytes,
        "max_output_tokens": previous.get("max_output_tokens", 0) + output,
    }


async def fits_paid_batches(
    store: Store, run_id: UUID, sizes: list[int], max_output_tokens: int
) -> bool:
    async with store.sessions() as db:
        run = await db.get(SupervisorRun, run_id)
        return run is not None and _available_budget(
            _add_budget(
                run.receipts.get("_direct_budget", {}),
                len(sizes),
                sum(sizes),
                len(sizes) * max_output_tokens,
            )
        )


async def reserve_paid_call(
    store: Store,
    run_id: UUID,
    section: str,
    input_bytes: int,
    max_output_tokens: int,
    model: str,
    *,
    call_id: UUID | None = None,
) -> UUID | None:
    async with store.sessions.begin() as db:
        run = await db.get(SupervisorRun, run_id, with_for_update=True)
        if (
            run is None
            or not run.version.startswith(ENTRY_ASSISTANT_VERSION)
            or run.deadline is None
            or run.deadline <= datetime.now(UTC)
            or not any(
                step["section"] == section and step["state"] == "running"
                for step in run.view["steps"]
            )
        ):
            return None
        budget = _add_budget(
            run.receipts.get("_direct_budget", {}), 1, input_bytes, max_output_tokens
        )
        if not _available_budget(budget, studio=run.version == STUDIO_VERSION):
            return None
        call = new_service_call("assistant", model, max_output_tokens)
        if call_id is not None:
            call.id = call_id
        db.add(call)
        run.receipts = {
            **run.receipts,
            "_direct_budget": budget,
            "_direct_call_ids": [*run.receipts.get("_direct_call_ids", []), str(call.id)],
        }
        return call.id


async def _apply_direct_finish(
    db: AsyncSession, run: SupervisorRun, finalization: dict[str, Any]
) -> None:
    active = run.receipts.copy()
    for call_id, receipt in finalization["calls"].items():
        if call_id not in active.get("_direct_call_ids", []):
            continue  # The reservation did not commit.
        if receipt is None:
            await settle_unsent_call_in(db, UUID(call_id), "assistant")
            continue
        call = await db.get(ModelCall, UUID(call_id), with_for_update=True)
        if call is not None and call.metrics is not None:
            continue  # A commit may have succeeded before the caller received its acknowledgement.
        input_tokens, output_tokens = receipt.get("input_tokens"), receipt.get("output_tokens")
        reported_model = receipt.get("model")
        await settle_service_call_in(
            db,
            UUID(call_id),
            input_tokens,
            output_tokens,
            ModelCallMetrics(
                phase="assistant",
                outcome="response",
                duration_ms=receipt["duration_ms"],
                cache_hit_tokens=receipt.get("cache_hit_tokens"),
                cache_miss_tokens=receipt.get("cache_miss_tokens"),
            ),
            reported_model=reported_model,
            verify_model=True,
        )
        if (input_tokens is None) != (output_tokens is None):
            active["_direct_partial_usage"] = {
                **active.get("_direct_partial_usage", {}),
                call_id: {"input_tokens": input_tokens, "output_tokens": output_tokens},
            }
        if reported_model is not None:
            active["_direct_reported_models"] = {
                **active.get("_direct_reported_models", {}),
                call_id: reported_model,
            }
    if "view" in finalization:
        section = finalization["section"]
        active[section] = {
            **active[section],
            **finalization["receipt"],
            "state": finalization["state"],
        }
        run.view, run.deadline = finalization["view"], None
    active.pop("_direct_finalization", None)
    run.receipts = active


async def reconcile_direct_run(db: AsyncSession, run: SupervisorRun) -> None:
    """Finish only this journal entry. The caller must hold the run's row lock."""
    if (finalization := run.receipts.get("_direct_finalization")) is not None:
        await _apply_direct_finish(db, run, finalization)


async def reconcile_direct_finalizations(store: Store) -> None:
    """Apply durable outcomes even if the caller cannot replay the original draft."""
    try:
        async with asyncio.timeout(2):
            for _ in range(16):
                async with store.sessions.begin() as db:
                    run = await db.scalar(
                        select(SupervisorRun)
                        .where(_PENDING_DIRECT_FINALIZATION)
                        .order_by(SupervisorRun.id)
                        .limit(1)
                        .with_for_update(skip_locked=True)
                    )
                    if run is None:
                        break
                    await reconcile_direct_run(db, run)
    except TimeoutError:
        # A later ledger read can finish this same journal entry.
        return


async def finish_direct[K: str](
    store: Store,
    view: Execution[K],
    pending: Step[K],
    receipt: dict[str, Any],
    calls: dict[str, dict[str, Any] | None],
) -> dict[str, Any]:
    async with store.sessions.begin() as db:
        run = await db.get(SupervisorRun, view.run_id, with_for_update=True)
        assert run is not None
        current = type(view).model_validate(run.view)
        running = any(s.section == pending.section and s.state == "running" for s in current.steps)
        existing = run.receipts.get("_direct_finalization")
        if running:
            stop_after_failure(run, view)
            view.done = all(s.state in {"completed", "failed"} for s in view.steps)
            outcome = {
                "section": pending.section,
                "state": pending.state,
                "view": view.stored_view(),
                "receipt": receipt,
                "calls": calls,
            }
            if existing is not None and outcome != existing:
                raise Conflict("direct_settlement_changed")
        else:
            if not calls:
                return current.model_dump(mode="json")
            # Expiry can finalize the view first, but cannot erase this call's evidence.
            outcome = {"calls": calls}
            if existing is not None and existing != outcome:
                await _apply_direct_finish(db, run, existing)
                existing = None
        if existing is None:
            run.receipts = {**run.receipts, "_direct_finalization": outcome}
    async with store.sessions.begin() as db:
        run = await db.get(SupervisorRun, view.run_id, with_for_update=True)
        assert run is not None
        if (
            existing := run.receipts.get("_direct_finalization")
        ) is not None and existing == outcome:
            await _apply_direct_finish(db, run, existing)
            if running:
                return view.model_dump(mode="json")
        return type(view).model_validate(run.view).model_dump(mode="json")


async def finish[K: str](
    store: Store,
    view: Execution[K],
    pending: Step[K],
    receipt: dict[str, Any],
    *,
    remember: Callable[[AsyncSession, SupervisorRun], Awaitable[None]] | None = None,
    retry_reason: str | None = None,
) -> dict[str, Any]:
    async with store.sessions.begin() as db:
        run = await db.get(SupervisorRun, view.run_id, with_for_update=True)
        assert run is not None
        current = type(view).model_validate(run.view)
        if not any(s.section == pending.section and s.state == "running" for s in current.steps):
            return current.model_dump(mode="json")
        previous = run.receipts[pending.section]
        if (
            pending.state == "failed"
            and retry_reason is not None
            and "retry_reason" not in previous
        ):
            # Schedule a fresh advance, with its own time budget, in the same run.
            pending.state, pending.error = "pending", ""
            receipt = {**receipt, "retry_reason": retry_reason}
        run.receipts = {
            **run.receipts,
            pending.section: {**previous, **receipt, "state": pending.state},
        }
        stop_after_failure(run, view)
        view.done = all(s.state in {"completed", "failed"} for s in view.steps)
        run.view = view.stored_view()
        if (
            remember is not None
            and pending.state == "completed"
            and run.deadline is not None
            and run.deadline > datetime.now(UTC)
        ):
            await remember(db, run)
        run.deadline = None
    return view.model_dump(mode="json")
