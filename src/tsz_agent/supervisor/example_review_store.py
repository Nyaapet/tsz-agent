"""Transactional per-item claims and settlements for example review v2."""

import asyncio
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from typing import Any, Literal
from uuid import UUID

from sqlalchemy import CheckConstraint, DateTime, Index, String, Text, or_, select, text
from sqlalchemy.dialects.postgresql import JSONB, insert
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

State = Literal[
    "not_sent", "dispatching", "unknown", "failed_unbilled", "failed_observed", "succeeded"
]


_PENDING_SETTLEMENT = text(
    "attempts @? '$[*] ? (exists(@.settlement) && !(exists(@.receipt)))'::jsonpath"
)


class ReviewBatch(Base):
    __tablename__ = "agent_example_review_batches"
    __table_args__ = (
        CheckConstraint("scope_key = coalesce(test_run, '')"),
        Index(
            "ix_agent_example_review_batches_pending",
            "scope_key",
            "key",
            postgresql_where=_PENDING_SETTLEMENT,
        ),
    )
    scope_key: Mapped[str] = mapped_column(Text, primary_key=True, server_default="")
    key: Mapped[str] = mapped_column(String(64), primary_key=True)
    fingerprint: Mapped[str] = mapped_column(String(64))
    test_run: Mapped[str | None] = mapped_column(Text, index=True)
    attempts: Mapped[list[dict[str, Any]]] = mapped_column(JSONB)
    item_keys: Mapped[list[str]] = mapped_column(JSONB)


class ReviewItem(Base):
    __tablename__ = "agent_example_review_items"
    __table_args__ = (
        CheckConstraint("scope_key = coalesce(test_run, '')"),
        CheckConstraint(
            "state IN ('not_sent','dispatching','unknown','failed_unbilled','failed_observed','succeeded')"
        ),
    )
    scope_key: Mapped[str] = mapped_column(Text, primary_key=True, server_default="")
    key: Mapped[str] = mapped_column(String(64), primary_key=True)
    fingerprint: Mapped[str] = mapped_column(String(64))
    test_run: Mapped[str | None] = mapped_column(Text, index=True)
    state: Mapped[State] = mapped_column(String(24))
    attempt_id: Mapped[UUID | None]
    recovered_from: Mapped[UUID | None]
    deadline: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    reason: Mapped[str | None] = mapped_column(Text)
    verdict: Mapped[str | None] = mapped_column(String(16))
    reported_model: Mapped[str | None] = mapped_column(String(100))


async def _items(db: AsyncSession, keys: list[str], test_run: str | None) -> list[ReviewItem]:
    return list(
        await db.scalars(
            select(ReviewItem)
            .where(ReviewItem.scope_key == (test_run or ""), ReviewItem.key.in_(keys))
            .order_by(ReviewItem.key)
            .with_for_update()
        )
    )


def _not_sent(row: ReviewItem) -> UUID:
    assert row.attempt_id is not None
    row.state, row.reason, row.deadline = "not_sent", "example_review_not_sent", None
    return row.attempt_id


async def _settle_unsent(db: AsyncSession, attempts: set[UUID]) -> None:
    # A single attempt may own several disjoint rows in concurrent regroupings.
    for attempt in sorted(attempts):
        await settle_unsent_call_in(db, attempt, "review")


async def reconcile_expired_unsent(store: Store) -> None:
    """Materialize proven zeros before reporting service costs, without dispatching or recovering."""
    try:
        async with asyncio.timeout(2):
            async with store.sessions.begin() as db:
                expired = list(
                    await db.scalars(
                        select(ReviewItem)
                        .where(
                            ReviewItem.state == "not_sent",
                            ReviewItem.attempt_id.is_not(None),
                            ReviewItem.deadline <= datetime.now(UTC),
                        )
                        .order_by(ReviewItem.scope_key, ReviewItem.key)
                        .limit(256)
                        .with_for_update(skip_locked=True)
                    )
                )
                if expired:
                    unlocked = set(
                        await db.scalars(
                            select(ModelCall.id)
                            .where(ModelCall.id.in_({row.attempt_id for row in expired}))
                            .order_by(ModelCall.id)
                            .with_for_update(skip_locked=True)
                        )
                    )
                    await _settle_unsent(
                        db, {_not_sent(row) for row in expired if row.attempt_id in unlocked}
                    )
            async with store.sessions() as db:
                batches = list(
                    await db.scalars(
                        select(ReviewBatch)
                        .where(_PENDING_SETTLEMENT)
                        .order_by(ReviewBatch.scope_key, ReviewBatch.key)
                        .limit(16)
                    )
                )
            for batch in batches:
                await _reconcile_batch(store, batch, timeout=0.25)
    except TimeoutError:
        # A separate settlement transaction can still own these rows.
        pass


async def reserve(
    store: Store,
    batch_key: str,
    fingerprint: str,
    inputs: dict[str, str],
    recover: dict[str, UUID],
    test_run: str | None,
    configuration: dict[str, str],
    max_tokens: int,
    fits: Callable[[list[str]], bool],
) -> tuple[UUID, list[str]] | None:
    async with store.sessions.begin() as db:
        await db.execute(
            insert(ReviewBatch)
            .values(
                scope_key=test_run or "",
                key=batch_key,
                fingerprint=fingerprint,
                test_run=test_run,
                attempts=[],
                item_keys=list(inputs),
            )
            .on_conflict_do_nothing()
        )
        batch = await db.get(ReviewBatch, (test_run or "", batch_key), with_for_update=True)
        assert batch is not None
        if batch.fingerprint != fingerprint or batch.test_run != test_run:
            raise Conflict("example_review_batch_conflict")
        await db.execute(
            insert(ReviewItem)
            .values(
                [
                    {
                        "scope_key": test_run or "",
                        "key": key,
                        "fingerprint": inputs[key],
                        "state": "not_sent",
                        "test_run": test_run,
                    }
                    for key in sorted(inputs)
                ]
            )
            .on_conflict_do_nothing()
        )
        now = datetime.now(UTC)
        eligible = {}
        expired: set[UUID] = set()
        for row in await _items(db, list(inputs), test_run):
            if row.fingerprint != inputs[row.key] or row.test_run != test_run:
                raise Conflict("example_review_item_conflict")
            if row.deadline is not None and row.deadline <= now:
                if row.state == "dispatching":
                    row.state, row.deadline, row.reason = (
                        "unknown",
                        None,
                        "example_review_result_unknown",
                    )
                elif row.state == "not_sent":
                    expired.add(_not_sent(row))
            previous = recover.get(row.key)
            if previous is None:
                if row.attempt_id is None and row.reason is None:
                    eligible[row.key] = row
            elif row.recovered_from == previous:
                continue
            elif (
                row.attempt_id != previous
                or row.recovered_from is not None
                or row.state not in {"not_sent", "failed_unbilled"}
                or row.reason is None
            ):
                raise Conflict("example_review_recovery_conflict")
            else:
                eligible[row.key] = row
        await _settle_unsent(db, expired)
        keys: list[str] = []
        for key in inputs:
            if key not in eligible:
                continue
            if not fits([key]):
                eligible[key].reason = "entry_assistant_input_limit"
            elif fits([*keys, key]):
                keys.append(key)
        if not keys:
            return None
        call = new_service_call("assistant", configuration["model"], max_tokens)
        db.add(call)
        for key in keys:
            row = eligible[key]
            row.recovered_from = recover.get(row.key)
            row.attempt_id, row.state = call.id, "not_sent"
            row.deadline, row.reason = now + timedelta(seconds=45), None
            row.verdict, row.reported_model = None, None
        batch.attempts = [*batch.attempts, {**configuration, "id": str(call.id), "items": keys}]
        return call.id, keys


async def begin_dispatch(
    store: Store,
    attempt: UUID,
    keys: list[str],
    disconnected: Callable[[], bool],
    test_run: str | None = None,
) -> bool:
    async with store.sessions.begin() as db:
        rows = await _items(db, keys, test_run)
        now = datetime.now(UTC)
        if (
            disconnected()
            or len(rows) != len(keys)
            or any(
                row.attempt_id != attempt
                or row.state != "not_sent"
                or row.reason is not None
                or row.deadline is None
                or row.deadline <= now
                for row in rows
            )
        ):
            stopped = {
                _not_sent(row)
                for row in rows
                if row.attempt_id == attempt and row.state == "not_sent" and row.reason is None
            }
            await _settle_unsent(db, stopped)
            return False
        for row in rows:
            row.state = "dispatching"
        return True


async def stop_before_send(
    store: Store, attempt: UUID, keys: list[str], test_run: str | None = None
) -> None:
    async with store.sessions.begin() as db:
        stopped = {
            _not_sent(row)
            for row in await _items(db, keys, test_run)
            if row.attempt_id == attempt and row.state in {"not_sent", "dispatching", "unknown"}
        }
        await _settle_unsent(db, stopped)


def _completed(
    record: dict[str, Any], receipt: dict[str, Any] | None, reason: str | None
) -> dict[str, Any]:
    return {
        **{k: v for k, v in record.items() if k != "settlement"},
        "receipt": receipt,
        "reason": reason,
    }


async def finish(
    store: Store,
    batch_key: str,
    attempt: UUID,
    keys: list[str],
    *,
    reason: str | None,
    verdicts: dict[str, str],
    receipt: dict[str, Any] | None,
    elapsed_ms: float,
    test_run: str | None = None,
) -> None:
    async with store.sessions.begin() as db:
        batch = await db.get(ReviewBatch, (test_run or "", batch_key), with_for_update=True)
        assert batch is not None
        record = next(record for record in batch.attempts if record["id"] == str(attempt))
        if "receipt" in record:
            return
        rows = await _items(db, keys, test_run)
        if len(rows) != len(keys) or any(row.attempt_id != attempt for row in rows):
            raise Conflict("example_review_attempt_changed")
        unbilled = (
            receipt is not None
            and receipt.get("completion_observed") is True
            and receipt.get("model") == record.get("model")
            and receipt.get("input_tokens") == receipt.get("output_tokens") == 0
        )
        if receipt is not None:
            await settle_service_call_in(
                db,
                attempt,
                receipt.get("input_tokens"),
                receipt.get("output_tokens"),
                ModelCallMetrics(
                    phase="review",
                    outcome="response",
                    duration_ms=elapsed_ms,
                    cache_hit_tokens=0 if unbilled else receipt.get("cache_hit_tokens"),
                    cache_miss_tokens=0 if unbilled else receipt.get("cache_miss_tokens"),
                ),
                reported_model=receipt.get("model"),
                verify_model=True,
            )
        batch.attempts = [
            _completed(record, receipt, reason) if record["id"] == str(attempt) else record
            for record in batch.attempts
        ]
        for row in rows:
            row.deadline = None
            row.reported_model = receipt.get("model") if receipt is not None else None
            row.verdict = verdicts.get(row.key)
            if row.verdict is not None:
                row.state, row.reason = "succeeded", None
            elif unbilled:
                row.state, row.reason = "failed_unbilled", "example_review_unbilled"
            elif receipt is not None:
                row.state, row.reason = "failed_observed", reason
            else:
                row.state, row.reason = "unknown", reason


async def finalize(
    store: Store,
    batch_key: str,
    attempt: UUID,
    keys: list[str],
    settlement: dict[str, Any],
    test_run: str | None,
) -> None:
    async with store.sessions.begin() as db:
        batch = await db.get(ReviewBatch, (test_run or "", batch_key), with_for_update=True)
        assert batch is not None
        record = next(record for record in batch.attempts if record["id"] == str(attempt))
        if "receipt" in record:
            return
        existing = record.get("settlement")
        if existing is not None and existing != settlement:
            raise Conflict("example_review_settlement_changed")
        if existing is None:
            batch.attempts = [
                {**row, "settlement": settlement} if row is record else row
                for row in batch.attempts
            ]
    await _apply_settlement(store, batch_key, attempt, keys, settlement, test_run)


async def _apply_settlement(
    store: Store,
    batch_key: str,
    attempt: UUID,
    keys: list[str],
    settlement: dict[str, Any],
    test_run: str | None,
) -> None:
    if settlement["unsent"]:
        await stop_before_send(store, attempt, keys, test_run)
        async with store.sessions.begin() as db:
            batch = await db.get(ReviewBatch, (test_run or "", batch_key), with_for_update=True)
            assert batch is not None
            batch.attempts = [
                _completed(record, None, "example_review_not_sent")
                if record["id"] == str(attempt)
                else record
                for record in batch.attempts
            ]
    else:
        await finish(
            store,
            batch_key,
            attempt,
            keys,
            reason=settlement["reason"],
            verdicts=settlement["verdicts"],
            receipt=settlement["receipt"],
            elapsed_ms=settlement["elapsed_ms"],
            test_run=test_run,
        )


async def _reconcile_batch(
    store: Store,
    batch: ReviewBatch,
    attempts: set[str] | None = None,
    *,
    timeout: float | None = None,
) -> None:
    for record in batch.attempts:
        if "settlement" not in record or "receipt" in record:
            continue
        if attempts is not None and record["id"] not in attempts:
            continue
        try:
            async with asyncio.timeout(timeout):
                await _apply_settlement(
                    store,
                    batch.key,
                    UUID(record["id"]),
                    record["items"],
                    record["settlement"],
                    batch.test_run,
                )
        except TimeoutError:
            if timeout is None:
                raise


async def _pending_batches(
    db: AsyncSession, attempts: set[str], test_run: str | None
) -> list[ReviewBatch]:
    if not attempts:
        return []
    return list(
        await db.scalars(
            select(ReviewBatch).where(
                _PENDING_SETTLEMENT,
                ReviewBatch.scope_key == (test_run or ""),
                or_(
                    *(
                        ReviewBatch.attempts.contains([{"id": attempt}])
                        for attempt in sorted(attempts)
                    )
                ),
            )
        )
    )


async def reconcile_review(store: Store, keys: list[str], test_run: str | None) -> None:
    async with store.sessions() as db:
        attempts = {
            str(attempt)
            for attempt in await db.scalars(
                select(ReviewItem.attempt_id).where(
                    ReviewItem.scope_key == (test_run or ""),
                    ReviewItem.key.in_(keys),
                    ReviewItem.attempt_id.is_not(None),
                )
            )
        }
        batches = await _pending_batches(db, attempts, test_run)
    for batch in batches:
        await _reconcile_batch(store, batch, attempts)


async def read_results(
    store: Store, keys: list[str], test_run: str | None = None
) -> dict[str, ReviewItem]:
    async with store.sessions() as db:
        rows = list(
            await db.scalars(
                select(ReviewItem).where(
                    ReviewItem.scope_key == (test_run or ""), ReviewItem.key.in_(keys)
                )
            )
        )
        waiting = [
            row
            for row in rows
            if row.attempt_id is not None
            and (
                row.state in {"dispatching", "unknown"}
                or (row.state == "not_sent" and row.reason is None)
            )
        ]
        batches = await _pending_batches(db, {str(row.attempt_id) for row in waiting}, test_run)
    settling = {
        record["id"]
        for batch in batches
        for record in batch.attempts
        if "settlement" in record and "receipt" not in record
    }
    for row in waiting:
        if str(row.attempt_id) in settling:
            # Advertise a persisted intent, without settling or re-dispatching on this read.
            row.state = "dispatching"
            row.reason = "example_review_settlement_pending"
            row.deadline = None
    return {row.key: row for row in rows}
