"""Reusable outcomes of independent lexicon section runs."""

from datetime import UTC, datetime
from hashlib import sha256
from typing import Any, Literal
from uuid import UUID

from sqlalchemy import DateTime, ForeignKey, Index, String, select, tuple_
from sqlalchemy.dialects.postgresql import JSONB, insert
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import Mapped, mapped_column

from tsz_agent.config import Settings
from tsz_agent.storage import Base, digest

from . import dictionary_materials, gateway
from .lexicon import (
    AGENTS,
    EQUIVALENT_REVIEW_TASK,
    EQUIVALENT_SENSE_TASK,
    Input,
    Material,
    Proposals,
    Section,
    Strict,
    View,
    plan,
    section_agent,
)
from .runtime import Step, SupervisorRun

# Bump when shared prompts, candidate validation or dictionary evidence extraction changes.
RULES_VERSION = "lexicon-candidates-v1"
CandidateMode = Literal["legacy", "personal", "shared"]
CandidateKey = tuple[UUID, UUID, Section, str]


class LexiconCandidate(Strict):
    source_run_id: UUID
    generated_at: datetime
    result: View


class CandidateLookup(Strict):
    candidate: LexiconCandidate | None


class StoredCandidate(Base):
    __tablename__ = "agent_lexicon_candidates"

    actor_id: Mapped[UUID] = mapped_column(primary_key=True)
    entry_id: Mapped[UUID] = mapped_column(primary_key=True)
    section: Mapped[str] = mapped_column(String(16), primary_key=True)
    fingerprint: Mapped[str] = mapped_column(String(64), primary_key=True)
    source_run_id: Mapped[UUID] = mapped_column(
        ForeignKey("agent_supervisor_runs.id", ondelete="CASCADE")
    )
    run_created: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    generated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    versions: Mapped[dict[str, Any]] = mapped_column(JSONB)
    proposals: Mapped[dict[str, Any]] = mapped_column(JSONB)
    sources: Mapped[list[dict[str, Any]]] = mapped_column(JSONB)

    __table_args__ = (
        Index(
            "ix_lexicon_candidates_entry_scope",
            entry_id,
            section,
            fingerprint,
            run_created.desc(),
            source_run_id.desc(),
        ),
    )


def candidate_context(
    settings: Settings,
    body: Input,
    material_snapshot: str | None = None,
    *,
    mode: CandidateMode = "legacy",
) -> tuple[CandidateKey, dict[str, Any]] | None:
    scope = body.scope
    sections = scope.sections
    if len(sections) != 1 and sections != ["senses", "dialect"]:
        return None
    section = sections[0]
    if section == "dialect" or plan(scope) != sections:
        return None
    if mode == "legacy" and section not in ("forms", "grammar"):
        return None

    agent = section_agent(section, scope)
    versions = {
        "rules": RULES_VERSION,
        "model": settings.deepseek_model,
        "model_endpoint": sha256(settings.supervisor_model_url.encode()).hexdigest(),
        "output_limit": gateway.OUTPUT_LIMIT,
        "section_rules": digest(
            {
                "task": agent.task_for(scope),
                "schema": agent.schema_for(scope),
                "limit": agent.limit,
            }
        ),
        "youdao_search": bool(settings.dictionary_search_key),
        "youdao_public": settings.youdao_public_lookup_enabled,
        "merriam_webster_api": bool(settings.merriam_webster_api_key),
    }
    if section == "equivalents":
        versions["sense_selection_rules"] = digest(
            {
                "task": EQUIVALENT_SENSE_TASK,
                "review": EQUIVALENT_REVIEW_TASK,
                "adjective_variant_dedupe": 1,
            }
        )
    if sections == ["senses", "dialect"]:
        dialect = AGENTS["dialect"]
        versions["dialect_rules"] = digest(
            {
                "task": dialect.task,
                "schema": dialect.row.model_json_schema(),
                "limit": dialect.limit,
            }
        )
    if scope.studio_instructions is not None:
        # Always bind private results to the panel, including clients without sharing headers.
        versions["studio_snapshot"] = scope.snapshot_id
    elif mode == "shared":
        # The browser binds this digest to the ordered node IDs and panel scope.
        versions["shared_snapshot"] = scope.snapshot_id
    if material_snapshot is not None:
        versions["dictionary_materials"] = material_snapshot

    fingerprint = digest(
        {
            "scope": scope.model_dump(
                mode="json",
                exclude={"run_id", "base_revision", "snapshot_id", "entry_id", "actor_id"},
            ),
            "materials": [material.model_dump(mode="json") for material in body.materials],
            "versions": versions,
        }
    )
    return (scope.actor_id, scope.entry_id, section, fingerprint), versions


def share_across_editors(mode: CandidateMode, body: Input) -> bool:
    # The ordinary shared header also accompanies private studio requests. Keep the
    # editor in the primary key for every lookup, including legacy evidence and fallback.
    return mode == "shared" and body.scope.studio_instructions is None


async def read(
    db: AsyncSession, key: CandidateKey, body: Input, *, shared: bool
) -> LexiconCandidate | None:
    if shared:
        _, entry_id, section, fingerprint = key
        stored = await db.scalar(
            select(StoredCandidate)
            .where(
                StoredCandidate.entry_id == entry_id,
                StoredCandidate.section == section,
                StoredCandidate.fingerprint == fingerprint,
            )
            .order_by(StoredCandidate.run_created.desc(), StoredCandidate.source_run_id.desc())
            .limit(1)
        )
    else:
        stored = await db.get(StoredCandidate, key)
    if stored is None:
        return None
    scope = body.scope
    return LexiconCandidate(
        source_run_id=stored.source_run_id,
        generated_at=stored.generated_at,
        result=View(
            run_id=scope.run_id,
            base_revision=scope.base_revision,
            snapshot_id=scope.snapshot_id,
            done=True,
            steps=[Step[Section](section=section, state="completed") for section in scope.sections],
            proposals=Proposals.model_validate(stored.proposals),
            sources=[Material.model_validate(source) for source in stored.sources],
        ),
    )


async def legacy_candidate(
    db: AsyncSession, settings: Settings, body: Input, *, mode: CandidateMode
) -> LexiconCandidate | None:
    context = candidate_context(settings, body, mode=mode)
    return (
        await read(db, context[0], body, shared=share_across_editors(mode, body))
        if context
        else None
    )


async def current(
    db: AsyncSession, settings: Settings, body: Input, *, mode: CandidateMode
) -> LexiconCandidate | None:
    legacy_context = candidate_context(settings, body, mode=mode)
    if legacy_context is None:
        return None
    shared = share_across_editors(mode, body)
    legacy = await read(db, legacy_context[0], body, shared=shared)
    previous = dictionary_materials.reusable(legacy.result.sources) if legacy else {}
    persisted = await dictionary_materials.read(
        db, dictionary_materials.query_key(settings, body.scope.headword)
    )
    effective = dictionary_materials.snapshot({**previous, **persisted}.values())
    context = candidate_context(settings, body, effective, mode=mode)
    assert context is not None
    candidate = await read(db, context[0], body, shared=shared)
    if candidate is not None:
        return candidate
    # Earlier candidates bring their own evidence only for the same editor and generation context.
    if legacy is not None and dictionary_materials.snapshot(previous.values()) == effective:
        return legacy
    return await current(db, settings, body, mode="personal") if shared else None


async def remember(
    db: AsyncSession,
    run: SupervisorRun,
    key: CandidateKey,
    versions: dict[str, Any],
    view: View,
) -> None:
    if not view.done or any(step.state != "completed" for step in view.steps):
        return
    sections: set[str] = {step.section for step in view.steps}
    # A single examples step can also produce translations in the same paid call.
    if sections == {"examples"} and view.proposals.translations:
        sections.add("translations")
    proposals = view.proposals.model_dump(mode="json", include=sections)
    if not any(proposals.values()):
        return
    statement = insert(StoredCandidate).values(
        actor_id=key[0],
        entry_id=key[1],
        section=key[2],
        fingerprint=key[3],
        source_run_id=run.id,
        run_created=run.created,
        generated_at=datetime.now(UTC),
        versions=versions,
        proposals=proposals,
        sources=[source.model_dump(mode="json") for source in view.sources],
    )
    await db.execute(
        statement.on_conflict_do_update(
            index_elements=[
                StoredCandidate.actor_id,
                StoredCandidate.entry_id,
                StoredCandidate.section,
                StoredCandidate.fingerprint,
            ],
            set_={
                name: statement.excluded[name]
                for name in (
                    "source_run_id",
                    "run_created",
                    "generated_at",
                    "versions",
                    "proposals",
                    "sources",
                )
            },
            # Order by the source run's admission, independent of finish order.
            where=tuple_(StoredCandidate.run_created, StoredCandidate.source_run_id)
            < tuple_(statement.excluded.run_created, statement.excluded.source_run_id),
        )
    )
