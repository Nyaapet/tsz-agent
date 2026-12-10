import asyncio
from contextlib import suppress

from fastapi import APIRouter, Request

from tsz_agent.config import Settings
from tsz_agent.storage import Store
from tsz_agent.supervisor import candidates, example_review, gateway, lexicon, workflow
from tsz_agent.supervisor.runtime import AdmissionLimit

from .problems import Problem

SECTION_CANDIDATES_HEADER = "x-tsz-next-section-candidates"
SHARED_CANDIDATES_HEADER = "x-tsz-next-shared-candidates"
DEFINITION_SUGGESTIONS_HEADER = "x-tsz-next-definition-suggestions"


def candidate_mode(request: Request) -> candidates.CandidateMode:
    if request.headers.get(SHARED_CANDIDATES_HEADER) == "v1":
        return "shared"
    if request.headers.get(SECTION_CANDIDATES_HEADER) == "v1":
        return "personal"
    return "legacy"


def with_definition_suggestions(request: Request, body: lexicon.Input) -> lexicon.Input:
    enabled = request.headers.get(
        DEFINITION_SUGGESTIONS_HEADER
    ) == "v1" and body.scope.sections == ["definitions"]
    # Only the negotiated public header enables suggestions. Include the flag in
    # scope so legacy candidate caches cannot satisfy a recommendation request.
    return body.model_copy(
        update={"scope": body.scope.model_copy(update={"english_definition_suggestions": enabled})}
    )


def build_router(settings: Settings, store: Store) -> APIRouter:
    router = APIRouter(prefix="/v2")

    def enabled() -> bool:
        return settings.supervisor_enabled and bool(settings.deepseek_api_key)

    @router.get("/lexicon/capability")
    async def supervisor_capability() -> dict[str, bool]:
        active = enabled()
        return {
            "generation": active,
            "generation_candidates": active,
            "grammar_sub_pos": active,
            "equivalent_suggestions": active,
            "section_generation_candidates": active,
            "dictionary_refresh": active,
        }

    @router.post("/lexicon/dictionary-reference")
    async def dictionary_reference(body: lexicon.DictionaryLookup) -> lexicon.Material:
        if not enabled():
            raise Problem(503, "generation_unavailable")
        (reference,) = await workflow.fetch_dictionaries(settings, body.headword, (body.source,))
        return reference

    async def execute(
        request: Request,
        body: lexicon.Input,
        *,
        refresh: bool = False,
        entry_assistant: bool = False,
    ) -> lexicon.View:
        entry_model = gateway.entry_assistant_selection(settings) if entry_assistant else None
        if entry_assistant and entry_model is None:
            raise Problem(503, "entry_assistant_model_unavailable")
        if not entry_assistant and not enabled():
            raise Problem(503, "generation_unavailable")
        body = with_definition_suggestions(request, body)
        disconnected = asyncio.Event()

        async def watch_disconnect() -> None:
            # FastAPI has already consumed the request body. Wait for the ASGI event
            # so a disconnect isn't missed by a nonblocking probe through middleware.
            if (await request.receive())["type"] == "http.disconnect":
                disconnected.set()

        watcher = asyncio.create_task(watch_disconnect())
        try:
            view = await workflow.advance(
                store,
                settings,
                body,
                force_refresh=refresh,
                mode=candidate_mode(request),
                disconnected=disconnected.is_set,
                entry_model=entry_model,
            )
            # A replay can return a completed run generated before the current rules.
            for row in view.proposals.grammar:
                lexicon.retain_grammar_sub_pos(row, body.scope)
            for equivalent in view.proposals.equivalents:
                lexicon.retain_equivalent_suggestion(equivalent, body.scope.equivalent_catalog)
            return view
        except AdmissionLimit as exc:
            raise Problem(429, "run_limit") from exc
        finally:
            watcher.cancel()
            with suppress(asyncio.CancelledError):
                await watcher

    @router.post("/lexicon/advance")
    async def advance_lexicon(request: Request, body: lexicon.Input) -> lexicon.View:
        return await execute(request, body)

    @router.post("/lexicon/entry-assistant/advance")
    async def advance_entry_assistant(request: Request, body: lexicon.Input) -> lexicon.View:
        return await execute(request, body, entry_assistant=True)

    @router.post("/lexicon/entry-assistant/review-examples")
    async def review_examples(
        body: example_review.ExampleReviewInput,
    ) -> example_review.ExampleReviewResult:
        return await example_review.review(settings, body)

    @router.post("/lexicon/refresh")
    async def refresh_lexicon(request: Request, body: lexicon.Input) -> lexicon.View:
        return await execute(request, body, refresh=True)

    @router.post("/lexicon/candidates")
    async def lexicon_candidates(
        request: Request, body: lexicon.Input
    ) -> candidates.CandidateLookup:
        if not enabled():
            raise Problem(503, "generation_unavailable")
        return await workflow.lookup(
            store,
            settings,
            with_definition_suggestions(request, body),
            mode=candidate_mode(request),
        )

    return router
