import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager, suppress
from typing import Annotated, Any, Literal

from fastapi import APIRouter, Header, Request, Response
from fastapi.responses import StreamingResponse

from tsz_agent import meaning
from tsz_agent.config import Settings
from tsz_agent.schemas import ProblemDetails
from tsz_agent.storage import Conflict, Store
from tsz_agent.supervisor import (
    candidates,
    example_assistant,
    example_review,
    example_review_store,
    form_assistant,
    gateway,
    lexicon,
    recognition,
    recognition_groups,
    studio,
    studio_context,
    workflow,
)
from tsz_agent.supervisor.runtime import STUDIO_TEXT_LIMIT, AdmissionLimit

from .meaning import MeaningRoute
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


DefinitionSuggestionsHeader = Annotated[
    str | None,
    Header(
        alias=DEFINITION_SUGGESTIONS_HEADER,
        description="v1 requests optional English definition level and style suggestions.",
    ),
]


def with_definition_suggestions(header: str | None, body: lexicon.Input) -> lexicon.Input:
    enabled = header == "v1" and body.scope.sections == ["definitions"]
    return body.model_copy(update={"scope": body.scope.with_definition_suggestions(enabled)})


DirectProfile = Annotated[
    Literal["deepseek-api-v1"], Header(alias=gateway.ENTRY_ASSISTANT_PROFILE_HEADER)
]


@asynccontextmanager
async def watch_disconnect(request: Request) -> AsyncIterator[asyncio.Event]:
    event = asyncio.Event()

    async def watch() -> None:
        # FastAPI has already consumed the body. A nonblocking probe can miss
        # a disconnect delivered by middleware on its next async checkpoint.
        while (await request.receive())["type"] != "http.disconnect":
            pass
        event.set()

    watcher = asyncio.create_task(watch())
    try:
        yield event
    finally:
        watcher.cancel()
        with suppress(asyncio.CancelledError):
            await watcher


def build_router(settings: Settings, store: Store) -> APIRouter:
    router = APIRouter(prefix="/v2", route_class=MeaningRoute)

    def enabled() -> bool:
        return settings.supervisor_enabled and bool(settings.deepseek_api_key)

    @router.post("/lexicon/recognition/group")
    async def recognition_group(
        body: recognition_groups.GroupInput,
    ) -> recognition_groups.SharedPlans:
        return await recognition_groups.generate(store, settings, body)

    @router.post("/lexicon/recognition/profile")
    async def recognition_profile(body: recognition.ProfileInput) -> recognition.Profile:
        return await recognition.prepare_profile(store, settings, body)

    @router.post("/lexicon/recognition")
    async def recognition_suggestion(body: recognition.Input) -> recognition.Result:
        return await recognition.generate(store, settings, body)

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
            "example_review": gateway.supervisor_selection(settings) is not None,
            "pre_a1_v1": active,
        }

    async def prepare_studio(request: Request, body: studio.StudioChat) -> None:
        # FastAPI has cached the raw body. Count actual bytes, including JSON whitespace
        # and escapes. Validated data URLs are ASCII and have their own decoded limit.
        text_bytes = len(await request.body()) - sum(len(image.data_url) for image in body.images)
        if text_bytes > STUDIO_TEXT_LIMIT:
            raise Problem(422, "context_limit")
        body._meaning_v1 = request.headers.get(meaning.HEADER) == meaning.VERSION

    @router.post("/lexicon/studio/estimate")
    async def studio_estimate(
        request: Request, body: studio.StudioChat
    ) -> studio_context.StudioEstimate:
        await prepare_studio(request, body)
        return await studio.estimate(body)

    @router.post("/lexicon/studio/receipt")
    async def studio_receipt(body: studio.StudioReceiptInput) -> studio.StudioReceipt:
        receipt = await studio.read_receipt(store, body)
        if receipt is None:
            raise Problem(404, "receipt_not_found")
        return receipt

    @router.post(
        "/lexicon/studio/chat",
        response_class=StreamingResponse,
        responses={
            200: {
                "description": "Optional first context line (input_tokens, sent_tokens, compressed), text deltas, then one done or error event.",
                "content": {"application/x-ndjson": {"schema": {"type": "string"}}},
            },
            429: {"description": "Run limit"},
        },
    )
    async def studio_chat(request: Request, body: studio.StudioChat) -> StreamingResponse:
        await prepare_studio(request, body)
        try:
            stream = await studio.start(store, settings, body)
        except AdmissionLimit as exc:
            raise Problem(429, "run_limit") from exc
        return StreamingResponse(
            stream,
            media_type="application/x-ndjson",
            headers={"X-Accel-Buffering": "no"},
        )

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
        definition_suggestions: str | None = None,
    ) -> lexicon.View:
        entry_model = gateway.entry_assistant_selection(settings) if entry_assistant else None
        if entry_assistant and entry_model is None:
            raise Problem(503, "entry_assistant_model_unavailable")
        if not entry_assistant and not enabled():
            raise Problem(503, "generation_unavailable")
        body = with_definition_suggestions(definition_suggestions, body)
        try:
            async with watch_disconnect(request) as disconnected:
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

    @router.post("/lexicon/advance")
    async def advance_lexicon(
        request: Request,
        body: lexicon.Input,
        definition_suggestions: DefinitionSuggestionsHeader = None,
    ) -> lexicon.View:
        return await execute(request, body, definition_suggestions=definition_suggestions)

    @router.post("/lexicon/entry-assistant/advance", include_in_schema=False)
    @router.post("/lexicon/entry-assistant/review-examples", include_in_schema=False)
    @router.post("/lexicon/entry-assistant/direct/review-examples", include_in_schema=False)
    async def retired_entry_assistant() -> None:
        raise Problem(503, "entry_assistant_model_unavailable")

    profiled_response: dict[int | str, dict[str, Any]] = {
        200: {
            "headers": {
                gateway.ENTRY_ASSISTANT_PROFILE_HEADER: {
                    "schema": {"type": "string", "const": gateway.ENTRY_ASSISTANT_PROFILE},
                    "description": "Profile used to execute the request.",
                }
            }
        },
    }

    @router.post(
        "/lexicon/entry-assistant/direct/advance",
        responses={
            **profiled_response,
            409: {
                "description": "The same run cannot be used with a different scope or profile configuration.",
                "headers": profiled_response[200]["headers"],
                "content": {
                    "application/problem+json": {"schema": ProblemDetails.model_json_schema()}
                },
            },
        },
    )
    async def advance_entry_assistant(
        request: Request,
        response: Response,
        body: lexicon.Input,
        profile: DirectProfile,
    ) -> lexicon.View:
        try:
            view = await execute(request, body, entry_assistant=True)
        except Conflict as exc:
            if str(exc) != "run_scope_changed":
                raise
            raise Problem(
                409, str(exc), headers={gateway.ENTRY_ASSISTANT_PROFILE_HEADER: profile}
            ) from exc
        response.headers[gateway.ENTRY_ASSISTANT_PROFILE_HEADER] = profile
        return view

    @router.post("/lexicon/entry-assistant/direct/review-examples-v2", responses=profiled_response)
    async def review_examples(
        request: Request,
        response: Response,
        body: example_review.ExampleReviewInput,
        batch: Annotated[str, Header(alias=gateway.REVIEW_BATCH_HEADER, pattern=r"^[0-9a-f]{64}$")],
        profile: DirectProfile,
        test_run: Annotated[
            str | None, Header(alias="X-TSZ-Test-Run", pattern=r"^[a-z0-9][a-z0-9_-]{7,79}$")
        ] = None,
    ) -> example_review.ExampleReviewResult:
        async with watch_disconnect(request) as disconnected:
            result = await example_review.review(
                store, settings, body, batch, disconnected.is_set, test_run
            )
        response.headers[gateway.ENTRY_ASSISTANT_PROFILE_HEADER] = profile
        return result

    @router.post("/lexicon/entry-assistant/direct/review-status-v2", responses=profiled_response)
    async def review_status(
        response: Response,
        body: example_review.ReviewStatusInput,
        profile: DirectProfile,
        test_run: Annotated[
            str | None, Header(alias="X-TSZ-Test-Run", pattern=r"^[a-z0-9][a-z0-9_-]{7,79}$")
        ] = None,
    ) -> example_review.ReviewStatusResult:
        results = await example_review_store.read_results(store, body.keys, test_run)
        response.headers[gateway.ENTRY_ASSISTANT_PROFILE_HEADER] = profile
        return example_review.ReviewStatusResult(
            items=[example_review.item_result(row) for row in results.values()]
        )

    @router.post("/lexicon/refresh")
    async def refresh_lexicon(
        request: Request,
        body: lexicon.Input,
        definition_suggestions: DefinitionSuggestionsHeader = None,
    ) -> lexicon.View:
        return await execute(
            request, body, refresh=True, definition_suggestions=definition_suggestions
        )

    @router.post("/lexicon/candidates")
    async def lexicon_candidates(
        request: Request,
        body: lexicon.Input,
        definition_suggestions: DefinitionSuggestionsHeader = None,
    ) -> candidates.CandidateLookup:
        if not enabled():
            raise Problem(503, "generation_unavailable")
        return await workflow.lookup(
            store,
            settings,
            with_definition_suggestions(definition_suggestions, body),
            mode=candidate_mode(request),
        )

    forms = form_assistant.create()
    examples = example_assistant.create()

    @router.post("/lexicon/form-assistant", responses={429: {"description": "Run limit"}})
    async def ask_about_form(
        request: Request,
        body: form_assistant.FormAssistantInput,
        shared: Annotated[Literal["v1"], Header(alias=SHARED_CANDIDATES_HEADER)],
    ) -> form_assistant.FormAssistantResult:
        try:
            async with watch_disconnect(request) as disconnected:
                return await forms.ask(store, settings, body, disconnected.is_set)
        except AdmissionLimit as exc:
            raise Problem(429, "run_limit") from exc

    @router.post("/lexicon/example-assistant", responses={429: {"description": "Run limit"}})
    async def ask_about_example(
        request: Request,
        body: example_assistant.ExampleAssistantInput,
        section: Annotated[Literal["v1"], Header(alias=SECTION_CANDIDATES_HEADER)],
        shared: Annotated[Literal["v1"], Header(alias=SHARED_CANDIDATES_HEADER)],
    ) -> example_assistant.ExampleAssistantResult:
        try:
            async with watch_disconnect(request) as disconnected:
                return await examples.ask(store, settings, body, disconnected.is_set)
        except AdmissionLimit as exc:
            raise Problem(429, "run_limit") from exc

    return router
