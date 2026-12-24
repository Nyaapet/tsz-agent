import logging
import secrets
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from typing import Annotated
from uuid import uuid4

from fastapi import Depends, FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy.exc import SQLAlchemyError
from starlette.responses import Response

from tsz_agent import meaning
from tsz_agent.api import multiselect, v1
from tsz_agent.api import supervisor as supervisor_api
from tsz_agent.api.meaning import AgentAPI
from tsz_agent.api.problems import Problem
from tsz_agent.chatgpt_auth import AuthStore, drain_token_tasks
from tsz_agent.chatgpt_login import (
    ChatGPTLoginService,
)
from tsz_agent.config import Settings
from tsz_agent.models.probes import ProbeService
from tsz_agent.schemas import (
    ProblemDetails,
)
from tsz_agent.storage import Conflict, Store


def create_app(settings: Settings | None = None, store: Store | None = None) -> FastAPI:
    settings = settings or Settings()
    owned_store = store is None
    store = store or Store(settings.database_url.get_secret_value())

    probes = ProbeService(settings, store)
    chatgpt = ChatGPTLoginService(AuthStore(settings.chatgpt_auth_dir), settings.chatgpt_enabled)

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        try:
            yield
        finally:
            await chatgpt.close()
            await probes.close()
            await drain_token_tasks()
            if owned_store:
                await store.close()

    app = AgentAPI(
        title="TSZ Agent",
        version="2.0.0",
        lifespan=lifespan,
        responses={
            status: {
                "description": "Problem Details",
                "content": {
                    "application/problem+json": {"schema": ProblemDetails.model_json_schema()}
                },
            }
            for status in [401, 404, 409, 422, 500, 503]
        },
    )
    bearer = HTTPBearer(auto_error=False)

    from tsz_agent.clients.tsz import TaskError

    @app.exception_handler(TaskError)
    async def task_error_response(request: Request, exc: TaskError) -> JSONResponse:
        return await problem_response(request, Problem(503 if exc.retryable else 422, exc.code))

    async def authorized(
        request: Request,
        credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(bearer)],
    ) -> None:
        if credentials is None or not secrets.compare_digest(
            credentials.credentials.encode(), settings.api_token.get_secret_value().encode()
        ):
            raise Problem(401, "invalid_service_token")
        versions = request.headers.getlist(meaning.HEADER)
        if versions and versions != [meaning.VERSION]:
            raise Problem(422, "invalid_request")

    @app.middleware("http")
    async def request_id(
        request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        request.state.request_id = str(uuid4())
        try:
            response = await call_next(request)
        except Exception as exc:
            response = await unexpected_response(request, exc)
        response.headers["x-request-id"] = request.state.request_id
        if request.url.path.startswith(("/v1/", "/v2/")):
            response.headers.add_vary_header(meaning.HEADER)
            if request.headers.getlist(meaning.HEADER) == [meaning.VERSION]:
                response.headers[meaning.HEADER] = meaning.VERSION
        if request.url.path.startswith(("/v1/chatgpt", "/v2/lexicon/studio/")):
            response.headers["Cache-Control"] = "no-store"
        return response

    @app.exception_handler(Problem)
    async def problem_response(_: Request, exc: Problem) -> JSONResponse:
        headers = {"WWW-Authenticate": "Bearer"} if exc.status == 401 else exc.headers
        return JSONResponse(
            status_code=exc.status,
            media_type="application/problem+json",
            headers=headers,
            content={
                "type": f"urn:tsz-agent:problem:{exc.code}",
                "title": exc.code,
                "status": exc.status,
                "detail": exc.code,
                "code": exc.code,
            },
        )

    @app.exception_handler(Conflict)
    async def conflict_response(request: Request, exc: Conflict) -> JSONResponse:
        return await problem_response(request, Problem(409, str(exc)))

    @app.exception_handler(RequestValidationError)
    async def validation_response(request: Request, _: RequestValidationError) -> JSONResponse:
        return await problem_response(request, Problem(422, "invalid_request"))

    @app.exception_handler(SQLAlchemyError)
    async def database_response(request: Request, _: SQLAlchemyError) -> JSONResponse:
        return await problem_response(request, Problem(503, "database_unavailable"))

    async def unexpected_response(request: Request, exc: Exception) -> JSONResponse:
        logging.getLogger("tsz_agent.api").error("request_failed error_kind=%s", type(exc).__name__)
        return await problem_response(request, Problem(500, "internal_error"))

    @app.get("/healthz")
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/readyz", dependencies=[Depends(authorized)])
    async def ready() -> dict[str, str]:
        try:
            await store.ready()
        except Exception as exc:
            raise Problem(503, "database_unavailable") from exc
        return {"status": "ready"}

    service_auth = [Depends(authorized)]
    app.include_router(supervisor_api.build_router(settings, store), dependencies=service_auth)
    app.include_router(multiselect.build_router(settings), dependencies=service_auth)
    app.include_router(v1.build_router(settings, store, probes, chatgpt), dependencies=service_auth)
    return app
