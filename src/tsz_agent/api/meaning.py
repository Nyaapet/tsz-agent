"""Apply the negotiated wire version around FastAPI's normal validation and serialization."""

import json
from collections.abc import Callable, Coroutine
from typing import Any

from fastapi import FastAPI, Request, Response
from fastapi.routing import APIRoute

from tsz_agent import meaning
from tsz_agent.schemas import ReviewEvent, RunView
from tsz_agent.supervisor import candidates, example_assistant, form_assistant, lexicon, studio


def read_question(body: Any) -> None:
    if isinstance(body, dict):
        meaning.read_generation(body.get("generation"))


def write_lookup(lookup: dict[str, Any]) -> None:
    if lookup["candidate"]:
        meaning.write_view(lookup["candidate"]["result"])


READERS: dict[object, Callable[[Any], None]] = {
    lexicon.Input: meaning.read_generation,
    form_assistant.FormAssistantInput: read_question,
    example_assistant.ExampleAssistantInput: read_question,
    ReviewEvent: meaning.read_review,
}
WRITERS = {
    lexicon.View: meaning.write_view,
    candidates.CandidateLookup: write_lookup,
    RunView: meaning.write_run,
}


class WireRequest(Request):
    def __init__(self, original: Request, reader: Callable[[Any], None]):
        super().__init__(original.scope, original.receive)
        self.reader = reader

    async def json(self) -> Any:
        # Keep the original raw bytes for size checks and preserve the disconnect channel.
        raw = await self.body()
        try:
            body = json.loads(raw, object_pairs_hook=meaning.unique_object)
            if self.headers.get(meaning.HEADER) == meaning.VERSION:
                self.reader(body)
            return body
        except json.JSONDecodeError:
            raise
        except ValueError:
            # Every adapted body is required. Let FastAPI reject it after service auth,
            # with the same 422 as other field errors, never a partially converted object.
            return None


class MeaningRoute(APIRoute):
    def get_route_handler(self) -> Callable[[Request], Coroutine[Any, Any, Response]]:
        original = super().get_route_handler()
        body_type = self.body_field.field_info.annotation if self.body_field else None
        reader = READERS.get(body_type)
        writer = WRITERS.get(self.response_model)
        if reader or writer or body_type is studio.StudioChat:
            self.openapi_extra = {
                **(self.openapi_extra or {}),
                "parameters": [
                    {
                        "name": meaning.HEADER,
                        "in": "header",
                        "required": True,
                        "description": "Select the documented request and response names. Omit only for legacy clients.",
                        "schema": {"type": "string", "const": meaning.VERSION},
                    }
                ],
            }
        if not reader and not writer:
            return original

        async def handle(request: Request) -> Response:
            response = await original(WireRequest(request, reader) if reader else request)
            if writer and request.headers.get(meaning.HEADER) == meaning.VERSION:
                # Only the three ordinary JSON responses above. Never buffer an NDJSON stream.
                body = json.loads(bytes(response.body))
                writer(body)
                response.body = json.dumps(body, ensure_ascii=False, separators=(",", ":")).encode()
                response.headers["content-length"] = str(len(response.body))
            return response

        return handle


def describe_models(models: dict[str, Any]) -> None:
    """Project only schema identifiers, never examples, defaults or arbitrary dictionary keys."""
    fields = {
        "sense": "meaning",
        "senses": "meanings",
        "sense_id": "meaning_id",
        "example_sense_hints": "example_meaning_hints",
    }

    def identifier(name: str) -> str:
        return name.replace("Sense", "Meaning").replace("senses", "meanings")

    def visit(schema: dict[str, Any]) -> None:
        for key in ("title", "$ref"):
            if key in schema:
                schema[key] = identifier(schema[key])
        if "enum" in schema and "senses" in schema["enum"]:
            schema["enum"] = [fields.get(item, item) for item in schema["enum"]]
        if "items" in schema:
            visit(schema["items"])

    for name in list(models):
        model = models[name]
        visit(model)
        for field, schema in list(model.get("properties", {}).items()):
            visit(schema)
            if field in fields:
                rename_to = fields[field]
                meaning.rename(model["properties"], field, rename_to)
        if "required" in model:
            model["required"] = [fields.get(field, field) for field in model["required"]]
        if identifier(name) != name:
            meaning.rename(models, name, identifier(name))


class AgentAPI(FastAPI):
    def openapi(self) -> dict[str, Any]:
        if self.openapi_schema is None:
            spec = super().openapi()
            describe_models(spec["components"]["schemas"])
        return super().openapi()
