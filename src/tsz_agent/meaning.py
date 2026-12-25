"""Wire names only. Never change a persisted model, fingerprint, or provider message."""

from typing import Any

HEADER = "X-TSZ-Meaning"
VERSION = "v1"
INDEXED_PROPOSALS = ("groups", "definitions", "equivalents", "relations", "dialect", "examples")


def unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    obj = dict(pairs)
    if len(pairs) != len(obj):
        raise ValueError("duplicate property")
    return obj


def rename(obj: Any, source: str, destination: str) -> None:
    # Leave missing fields and malformed objects to the existing strict validators.
    if isinstance(obj, dict):
        if destination in obj:
            raise ValueError("incorrect wire version")
        if source in obj:
            obj[destination] = obj.pop(source)


def read_generation(body: Any) -> None:
    if not isinstance(body, dict) or not isinstance(scope := body.get("scope"), dict):
        return
    rename(scope, "meanings", "senses")
    rename(scope, "example_meaning_hints", "example_sense_hints")
    if isinstance(hints := scope.get("example_sense_hints"), list):
        for hint in hints:
            rename(hint, "meanings", "senses")
    if isinstance(sections := scope.get("sections"), list):
        if "senses" in sections:
            raise ValueError("incorrect section version")
        scope["sections"] = ["senses" if item == "meanings" else item for item in sections]


def write_view(view: dict[str, Any]) -> None:
    proposals = view["proposals"]
    rename(proposals, "senses", "meanings")
    for section in INDEXED_PROPOSALS:
        for row in proposals[section]:
            rename(row, "sense", "meaning")
    for step in view["steps"]:
        if step["section"] == "senses":
            step["section"] = "meanings"
        if step["error"] == "missing_senses":
            step["error"] = "missing_meanings"


def read_candidate(candidate: Any) -> None:
    if isinstance(candidate, dict):
        rename(candidate.get("source"), "meaning_id", "sense_id")


def read_review(event: Any) -> None:
    if isinstance(event, dict) and isinstance(example := event.get("example"), dict):
        read_candidate(example.get("target"))
        if isinstance(distractors := example.get("distractors"), list):
            for candidate in distractors:
                read_candidate(candidate)


def write_run(run: dict[str, Any]) -> None:
    if run["result"] and (question := run["result"]["question"]):
        rename(question["target"]["source"], "sense_id", "meaning_id")
        for option in question["options"]:
            rename(option["candidate"]["source"], "sense_id", "meaning_id")
