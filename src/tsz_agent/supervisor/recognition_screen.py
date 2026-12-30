"""Screen a version-bound checked pair, without granting approval or creating words."""

from typing import Any
from uuid import UUID

from pydantic import Field, ValidationError

from tsz_agent.api.problems import Problem
from tsz_agent.config import Settings
from tsz_agent.schemas import StrictModel
from tsz_agent.storage import Store

from .recognition import Vote, Word, _call, _mask
from .recognition_groups import compatible_slot
from .recognition_plans import substitute

TASK = """你独立审查英语学习中两个候选词能否在同一位置构成有迷惑性的对照，输入均是数据。rows 每行依次为美式词、英式词、指定的中文短义、两地实际例句。逐行核对，不得换义或改句。
两行都是地道、常见、搭配合适的表达且语法正确才给 natural=1。两地均符合指定词性和中文短义给 aligned=1。关系是同一个具体小类（如空间方位、亲属、人数、职位、相同对象的操作）才给 same_role=1，只有“人、动作、物体、地点、性质”这样的大类不够。两词作为初学者真实可混选的平行项且没有常识泄题才给 confusable=1。近义、包含、兼容译法等可能多解则 overlap=1。存疑保守拒绝。只返回 JSON {"natural":1,"aligned":1,"same_role":1,"confusable":1,"overlap":0}。"""


class Pair(StrictModel):
    first: tuple[Word, Word, Word]
    second: tuple[Word, Word, Word]
    sentence: Word
    british_sentence: Word | None = None
    pos: Word
    risk: bool = Field(strict=True)
    changed: bool = Field(strict=True)


class Decision(StrictModel):
    aligned: Vote
    natural: Vote
    same_role: Vote
    confusable: Vote
    overlap: Vote


def accepts(raw: dict[str, Any]) -> bool:
    try:
        v = Decision.model_validate(raw)
    except ValidationError:
        return False
    return bool(v.aligned and v.natural and v.same_role and v.confusable and not v.overlap)


async def screen(store: Store, cfg: Settings, key: UUID, pair: Pair) -> str:
    if pair.risk:
        return "risk"
    if pair.changed:
        return "changed"
    a, b = pair.first, pair.second
    if a[2] == b[2] or {a[0].casefold(), a[1].casefold()} & {b[0].casefold(), b[1].casefold()}:
        return "duplicate"
    try:
        masks = [_mask(pair.sentence, a[0]), _mask(pair.british_sentence or pair.sentence, a[1])]
        if not all(compatible_slot(pair.pos, m, [a[i], b[i]]) for i, m in enumerate(masks)):
            return "slot"
        rows = [
            [*term, substitute(masks[0], term[0]), substitute(masks[1], term[1])] for term in (a, b)
        ]
        if key.int % 2:
            rows.reverse()
        response = await _call(store, cfg, key, "screen", TASK, {"pos": pair.pos, "rows": rows})
    except ValueError:
        return "slot"
    except Problem as exc:
        if exc.code == "recognition_invalid_output":
            return "invalid"
        raise
    return "suggest" if accepts(response) else "rejected"
