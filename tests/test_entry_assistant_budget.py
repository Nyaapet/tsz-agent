import asyncio
from uuid import uuid4

import pytest

from tsz_agent.storage import Conflict
from tsz_agent.supervisor import runtime


async def test_direct_assistant_budget_survives_replay_and_unknown_result(store):
    actor = uuid4()
    initial = runtime.Execution[str](
        run_id=uuid4(),
        done=False,
        steps=[runtime.Step(section="definitions", state="pending")],
    )
    version = "entry-assistant:direct-test"
    _, section, _ = await runtime.claim(
        store, actor, "profile-a", version, initial, {}, run_limit=12
    )
    assert section == "definitions"
    _, replay_section, _ = await runtime.claim(
        store, actor, "profile-a", version, initial, {}, run_limit=12
    )
    assert replay_section is None
    with pytest.raises(Conflict, match="run_scope_changed"):
        await runtime.claim(store, actor, "profile-b", version, initial, {}, run_limit=12)

    admitted = await asyncio.gather(
        *(
            runtime.reserve_paid_call(store, initial.run_id, section, 32, 2400, "deepseek-flash")
            for _ in range(18)
        )
    )
    assert len({call for call in admitted if call is not None}) == 16
    # A missing provider result never releases its previously reserved slot.
    assert not await runtime.reserve_paid_call(
        store, initial.run_id, section, 32, 2400, "deepseek-flash"
    )
    async with store.sessions() as db:
        run = await db.get(runtime.SupervisorRun, initial.run_id)
        assert set(run.receipts["_direct_call_ids"]) == {
            str(call) for call in admitted if call is not None
        }
        assert run.receipts["_direct_budget"] == {
            "requests": 16,
            "input_bytes": 512,
            "max_output_tokens": 38400,
        }


async def test_direct_run_stops_after_a_terminal_step_failure(store):
    actor = uuid4()
    initial = runtime.Execution[str](
        run_id=uuid4(),
        done=False,
        steps=[
            runtime.Step(section="grammar", state="pending"),
            runtime.Step(section="definitions", state="pending"),
        ],
    )
    version = "entry-assistant:fail-stop-test"
    state, section, _ = await runtime.claim(
        store, actor, "profile", version, initial, {}, run_limit=12
    )
    assert section == "grammar"
    run = runtime.Execution[str].model_validate(state)
    run.steps[0].state = "failed"
    result = await runtime.finish(store, run, run.steps[0], {})
    assert result["done"]
    assert result["steps"][1]["error"] == "earlier_step_failed"
    _, next_section, _ = await runtime.claim(
        store, actor, "profile", version, initial, {}, run_limit=12
    )
    assert next_section is None
