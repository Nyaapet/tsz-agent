from uuid import uuid4

import httpx
import pytest
from alembic.migration import MigrationContext
from alembic.operations import Operations
from alembic.script import ScriptDirectory
from pydantic import SecretStr, ValidationError
from sqlalchemy import text

from tsz_agent import worker
from tsz_agent.app import create_app
from tsz_agent.clients.tsz import TszClient
from tsz_agent.config import Settings
from tsz_agent.schemas import CreateRun, ModelSelection
from tsz_agent.storage import ModelSetting, Run, Store

DIRECT = {"source": "direct", "provider_id": "deepseek", "model_id": "deepseek-flash"}
ACCOUNT = {"source": "chatgpt", "provider_id": "oaiapp_fixture", "model_id": "fixture-model"}
RETIRED = {"source": "opencode", "provider_id": "provider", "model_id": "model/one"}


def test_retired_free_model_cannot_enable_paid_entry_assistant(settings):
    config = settings.model_dump(by_alias=True)
    config.update(supervisor_enabled=True, DEEPSEEK_API_KEY=SecretStr("fixture-key"))
    with pytest.raises(ValidationError, match="entry_assistant_model"):
        Settings(**{**config, "entry_assistant_model": "deepseek-v4.1-flash-free"})


@pytest.mark.integration
async def test_selection_api_rejects_retired_source_before_probe_and_keeps_default(store, settings):
    headers = {"Authorization": "Bearer " + settings.api_token.get_secret_value()}
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(create_app(settings, store)), base_url="http://agent.test"
    ) as client:
        assert (await client.get("/v1/model-selection")).status_code == 401
        for body in (RETIRED, {**DIRECT, "api_key": "must-not-be-stored"}):
            result = await client.put("/v1/model-selection", headers=headers, json=body)
            assert result.status_code == 422 and result.json()["code"] == "invalid_request"
        assert (await client.get("/v1/model-selection", headers=headers)).json() == DIRECT


@pytest.mark.integration
@pytest.mark.parametrize(
    "selection,expected", [(RETIRED, DIRECT), (ACCOUNT, ACCOUNT), (DIRECT, DIRECT)]
)
async def test_source_migration_clears_mixed_probe_without_rewriting_supported_selection(
    store, settings, selection, expected
):
    packet = {
        "context": "old-catalog",
        "deadline": "2099-01-01T00:00:00+00:00",
        "report": {
            "batch_id": str(uuid4()),
            "state": "running",
            "models": [
                {**source, "name": source["model_id"], "enabled": True, "status": "available"}
                for source in (DIRECT, RETIRED, ACCOUNT)
            ],
        },
    }
    async with store.sessions.begin() as session:
        session.add(ModelSetting(id=1, selection=selection, probe_report=packet))

    def migrate(connection):
        script = ScriptDirectory("migrations")
        revision = script.get_revision("0013_model_sources")
        with Operations.context(MigrationContext.configure(connection)):
            revision.module.upgrade()

    async with store.engine.begin() as connection:
        await connection.run_sync(migrate)

    assert await store.probe_packet() is None
    headers = {"Authorization": "Bearer " + settings.api_token.get_secret_value()}
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(create_app(settings, store)), base_url="http://agent.test"
    ) as client:
        assert (await client.get("/v1/model-selection", headers=headers)).json() == expected
        report = (await client.get("/v1/model-probes", headers=headers)).json()
        assert report["state"] == "idle"
        assert [(m["source"], m["status"]) for m in report["models"]] == [("direct", "unverified")]
    run = await store.create(CreateRun(external_request_id=uuid4()), uuid4())
    assert run.usage.model == ModelSelection.model_validate(expected).usage_model()


@pytest.mark.integration
async def test_worker_stops_retired_retry_before_dispatch_and_preserves_ledger(store, settings):
    body, key = CreateRun(external_request_id=uuid4()), uuid4()
    run = await store.create(body, key)
    pinned = "opencode/provider/model/one"
    async with store.sessions.begin() as session:
        row = await session.get(Run, run.id)
        row.usage = {**row.usage, "model": pinned}
    lease = await store.claim(60, 3)
    call_id = uuid4()
    await store.reserve_model_call(run.id, lease.lease_token, call_id, 16, 4, 6000)
    usage = await store.record_model_usage(run.id, call_id, 11, 6)
    async with store.sessions.begin() as session:
        await session.execute(
            text("UPDATE agent_runs SET lease_until=now()-interval '1 second' WHERE id=:id"),
            {"id": run.id},
        )
    before = await store.model_cost_ledger(1, 10, run.id)
    assert before.ledger.items[0].model == pinned and before.cost_summary.unknown_calls == 1

    settings = settings.model_copy(update={"deepseek_api_key": SecretStr("fixture-key")})
    async with httpx.AsyncClient(
        base_url="http://tsz.test", transport=httpx.MockTransport(lambda _: httpx.Response(403))
    ) as http:
        assert await worker.run_once(settings, store, TszClient(http))
    failed = await store.create(body, key)
    assert failed.state == "failed" and failed.error_code == "model_unsupported"
    assert failed.usage == usage
    assert await store.model_cost_ledger(1, 10, run.id) == before


@pytest.mark.integration
async def test_selection_persists_and_only_affects_new_jobs(store, settings):
    old_body, key = CreateRun(external_request_id=uuid4()), uuid4()
    old = await store.create(old_body, key)
    selection = ModelSelection(source="chatgpt", provider_id="provider", model_id="model/one")
    await store.set_model_selection(selection)
    fresh = Store(settings.database_url.get_secret_value())
    try:
        assert await fresh.model_selection() == selection
        assert (
            (await fresh.create(old_body, key)).usage.model == old.usage.model == "deepseek-flash"
        )
        new = await fresh.create(CreateRun(external_request_id=uuid4()), uuid4())
        assert new.usage.model == "chatgpt/provider/model/one"
        await fresh.set_model_selection(ModelSelection())
        assert (await fresh.get(new.id)).usage.model == new.usage.model
    finally:
        await fresh.close()
