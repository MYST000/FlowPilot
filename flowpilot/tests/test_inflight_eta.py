"""A waiting consumer inherits the current execution's ETA across both HTTP paths."""

import asyncio
from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta

import httpx
import pytest
from cryptography.fernet import Fernet
from reuse_support import observation, registry, request
from test_context import _policy

from flowpilot.app import create_app
from flowpilot.config import InferenceInstance, Settings
from flowpilot.protocol import ToolTelemetryEvent
from flowpilot.reuse.contracts import canonical_json, digest


@pytest.fixture
async def runtime(tmp_path, monkeypatch):
    class Clock(datetime):
        wall = datetime.now(UTC)

        @classmethod
        def now(cls, tz=None):
            return cls.wall.astimezone(tz)

    for module in ("app", "reuse.controller", "scheduling.resolution"):
        monkeypatch.setattr(f"flowpilot.{module}.datetime", Clock)
    app = create_app(
        Settings(
            instances=(InferenceInstance("engine", "http://unused"),),
            trace_path=tmp_path / "trace.jsonl",
            require_ingress_auth=False,
            reuse_enabled=True,
            reuse_cache_path=tmp_path / "reuse.sqlite",
            reuse_deployment_id="test",
            web_tool_registry=(registry(),),
            dcs_enabled=True,
            dcs_wal_path=tmp_path / "dcs.sqlite",
            dcs_encryption_key=Fernet.generate_key().decode(),
        )
    )
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://flowpilot"
        ) as client:
            yield app.state, client, Clock


async def checked(response):
    response = await response
    assert response.is_success, response.text
    return response.json()


async def record(state, identity):
    (value,) = await state.tool_resolutions.get_for_line(
        identity.job_id, identity.line_id, identity.tail_request_id
    )
    return value


async def start_leader(
    state, client, client_time, line="producer", *, predict_first=False
):
    leader = await request(state.reuse, line, action="action-" + line)
    decision = await checked(
        client.post("/flowpilot/v1/reuse/resolve", json=leader.model_dump(mode="json"))
    )
    assert decision["decision"] == "sync_and_execute_as_leader"
    start = ToolTelemetryEvent(
        **leader.identity.model_dump(),
        request_id="request-" + line,
        conversation_id=line,
        context_epoch=1,
        attempt=1,
        execution_attempt=1,
        tool_name=leader.tool_name,
        tool_class="web",
        event_kind="start",
        sequence=1,
        event_id="start-" + line,
        observed_at=client_time,
        reuse_receipt_version="flowpilot-execution-v1",
        **{
            key: decision[key]
            for key in (
                "binding_id",
                "input_digest",
                "adapter_id",
                "adapter_version",
                "result_schema_version",
                "executor_kind",
            )
        },
    )
    if predict_first:
        await predict(state, start)
    await checked(
        client.post("/flowpilot/v1/events/tools", json=start.model_dump(mode="json"))
    )
    return leader, start


async def predict(state, start):
    # Feed the exact production predictor sink interface with a controlled q50.
    async def current():
        return True

    value = await record(state, start)
    assert await state.tool_resolutions.apply_duration_estimate(
        start,
        expected_version=value.version,
        duration_ms=12000,
        quantile="q50",
        is_current=current,
    )


@asynccontextmanager
async def delay_one_observed_poll(service, deferred, poll, monkeypatch):
    """Hold an already observed WAIT before it reaches the resolution store."""
    method = "poll_deferred" if deferred else "poll"
    original = getattr(service, method)
    observed = asyncio.Event()
    release = asyncio.Event()

    async def delay_first(*args, **kwargs):
        decision = await original(*args, **kwargs)
        if not observed.is_set():
            observed.set()
            await release.wait()
        return decision

    with monkeypatch.context() as local:
        local.setattr(service, method, delay_first)
        pending_poll = asyncio.create_task(poll())
        try:
            await asyncio.wait_for(observed.wait(), timeout=2)
            yield
        finally:
            release.set()
            await pending_poll


@pytest.mark.parametrize("deferred", [False, True], ids=["sdk", "dcs"])
@pytest.mark.parametrize(
    "prediction_time", ["before-start", "before-match", "after-match"]
)
async def test_follow_current_execution_until_publication(
    runtime, deferred, prediction_time, monkeypatch
):
    state, client, clock = runtime
    base = clock.wall
    # Producer timestamps may use a different wall clock. ETA ages at the server.
    leader, start = await start_leader(
        state,
        client,
        base - timedelta(seconds=60),
        predict_first=prediction_time == "before-start",
    )
    binding = "/flowpilot/v1/reuse/bindings/" + start.binding_id
    follower = await request(state.reuse, "consumer", action="action-consumer")
    body = follower.model_dump(mode="json")
    if deferred:
        grant = await state.dcs.grant(
            _policy(
                job_id="job",
                line_id="consumer",
                base_context_cursor="root",
                allowed_tool_names=(follower.tool_name,),
            )
        )
        reference = {
            key: grant[key]
            for key in (
                "job_id",
                "line_id",
                "context_epoch",
                "lease_id",
                "base_context_cursor",
                "delta_digest",
            )
        }
        body = {"reuse": body, "delegation": reference}

    async def poll():
        if deferred:
            return await checked(
                client.post(
                    "/flowpilot/v1/dcs/reuse/bindings/poll",
                    json={**body, "binding_id": start.binding_id},
                )
            )
        return await checked(client.get(binding, params=follower.identity.model_dump()))

    async def projection():
        identity = follower.identity
        return await state.projection_calculator.for_line(
            identity.job_id, identity.line_id, now=clock.wall
        )

    if prediction_time == "before-match":
        await predict(state, start)
    clock.wall = base + timedelta(seconds=3)
    prefix = "/flowpilot/v1/dcs" if deferred else "/flowpilot/v1"
    joined = await checked(client.post(prefix + "/reuse/resolve", json=body))
    assert joined["decision"] in {
        "wait_and_sync_reused_result",
        "defer_wait_for_inflight",
    }
    if prediction_time == "after-match":
        assert joined.get("leader_estimated_remaining_ms") is None
        assert (await record(state, follower.identity)).ready_at_estimate is None
        async with delay_one_observed_poll(state.reuse, deferred, poll, monkeypatch):
            await predict(state, start)
            joined = await poll()
    assert joined["leader_estimated_remaining_ms"] == pytest.approx(9000)
    initial = await record(state, follower.identity)
    assert initial.status == "waiting"
    assert initial.ready_at_estimate == base + timedelta(seconds=12)
    projected = await projection()
    assert not projected.ready and projected.t_need == initial.ready_at_estimate

    clock.wall = base + timedelta(seconds=10)
    await checked(
        client.post(
            binding + "/progress",
            json={
                "binding_id": start.binding_id,
                "identity": leader.identity.model_dump(mode="json"),
                "sequence": 1,
                "observed_at": (base + timedelta(days=1)).isoformat(),
            },
        )
    )
    for _ in range(2):
        pending = await poll()
        assert pending["leader_estimated_remaining_ms"] == pytest.approx(2000)
        assert (await record(state, follower.identity)).version == initial.version
    clock.wall = base + timedelta(seconds=13)
    expired_prediction = await poll()
    assert expired_prediction.get("result") is None
    assert expired_prediction.get("leader_estimated_remaining_ms") is None
    assert expired_prediction["decision"] == pending["decision"]
    assert (await record(state, follower.identity)).status == "waiting"
    assert not (await projection()).ready

    result = observation()
    size = len(canonical_json(result).encode())
    finish = start.model_copy(
        update={
            "event_id": "finish-producer",
            "sequence": 2,
            "event_kind": "finish",
            "observed_at": start.observed_at + timedelta(seconds=13),
            "measured_latency_ms": 13000,
            "result_digest": digest(result),
            "result_size_bytes": size,
        }
    )
    await checked(
        client.post(
            "/flowpilot/v1/events/tools",
            json=finish.model_dump(mode="json", warnings=False),
        )
    )
    assert (await poll()).get("result") is None
    async with delay_one_observed_poll(state.reuse, deferred, poll, monkeypatch):
        await checked(
            client.post(
                binding + "/result",
                json={
                    "binding_id": start.binding_id,
                    "identity": leader.identity.model_dump(mode="json"),
                    "result": result,
                    "result_digest": digest(result),
                    "result_size_bytes": size,
                    "input_digest": start.input_digest,
                    "result_schema_version": start.result_schema_version,
                    "start_event_id": start.event_id,
                    "finish_event_id": finish.event_id,
                    "execution_attempt": 1,
                },
            )
        )
        assert (await poll())["result"] == result
    arrived = await record(state, follower.identity)
    assert arrived.status == "ready"
    assert arrived.resolution == "inflight_follower"
    assert arrived.duration_estimate_ms == 0
    assert (await projection()).ready


async def test_new_binding_cannot_inherit_failed_producers_eta(runtime):
    state, client, clock = runtime
    old, event = await start_leader(state, client, clock.wall)
    await predict(state, event)
    failed = event.model_copy(
        update={
            "sequence": 2,
            "event_id": "failed-producer",
            "event_kind": "fail",
            "error_class": "TimeoutError",
        }
    )
    await checked(
        client.post(
            "/flowpilot/v1/events/tools",
            json=failed.model_dump(mode="json", warnings=False),
        )
    )
    await checked(
        client.post(
            f"/flowpilot/v1/reuse/bindings/{event.binding_id}/fail",
            json={
                "binding_id": event.binding_id,
                "identity": old.identity.model_dump(mode="json"),
                "error_class": "TimeoutError",
            },
        )
    )
    _, replacement = await start_leader(state, client, clock.wall, "replacement")
    assert replacement.binding_id != event.binding_id
    follower = await request(state.reuse, "consumer", action="consumer-action")
    joined = await checked(
        client.post(
            "/flowpilot/v1/reuse/resolve", json=follower.model_dump(mode="json")
        )
    )
    assert joined["binding_id"] == replacement.binding_id
    assert joined["decision"] == "wait_and_sync_reused_result"
    assert joined.get("leader_estimated_remaining_ms") is None
