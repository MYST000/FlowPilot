"""Policy/IPC contract tests; GPU transfer execution has separate native tests."""

import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace as NS

import httpx
import pytest

from flowpilot.scheduling.embedded_retention import NativeKVControlClient
from flowpilot.scheduling.retention_policy import (
    Capabilities,
    PrefixObservation,
    RetentionConfig,
)
from flowpilot.scheduling.wait_feedback import QueueWaitEstimate


def load_source(name, relative):
    path = Path(__file__).resolve().parents[2] / "vllm/vllm" / relative
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


# Load the real lightweight protocol and policy sources without running vLLM's
# GPU package bootstrap. These are unit tests, not a native-engine boot test.
_names = ["vllm.v1.kv_control.errors", "vllm.v1.kv_control.protocol"]
_previous = {name: sys.modules.get(name) for name in _names}
try:
    load_source(_names[0], "v1/kv_control/errors.py")
    _protocol = load_source(_names[1], "v1/kv_control/protocol.py")
    native = load_source(
        "flowpilot_native_retention_tested", "v1/flowpilot/retention.py"
    )
    CallBinding = _protocol.CallBinding
finally:
    for _name, _value in _previous.items():
        if _value is None:
            sys.modules.pop(_name, None)
        else:
            sys.modules[_name] = _value
inference_config_hash = load_source(
    "flowpilot_native_identity_tested", "v1/kv_control/identity.py"
).inference_config_hash


class Receipt:
    def __init__(self, value):
        self.value = value
        self.status = value["status"]

    def model_dump(self, **kwargs):
        return dict(self.value)


class Control:
    """Finite native-control double; never claims to copy or recover KV."""

    def __init__(self):
        self.identity = NS(engine_epoch="engine-1")
        self.binding = CallBinding(
            owner_scope="flowpilot-local",
            job_id="job",
            line_id="line",
            request_id="request",
            llm_call_id="call",
            attempt=0,
            context_epoch=0,
        )
        self.descriptor = NS(
            handle=NS(binding=self.binding, expires_at_monotonic=1000.0),
            invalidated=False,
            policy_version=0,
            policy=None,
        )
        self.pool = NS(get_num_free_blocks=lambda: 1024, num_gpu_blocks=4097)
        self.headroom = 1024
        self.descriptors = {"descriptor": self.descriptor}
        self.commands = []
        self.status_value = "APPLIED"

    def free_capacity(self):
        return {"free": 1024, "headroom": self.headroom}

    def keep_exclusive_blocks(self, descriptor_id):
        return 16

    def _get(self, descriptor_id, owner, epoch):
        assert descriptor_id == "descriptor"
        assert owner == self.binding.owner_scope
        assert epoch == self.identity.engine_epoch
        return self.descriptor

    def query(self, request):
        return PrefixObservation(
            schema_version=1,
            descriptor_id="descriptor",
            engine_epoch="engine-1",
            state_version=1,
            event_seq=1,
            prefix_token_count=200,
            gpu_ready_tokens=100,
            recoverable_tokens=160,
            lookup_state="COMPLETE",
            reuse_basis="DESCRIPTOR_ONLY",
        )

    def capabilities(self):
        return Capabilities(
            schema_version=1,
            engine={"engine_epoch": "engine-1"},
            descriptor_query=True,
            gpu_retention_preference=True,
            cpu_backed_eviction_preference=True,
            safe_direct_drop=True,
            cpu_store=True,
            engine_cpu_reuse=True,
            restore_cost_estimate=False,
            continuation_proof=False,
        )

    def apply(self, command):
        self.commands.append(command)
        self.descriptor.policy_version = command.policy_version
        self.descriptor.policy = command
        return Receipt(
            {
                "schema_version": 1,
                "descriptor_id": command.descriptor_id,
                "owner_scope": command.owner_scope,
                "engine_epoch": command.expected_engine_epoch,
                "applied_policy_version": command.policy_version,
                "idempotency_key": command.idempotency_key,
                "status": self.status_value,
                "operation_id": f"op-{len(self.commands)}",
                "action": command.action.value,
                "action_id": command.action_id,
                "skipped_reasons": {},
            }
        )

    def status(self, query, *, run_maintenance=True):
        return Receipt(
            {
                "status": self.status_value,
                "operation_id": query.operation_id,
                "action": self.commands[-1].action.value,
                "action_id": self.commands[-1].action_id,
                "skipped_reasons": {},
            }
        )


@pytest.fixture
def runtime(monkeypatch):
    clock = [100.0]
    control = Control()
    queue = [8000.0]
    scheduler = NS(
        kv_control=control,
        flowpilot_admission=NS(
            queue_wait_estimate=lambda: QueueWaitEstimate(
                estimate_ms=queue[0],
                source="engine_measured",
                sample_count=2,
                observed_at_monotonic=clock[0],
            )
        ),
    )
    runtime = native.EngineRetentionRuntime(
        scheduler,
        RetentionConfig(enabled=True, headroom_keep=False),
        None,
        load_snapshot=lambda scheduler, control: None,
        clock=lambda: clock[0],
    )
    return runtime, control, clock, queue


def demand(control, clock, **updates):
    return {
        "binding": control.binding.model_dump(),
        "descriptor_id": "descriptor",
        "expected_engine_epoch": control.identity.engine_epoch,
        "tail_version": 2,
        "phase": "READY",
        "tool_gap_seconds": 0,
        "observed_at_monotonic": clock[0],
        **updates,
    }


def test_hit_uses_engine_queue_and_freezes_first_decision(runtime):
    engine, control, clock, queue = runtime
    first = engine.update(demand(control, clock))
    assert first["decision_inputs"]["retention_window_seconds"] == 8.0
    assert (
        first["decision_inputs"]["queue_wait_estimate"]["source"] == "engine_measured"
    )
    assert first["decision"]["action"] == "OFFLOAD"
    queue[0] = 0
    second = engine.update(demand(control, clock, tool_gap_seconds=0.1))
    assert second["decision"] == first["decision"]
    assert second["decision_inputs"] == first["decision_inputs"]
    assert len(control.commands) == 1


def test_terminal_release_does_not_rewrite_frozen_placement(runtime):
    engine, control, clock, _ = runtime
    first = engine.update(demand(control, clock))
    second = engine.update(demand(control, clock, terminal=True, phase="TERMINAL"))
    assert second["decision"] == first["decision"]
    assert second["receipt"]["action"] == "DROP"
    assert second["terminal_cleanup"] is True
    engine.update(demand(control, clock, terminal=True))
    assert [c.action.value for c in control.commands] == ["OFFLOAD", "DROP"]


def test_partial_offload_retries_same_action_only_after_interval(runtime):
    engine, control, clock, queue = runtime
    control.status_value = "PARTIAL"
    first = engine.update(demand(control, clock))
    queue[0] = 0
    engine.update(demand(control, clock))
    assert len(control.commands) == 1
    clock[0] += 2
    retried = engine.update(demand(control, clock))
    assert len(control.commands) == 2
    assert all(c.action.value == "OFFLOAD" for c in control.commands)
    assert retried["decision_inputs"] == first["decision_inputs"]


def test_local_monotonic_fact_age_reduces_tool_gap(runtime):
    engine, control, clock, _ = runtime
    result = engine.update(
        demand(control, clock, tool_gap_seconds=2, observed_at_monotonic=99.5)
    )
    assert result["decision_inputs"]["tool_gap_seconds"] == 1.5
    assert result["decision_inputs"]["retention_window_seconds"] == 9.5


def test_new_native_call_invalidates_previous_response_demand(runtime):
    engine, control, clock, _ = runtime
    control.descriptor.invalidated = True
    with pytest.raises(native.KVControlError, match="STALE_RETENTION_DEMAND"):
        engine.update(demand(control, clock))
    assert not control.commands
    assert not engine.records


def test_terminal_respects_direct_drop_capability(runtime):
    engine, control, clock, _ = runtime
    caps = control.capabilities().model_copy(update={"safe_direct_drop": False})
    control.capabilities = lambda: caps
    result = engine.update(demand(control, clock, terminal=True, phase="TERMINAL"))
    assert result["decision"]["action"] is None
    assert not control.commands


@pytest.mark.parametrize(
    "change,reason",
    [
        ({"observed_at_monotonic": 80}, "RETENTION_DEMAND_EXPIRED"),
        ({"expected_engine_epoch": "old"}, "STALE_ENGINE_EPOCH"),
    ],
)
def test_invalid_initial_facts_cannot_choose_or_apply(runtime, change, reason):
    engine, control, clock, _ = runtime
    with pytest.raises(native.KVControlError, match=reason):
        engine.update(demand(control, clock, **change))
    assert not control.commands
    assert not engine.records


def test_version_conflict_and_epoch_invalidation(runtime):
    engine, control, clock, _ = runtime
    engine.update(demand(control, clock))
    with pytest.raises(native.KVControlError, match="RETENTION_VERSION_CONFLICT"):
        engine.update(demand(control, clock, tail_version=3))
    control.identity.engine_epoch = "new-epoch"
    engine.poll()
    assert not engine.records


def test_uncertain_native_apply_reuses_command_identity(runtime):
    engine, control, clock, _ = runtime
    original = control.apply
    failed = [False]

    def interrupted(command):
        result = original(command)
        if not failed[0]:
            failed[0] = True
            raise RuntimeError("completion interrupted")
        return result

    control.apply = interrupted
    with pytest.raises(RuntimeError, match="completion interrupted"):
        engine.update(demand(control, clock))
    assert engine.records["descriptor"].pending_command is not None
    engine.update(demand(control, clock))
    assert len(control.commands) == 2
    assert control.commands[0] == control.commands[1]
    assert engine.records["descriptor"].pending_command is None


@pytest.mark.asyncio
@pytest.mark.parametrize("early", [False, True])
@pytest.mark.parametrize("later_ready", [False, True])
async def test_collector_sends_facts_and_records_engine_decision(
    runtime, monkeypatch, early, later_ready
):
    import asyncio
    from unittest.mock import AsyncMock

    from flowpilot.observability.trace import InMemoryTraceSink, TraceRecorder
    from flowpilot.protocol import RequestIdentity
    from flowpilot.scheduling import embedded_retention, retention

    engine, control, clock, _ = runtime
    if later_ready:
        engine.config = RetentionConfig(enabled=True)
    monkeypatch.setattr(embedded_retention, "monotonic", lambda: clock[0])
    monkeypatch.setattr(retention, "monotonic", lambda: clock[0])
    monkeypatch.setattr(
        retention,
        "choose_retention",
        lambda **kwargs: pytest.fail("frontend must not select the retention action"),
    )
    identity = RequestIdentity(
        job_id="job",
        line_id="line",
        request_id="request",
        tail_request_id="tail",
        llm_call_id="call",
        attempt=1,
        expected_tail_version=1,
        context_epoch=1,
        context_sequence=0,
        base_context_cursor="cursor",
        context_digest="a" * 64,
        conversation_id="conversation",
    )
    control.binding = control.binding.model_copy(
        update={"attempt": 1, "context_epoch": 1}
    )
    control.descriptor.handle.binding = control.binding
    frontier = NS(
        line_snapshot=AsyncMock(
            return_value={
                "version": 2,
                "tail_request_id": "tail",
                "llm_call_id": "call",
                "phase": "BLOCKED" if later_ready else "READY",
            }
        )
    )
    projections = NS(
        for_line=AsyncMock(return_value=NS(ready=not later_ready, t_need=None)),
        validate_current=AsyncMock(return_value=True),
    )
    calls = []

    async def utility(method, payload):
        assert method == "flowpilot_retention_update"
        calls.append(payload["inputs_pending"])
        return engine.update(payload)

    async with httpx.AsyncClient() as unused_client:
        sink = InMemoryTraceSink()
        collector = embedded_retention.EngineRetentionController(
            unused_client,
            "http://unused.invalid",
            RetentionConfig(enabled=True),
            frontier,
            projections,
            TraceRecorder(sink),
            utility_call=utility,
        )
        collector._engine_epoch = "engine-1"
        collector.capabilities = control.capabilities()
        source = retention._Source(identity, 2, "descriptor", "engine-1", 1000.0)
        collector._register_source(source)
        try:
            if early:
                source.inputs = retention._ResponseInputs(
                    {"tool"}, asyncio.Event(), None
                )
                await collector._refresh_source(source, None)
                await collector._refresh_source(source, None)
                assert calls == [True]
                assert source.decision is None
                assert [command.action.value for command in control.commands] == [
                    "KEEP"
                ]
                projections.for_line.assert_not_awaited()
                source.inputs.ready = True
            await collector._refresh_source(source, None)
            assert source.decision_inputs["decision_owner"] == "engine_core"
            assert calls == ([True, False] if early else [False])
            assert source.last_status == "APPLIED"
            if later_ready:
                assert source.decision.action == "KEEP"
                assert source.retention_window_seconds is None
                clock[0] += 0.1
                # A cache hit can be available before the SDK advances its
                # BLOCKED tail. Use the same callback as the tool result path.
                projections.for_line.return_value = NS(ready=True, t_need=None)
                collector.tool_resolved(
                    NS(
                        job_id="job",
                        line_id="line",
                        llm_call_id="call",
                        tool_call_id="tool",
                    )
                )
                await collector._event_refresh_task
                ranked = engine.records["descriptor"]
                assert ranked.phase == "READY"
                assert ranked.reuse_deadline == pytest.approx(clock[0] + 8.0)
                assert control.descriptor.policy_version == 1
                assert (
                    sum(r["event_type"] == "kv_policy_receipt" for r in sink.records)
                    == 1
                )
            else:
                assert source.decision.action == "OFFLOAD"
                assert source.retention_window_seconds == 8.0
                assert source.policy_version == (2 if early else 1)
        finally:
            await collector.close()


@pytest.mark.asyncio
async def test_native_control_routes_to_existing_utility_transport():
    calls = []

    async def utility(method, *args):
        calls.append((method, args))
        return {"schema_version": 1}

    client = NativeKVControlClient(utility)
    await client.call("/capabilities")
    await client.call("/retention/update", {"descriptor_id": "d"})
    assert calls == [
        ("kv_control_capabilities", ()),
        ("flowpilot_retention_update", ({"descriptor_id": "d"},)),
    ]


@pytest.mark.asyncio
async def test_native_control_surfaces_expired_descriptor():
    async def utility(*args):
        return {"kv_control_error": "DESCRIPTOR_EXPIRED"}

    with pytest.raises(httpx.HTTPStatusError) as error:
        await NativeKVControlClient(utility).call("/query", {})
    assert error.value.response.status_code == 410


@pytest.mark.asyncio
async def test_native_control_preserves_retry_contract_on_utility_failure():
    async def utility(*args):
        raise RuntimeError("engine utility failed")

    with pytest.raises(httpx.TransportError, match="kv_control_capabilities"):
        await NativeKVControlClient(utility).call("/capabilities")


@pytest.mark.asyncio
async def test_native_capability_timeout_remains_recoverable():
    import asyncio

    from flowpilot.observability.trace import InMemoryTraceSink, TraceRecorder
    from flowpilot.scheduling.embedded_retention import EngineRetentionController

    blocked = True

    async def utility(*args):
        if blocked:
            await asyncio.Event().wait()
        return Control().capabilities().model_dump()

    async with httpx.AsyncClient() as unused_client:
        controller = EngineRetentionController(
            unused_client,
            "http://unused.invalid",
            RetentionConfig(enabled=True, timeout_seconds=0.01),
            None,
            None,
            TraceRecorder(InMemoryTraceSink()),
            utility_call=utility,
        )
        try:
            await controller.negotiate()
            assert controller.status == "unavailable"
            assert controller._last_error == "ReadTimeout"
            blocked = False
            await controller.negotiate()
            assert controller.status == "supported"
        finally:
            await controller.close()


def test_policy_config_does_not_make_calibration_identity_circular():
    class Config:
        additional_config = {
            "kv_control": {"enabled": True},
            "flowpilot": {
                "admission": {"cost_model": {"engine_identity_digest": "expected"}}
            },
        }

        def compute_hash(self):
            return repr(self.additional_config)

    config = Config()
    assert inference_config_hash(config) == repr({"kv_control": {"enabled": True}})
    assert "flowpilot" in config.additional_config
