"""Exercise the engine policy without importing CUDA or loading a model."""

from __future__ import annotations

import importlib.util
import sys
from collections import deque
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace

import pytest

from flowpilot.scheduling.admission import AdmissionConfig
from flowpilot.scheduling.cost import OfflineCostModel, RequestWork


def load_source(name, relative):
    path = Path(__file__).resolve().parents[2] / "vllm/vllm" / relative
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


NativeAdmissionPolicy = load_source(
    "flowpilot_native_admission_tested", "v1/flowpilot/scheduling.py"
).NativeAdmissionPolicy


class Queue(deque):
    def add_request(self, request):
        self.append(request)

    def remove_requests(self, requests):
        ids = {id(request) for request in requests}
        remaining = [request for request in self if id(request) not in ids]
        self.clear()
        self.extend(remaining)


def request(name, *, status="WAITING", preemptions=0):
    return SimpleNamespace(
        request_id=name,
        status=SimpleNamespace(name=status),
        num_preemptions=preemptions,
        num_stale_output_tokens=0,
        num_prompt_tokens=100,
        sampling_params=None,
        block_hashes=["content-hash"],
    )


def scheduler():
    return SimpleNamespace(
        policy=SimpleNamespace(value="fcfs"),
        waiting=Queue(),
        skipped_waiting=Queue(),
        running=[],
        kv_control=None,
        kv_cache_manager=SimpleNamespace(
            block_pool=SimpleNamespace(get_num_free_blocks=lambda: 10),
            watermark_blocks=0,
        ),
        num_waiting_for_streaming_input=0,
        pause_state=SimpleNamespace(name="UNPAUSED"),
    )


def policy(*, enabled=True, selected_policy="wait_cost"):
    owner = scheduler()
    now = [100.0]
    value = NativeAdmissionPolicy(
        owner,
        AdmissionConfig(enabled=enabled, policy=selected_policy),
        clock=lambda: now[0],
    )
    return value, owner, now


def enqueue(value, owner, req, *, skipped=False):
    value.on_enqueue(req)
    (owner.skipped_waiting if skipped else owner.waiting).append(req)


def names(queue):
    return [req.request_id for req in queue]


def set_costs(value, costs):
    value._observe_work = lambda req, _load, _now: RequestWork(
        cost_seconds=costs[req.request_id],
        cost_basis="unknown:measurement_missing"
        if costs[req.request_id] is None
        else "calibrated:test",
    )


def test_wait_minus_cost_ranks_across_both_native_containers_and_is_time_invariant():
    value, owner, now = policy()
    a, b, c = [request(name) for name in "ABC"]
    enqueue(value, owner, a)
    now[0] += 1
    enqueue(value, owner, b, skipped=True)
    now[0] += 1
    enqueue(value, owner, c)
    set_costs(value, {"A": 5, "B": 10, "C": 0})
    value.reorder_waiting()
    assert names(owner.skipped_waiting) + names(owner.waiting) == ["C", "A", "B"]
    now[0] += 900
    value.reorder_waiting()
    assert names(owner.skipped_waiting) + names(owner.waiting) == ["C", "A", "B"]
    assert value.snapshot()["last_sweep"]["ordering_basis"] == "wait_cost"


def test_any_unknown_cost_makes_whole_snapshot_fifo_then_recovers():
    value, owner, now = policy()
    for name in "ABC":
        enqueue(value, owner, request(name), skipped=name == "C")
        now[0] += 1
    set_costs(value, {"A": 500, "B": None, "C": 0})
    value.reorder_waiting()
    assert names(owner.skipped_waiting) + names(owner.waiting) == ["A", "B", "C"]
    assert value.snapshot()["last_sweep"]["ordering_basis"] == "fifo:cost_unknown"
    set_costs(value, {"A": 500, "B": 10, "C": 0})
    value.reorder_waiting()
    assert names(owner.skipped_waiting) + names(owner.waiting) == ["C", "B", "A"]


def test_equal_keys_use_engine_enqueue_sequence():
    value, owner, now = policy()
    enqueue(value, owner, request("first"))
    now[0] += 1
    enqueue(value, owner, request("second"), skipped=True)
    set_costs(value, {"first": 1, "second": 0})
    value.reorder_waiting()
    assert names(owner.skipped_waiting) + names(owner.waiting) == ["first", "second"]


def test_resumed_requests_keep_native_positions_and_are_not_costed():
    value, owner, _ = policy()
    resumed = request("resumed", status="PREEMPTED", preemptions=1)
    restored = request("restored")
    enqueue(value, owner, resumed, skipped=True)
    value.on_admitted(resumed)
    enqueue(value, owner, restored)
    value.on_admitted(restored)
    enqueue(value, owner, request("expensive"))
    enqueue(value, owner, request("cheap"))
    set_costs(value, {"expensive": 50, "cheap": 0})
    value.reorder_waiting()
    assert names(owner.skipped_waiting) == ["resumed"]
    assert names(owner.waiting) == ["restored", "cheap", "expensive"]


def test_completed_grammar_enters_same_full_snapshot():
    value, owner, _ = policy()
    grammar = request("grammar", status="WAITING_FOR_STRUCTURED_OUTPUT_GRAMMAR")
    enqueue(value, owner, grammar, skipped=True)
    enqueue(value, owner, request("ready"))
    owner._try_promote_blocked_waiting_request = lambda req: setattr(
        req.status, "name", "WAITING"
    )
    set_costs(value, {"grammar": 50, "ready": 0})
    value.reorder_waiting()
    assert names(owner.skipped_waiting) + names(owner.waiting) == ["ready", "grammar"]


def test_h2d_admission_is_sampled_once_before_recovery_and_cancellation_is_separate():
    value, owner, now = policy()
    cpu = request("cpu")
    cancelled = request("cancelled")
    enqueue(value, owner, cpu)
    enqueue(value, owner, cancelled)
    now[0] += 0.25
    value.on_admitted(cpu)
    cpu.status.name = "WAITING_FOR_REMOTE_KVS"
    now[0] += 5
    cpu.status.name = "WAITING"
    value.on_admitted(cpu)  # Actual GPU scheduling after H2D must not resample.
    cancelled.status.name = "FINISHED_ABORTED"
    value.on_finished(cancelled)
    value.on_finished(cancelled)
    snapshot = value.snapshot()
    assert snapshot["queue_wait"]["sample_count"] == 1
    assert snapshot["queue_wait"]["estimate_ms"] == pytest.approx(250)
    assert snapshot["admitted_count"] == 1
    assert snapshot["cancelled_wait_count"] == 1
    assert snapshot["cancelled_wait_ms"] == pytest.approx(5250)


def test_unadmitted_error_does_not_count_as_cancellation_or_completed_wait():
    value, owner, _ = policy()
    req = request("invalid_grammar")
    enqueue(value, owner, req)
    req.status.name = "FINISHED_ERROR"
    value.on_finished(req)
    assert value.snapshot()["cancelled_wait_count"] == 0
    assert value.snapshot()["unadmitted_terminal_count"] == 1
    assert value.queue_wait_estimate().sample_count == 0


def test_disabled_policy_preserves_native_order_but_measures_wait():
    value, owner, now = policy(enabled=False)
    a, b = request("A"), request("B")
    enqueue(value, owner, a)
    enqueue(value, owner, b, skipped=True)
    value._observe_work = lambda *_: pytest.fail("disabled policy queried cache")
    value.reorder_waiting()
    assert names(owner.skipped_waiting) + names(owner.waiting) == ["B", "A"]
    now[0] += 0.2
    value.on_admitted(a)
    assert value.queue_wait_estimate().estimate_ms == pytest.approx(200)


def test_configured_fifo_avoids_prefix_queries():
    value, owner, _ = policy(selected_policy="fifo")
    enqueue(value, owner, request("A"))
    enqueue(value, owner, request("B"), skipped=True)
    value._observe_work = lambda *_: pytest.fail("FIFO queried cache")
    value.reorder_waiting()
    assert names(owner.skipped_waiting) + names(owner.waiting) == ["A", "B"]


def test_idle_zero_and_busy_unknown_are_explicit():
    value, owner, _ = policy()
    assert value.queue_wait_estimate().estimate_ms == 0
    assert value.queue_wait_estimate().source == "engine:idle_capacity"
    owner.running.append(request("running"))
    assert value.queue_wait_estimate().estimate_ms is None
    assert value.queue_wait_estimate().source == "engine:no_samples"


def test_empty_engine_with_no_free_kv_is_not_idle_capacity():
    value, owner, _ = policy()
    owner.kv_cache_manager.block_pool.get_num_free_blocks = lambda: 0
    assert value.queue_wait_estimate().estimate_ms is None


def test_priority_and_gateway_adaptive_config_are_rejected_explicitly():
    owner = scheduler()
    owner.policy.value = "priority"
    with pytest.raises(ValueError, match="preemption"):
        NativeAdmissionPolicy(owner, AdmissionConfig(enabled=True))
    owner.policy.value = "fcfs"
    with pytest.raises(ValueError, match="adaptive credits"):
        NativeAdmissionPolicy(
            owner,
            AdmissionConfig.model_validate(
                {"limit": 128, "adaptive": {"enabled": True}}
            ),
        )


def calibration(digest="layout"):
    return OfflineCostModel.model_validate(
        {
            "source": "measured:unit",
            "version": "1",
            "measured_at": datetime.now(UTC),
            "model": "unit",
            "engine_identity_digest": digest,
            "measurement_basis": "prefill_and_transfer",
            "prefill": [{"max_context_tokens": 1000, "seconds_per_token": 0.001}],
            "restore": {"seconds_per_byte": 0.000001},
        }
    )


def test_cpu_prefix_observation_does_not_apply_restore_or_wait_for_gpu():
    value, owner, now = policy()
    value.config = AdmissionConfig(enabled=True, cost_model=calibration())
    observations = []

    def query_target(req, epoch, query_id, *, run_maintenance):
        assert run_maintenance is False
        observations.append((req, epoch, query_id))
        return SimpleNamespace(
            model_dump=lambda **_: {
                "engine_epoch": "epoch",
                "engine_identity_digest": "layout",
                "state_version": 4,
                "reuse_basis": "TARGET_REQUEST",
                "prompt_tokens": 100,
                "gpu_ready_tokens": 0,
                "recoverable_tokens": 80,
                "cpu_load_object_bytes": 1000,
            }
        )

    owner.kv_control = SimpleNamespace(
        identity=SimpleNamespace(engine_epoch="epoch"), query_target=query_target
    )
    req = request("cpu")
    work = value._observe_work(req, None, now[0])
    assert work.cost_seconds == pytest.approx(0.021)
    assert work.gpu_cost_seconds == pytest.approx(0.1)
    assert observations == [(req, "epoch", "cpu")]


def test_gpu_only_observation_uses_real_prefix_without_cpu_backend(monkeypatch):
    helper = load_source("native_identity_tested", "v1/kv_control/identity.py")
    monkeypatch.setitem(sys.modules, "vllm.v1.kv_control.identity", helper)
    value, owner, now = policy()
    queries = []
    owner.vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(model="unit", revision="1", dtype="float32"),
        parallel_config=SimpleNamespace(tensor_parallel_size=1),
        scheduler_config=SimpleNamespace(
            async_scheduling=True, enable_chunked_prefill=True
        ),
        cache_config=SimpleNamespace(mamba_cache_mode="align"),
        additional_config={},
        compute_hash=lambda: "actual-config",
    )
    owner.kv_cache_manager = SimpleNamespace(
        kv_cache_config=SimpleNamespace(
            kv_cache_groups=[
                SimpleNamespace(kv_cache_spec=SimpleNamespace(block_size=16))
            ]
        ),
        block_pool=SimpleNamespace(hash_block_size=16),
        prefix_cache_lookup_enabled=lambda _: True,
        coordinator=SimpleNamespace(
            find_longest_cache_hit=lambda hashes, limit: (
                queries.append((hashes, limit)),
                64,
                0,
            )
        ),
    )
    owner.max_num_scheduled_tokens = 1000
    owner.max_num_running_reqs = 10
    owner.max_model_len = 1000
    owner.current_step = 4
    req = request("gpu")
    observed = value._gpu_observation(req, now[0])
    value.config = AdmissionConfig(
        enabled=True, cost_model=calibration(observed["engine_identity_digest"])
    )
    work = value._observe_work(req, None, now[0])
    assert work.cost_seconds == pytest.approx(0.036)
    assert work.cpu_cost_seconds is None
    assert observed["recoverable_tokens"] is None
    assert queries == [(req.block_hashes, 99)] * 2
    req.sampling_params = SimpleNamespace(prompt_logprobs=1)
    assert value._observe_work(req, None, now[0]).cost_seconds == pytest.approx(0.1)
    assert len(queries) == 2
