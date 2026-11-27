# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Physical reference and protocol behavior using native pools, without CUDA."""

from types import SimpleNamespace

import pytest

from tests.v1.kv_connector.unit.offloading_connector.test_config import (
    _make_kv_cache_config,
    _make_mamba_hybrid_kv_cache_config,
    _make_vllm_config,
)
from tests.v1.kv_connector.unit.offloading_connector.test_scheduler import (
    _make_partial_tail_scheduler,
)
from tests.v1.kv_connector.unit.offloading_connector.utils import MockOffloadingSpec
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.common import (
    OffloadingWorkerMetadata,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.config import (
    build_offloading_config,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.scheduler import (
    OffloadingConnectorScheduler,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading_connector import (
    OffloadingConnector,
)
from vllm.sampling_params import SamplingParams
from vllm.v1.core.kv_cache_manager import KVCacheManager
from vllm.v1.core.kv_cache_utils import BlockHash, make_block_hash_with_group_id
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.kv_control.manager import BINDING_KEY, KVControlError, KVControlManager
from vllm.v1.kv_control.protocol import (
    ActionStatus,
    CallBinding,
    FinishSnapshot,
    GraceState,
    KVControlConfig,
    OperationQuery,
    PolicyRequest,
    QueryRequest,
    TelemetryRequest,
)
from vllm.v1.kv_offload.cpu.manager import CPUOffloadingManager
from vllm.v1.outputs import KVConnectorOutput
from vllm.v1.request import Request, RequestStatus

pytestmark = pytest.mark.cpu_test


def snapshot_scheduler():
    return SimpleNamespace(
        running=[],
        max_num_scheduled_tokens=2048,
        max_num_running_reqs=256,
        max_model_len=262144,
        vllm_config=SimpleNamespace(
            scheduler_config=SimpleNamespace(
                async_scheduling=True,
                enable_chunked_prefill=True,
            ),
            cache_config=SimpleNamespace(mamba_cache_mode="align"),
        ),
    )


def test_finish_snapshot_reads_real_cache_without_poll_or_extending_lifetime(
    control, monkeypatch
):
    manager, clock = control
    descriptor, blocks = finish(control)
    expected = query(manager, descriptor)
    deadlines = list(manager.deadlines)
    references = [b.ref_cnt for b in blocks]
    monkeypatch.setattr(
        manager, "poll", lambda: pytest.fail("finish must not run maintenance")
    )
    metadata = {"descriptor": descriptor.handle.model_dump(mode="json")}
    manager.attach_finish_snapshot(metadata, snapshot_scheduler())
    snapshot = FinishSnapshot.model_validate(metadata["finish_snapshot"])
    observed = snapshot.observation
    assert observed.gpu_ready_tokens == expected.gpu_ready_tokens
    assert observed.cpu_standalone_tokens == expected.cpu_standalone_tokens
    assert observed.recoverable_tokens == expected.recoverable_tokens
    assert observed.free_gpu_allocations == manager.pool.get_num_free_blocks()
    assert observed.prefill_load.decode_requests == 0
    assert observed.observed_at_monotonic == clock[0]
    assert manager.capabilities().observed_at_monotonic == clock[0]
    assert manager.deadlines == deadlines
    assert [b.ref_cnt for b in blocks] == references


def test_snapshot_failure_preserves_handle_for_query_fallback(control, monkeypatch):
    manager, _ = control
    descriptor, _ = finish(control)
    metadata = {"descriptor": descriptor.handle.model_dump(mode="json")}

    def unavailable(*args):
        raise ValueError("unavailable cache observation")

    monkeypatch.setattr(manager, "_observe", unavailable)
    manager.attach_finish_snapshot(metadata, snapshot_scheduler())
    assert set(metadata) == {"descriptor"}
    assert manager.metrics["finish_snapshot_failures"] == 1


@pytest.mark.parametrize("delay_free", [False, True])
def test_scheduler_samples_response_after_native_finish_and_request_release(delay_free):
    """Returned metadata must reflect post-connector capacity and safe block release."""
    steps = []
    request = SimpleNamespace(is_finished=lambda: True, request_id="r")
    metadata = {"descriptor": {"descriptor_id": "d"}}
    scheduler = Scheduler.__new__(Scheduler)
    scheduler._inflight_prefills = set()

    class Control:
        def finish(self, request):
            steps.append("grace")
            return metadata

        def attach_finish_snapshot(self, value, owner):
            assert owner is scheduler
            assert steps == (
                ["grace", "connector"] if delay_free else ["grace", "connector", "free"]
            )
            value["finish_snapshot"] = {"sampled": True}

    scheduler.kv_control = Control()

    def connector(request):
        steps.append("connector")
        return delay_free, {"native": True}

    scheduler._connector_finished = connector
    scheduler._free_blocks = lambda request: steps.append("free")
    scheduler.encoder_cache_manager = SimpleNamespace(free=lambda request: None)
    scheduler.ec_connector = None
    scheduler.finished_req_ids = set()
    scheduler.finished_req_ids_dict = None
    # Requests are hashable in the real scheduler.
    scheduler._inflight_prefills = SimpleNamespace(discard=lambda request: None)
    result, _ = scheduler._free_request(request)
    assert result["native"] is True
    assert result["kv_control_v1"]["finish_snapshot"] == {"sampled": True}


@pytest.fixture
def control(monkeypatch):
    clock = [100.0]
    monkeypatch.setattr("vllm.v1.kv_control.manager.time.monotonic", lambda: clock[0])
    config = _make_mamba_hybrid_kv_cache_config()
    config.num_blocks = 16
    cache = KVCacheManager(
        config, max_model_len=128, scheduler_block_size=16, hash_block_size=4
    )
    connector = _make_partial_tail_scheduler()
    connector.manager = CPUOffloadingManager(16, store_threshold=0)
    vllm_config = SimpleNamespace(
        parallel_config=SimpleNamespace(
            pipeline_parallel_size=1,
            data_parallel_size=1,
            decode_context_parallel_size=1,
            prefill_context_parallel_size=1,
            world_size=1,
            tensor_parallel_size=1,
        ),
        speculative_config=None,
        model_config=SimpleNamespace(model="unit", revision="1", dtype="float32"),
        kv_transfer_config=SimpleNamespace(engine_id="unit"),
        additional_config={},
        compute_hash=lambda: "config",
    )
    manager = KVControlManager(
        KVControlConfig(enabled=True, finish_grace_ttl_ms=250),
        vllm_config,
        cache,
        connector,
    )
    return manager, clock


@pytest.fixture
def full_attention_control(monkeypatch):
    clock = [100.0]
    monkeypatch.setattr("vllm.v1.kv_control.manager.time.monotonic", lambda: clock[0])
    config = _make_kv_cache_config()
    cache = KVCacheManager(
        config, max_model_len=128, scheduler_block_size=16, hash_block_size=16
    )
    vllm_config = _make_vllm_config(extra_config={"blocks_per_chunk": 2})
    vllm_config.speculative_config = None
    vllm_config.model_config.revision = "1"
    vllm_config.compute_hash.return_value = "config"
    connector = OffloadingConnectorScheduler(
        MockOffloadingSpec(build_offloading_config(vllm_config, config)),
        vllm_config,
        config,
    )
    connector.manager = CPUOffloadingManager(16, store_threshold=0)
    manager = KVControlManager(
        KVControlConfig(enabled=True, finish_grace_ttl_ms=250),
        vllm_config,
        cache,
        connector,
    )
    return manager, clock


def finish(
    control, name="call", line="line", hashes=None, before_finish=None, computed=32
):
    manager, _ = control
    hash_tokens = manager.pool.hash_block_size
    hashes = hashes or [
        BlockHash(f"h{i}".encode()) for i in range(computed // hash_tokens)
    ]
    binding = CallBinding(
        owner_scope="scope",
        job_id="job",
        line_id=line,
        request_id=name,
        llm_call_id=name,
        attempt=0,
        context_epoch=0,
    )
    request = SimpleNamespace(
        request_id=name,
        kv_transfer_params={BINDING_KEY: binding.model_dump()},
        num_computed_tokens=computed,
        num_in_flight_tokens=0,
        num_tokens=computed + 1,
        num_prompt_tokens=computed,
        block_hashes=hashes,
        status=RequestStatus.FINISHED_STOPPED,
    )
    manager.on_request(request)
    blocks = []
    for group in manager.connector.config.kv_group_configs:
        for end in range(group.tokens_per_block, computed + 1, group.tokens_per_block):
            block = manager.pool.get_new_blocks(1)[0]
            manager.pool._insert_block_hash(
                make_block_hash_with_group_id(
                    hashes[end // hash_tokens - 1], group.group_idx
                ),
                block,
                end,
            )
            blocks.append(block)
    if before_finish is not None:
        before_finish(request)
    metadata = manager.finish(request)
    manager.pool.free_blocks(blocks)
    descriptor = manager.descriptors[metadata["descriptor"]["descriptor_id"]]
    return descriptor, blocks


def query(manager, descriptor):
    return manager.query(
        QueryRequest(
            descriptor_id=descriptor.handle.descriptor_id,
            owner_scope="scope",
            expected_engine_epoch=manager.identity.engine_epoch,
        )
    )


def eager_reclaim(manager):
    """Restore immediate GPU eviction after a complete OFFLOAD copy."""
    manager.config = manager.config.model_copy(update={"offload_reclaim": "eager"})


def complete_jobs(manager):
    manager.connector.update_connector_output(
        KVConnectorOutput(
            kv_connector_worker_meta=OffloadingWorkerMetadata(
                completed_jobs={
                    job: manager.connector.config.num_workers
                    for job in manager.connector._jobs
                }
            )
        )
    )


def command(manager, descriptor, action, version=1, **kwargs):
    return PolicyRequest(
        action_id=f"a-{descriptor.handle.descriptor_id}-{version}",
        idempotency_key=f"k-{descriptor.handle.descriptor_id}-{version}",
        action=action,
        descriptor_id=descriptor.handle.descriptor_id,
        owner_scope="scope",
        expected_engine_epoch=manager.identity.engine_epoch,
        expected_policy_version=version - 1,
        policy_version=version,
        source_llm_call_id=descriptor.handle.binding.llm_call_id,
        expected_tail_request_id=descriptor.handle.binding.request_id,
        expected_tail_version=1,
        decision_ref="unit",
        **kwargs,
    )


def test_grace_pins_real_blocks_and_expires_without_deleting_descriptor(control):
    manager, clock = control
    descriptor, blocks = finish(control)
    assert all(b.ref_cnt == 1 for b in blocks)
    free = manager.pool.get_num_free_blocks()
    deadline = descriptor.grace.deadline
    assert query(manager, descriptor).gpu_ready_tokens == 32
    assert query(manager, descriptor).prefill_without_restore_tokens is None
    assert descriptor.grace.deadline == deadline
    assert manager.pool.get_num_free_blocks() == free
    clock[0] += 0.251
    manager.poll()
    assert all(b.ref_cnt == 0 for b in blocks)
    assert descriptor.grace.state is GraceState.EXPIRED
    assert query(manager, descriptor).gpu_ready_tokens == 32


def test_keep_handoff_is_idempotent_and_does_not_pin(control):
    manager, _ = control
    descriptor, blocks = finish(control)
    cmd = command(manager, descriptor, "KEEP")
    receipt = manager.apply(cmd)
    assert receipt.status is ActionStatus.APPLIED
    assert descriptor.grace.state is GraceState.HANDED_OFF
    assert all(b.ref_cnt == 0 for b in blocks)
    assert manager.apply(cmd) == receipt
    with pytest.raises(KVControlError, match="IDEMPOTENCY_CONFLICT"):
        manager.apply(cmd.model_copy(update={"decision_ref": "changed"}))
    allocated = manager.pool.get_new_blocks(manager.pool.get_num_free_blocks())
    assert len(allocated) == 15
    assert query(manager, descriptor).gpu_ready_tokens == 0


def test_engine_retention_uses_native_pool_and_preserves_grace_handoff(control):
    from flowpilot.scheduling.retention_policy import RetentionConfig
    from flowpilot.scheduling.wait_feedback import QueueWaitEstimate

    from vllm.v1.flowpilot.retention import EngineRetentionRuntime

    manager, clock = control
    descriptor, blocks = finish(control)
    scheduler = SimpleNamespace(
        kv_control=manager,
        flowpilot_admission=SimpleNamespace(
            queue_wait_estimate=lambda: QueueWaitEstimate(
                estimate_ms=0,
                source="engine:idle_capacity",
                observed_at_monotonic=clock[0],
            )
        ),
    )
    runtime = EngineRetentionRuntime(
        scheduler,
        RetentionConfig(enabled=True),
        None,
        load_snapshot=lambda scheduler, control: None,
        clock=lambda: clock[0],
    )
    payload = {
        "binding": descriptor.handle.binding.model_dump(),
        "descriptor_id": descriptor.handle.descriptor_id,
        "expected_engine_epoch": manager.identity.engine_epoch,
        "tail_version": 1,
        "phase": "READY",
        "tool_gap_seconds": 0,
        "observed_at_monotonic": clock[0],
    }
    result = runtime.update(payload)
    assert result["decision"]["action"] == "KEEP"
    assert result["decision_inputs"]["observation"]["gpu_ready_tokens"] == 32
    assert result["receipt"]["status"] == "APPLIED"
    assert descriptor.grace.state is GraceState.HANDED_OFF
    assert all(block.ref_cnt == 0 for block in blocks)
    runtime.update({**payload, "tool_gap_seconds": 100})
    assert descriptor.policy_version == 1
    terminal = runtime.update({**payload, "terminal": True, "phase": "TERMINAL"})
    assert terminal["decision"] == result["decision"]
    assert terminal["receipt"]["action"] == "DROP"
    assert query(manager, descriptor).gpu_ready_tokens == 0


def test_drop_waits_for_shared_request_then_rechecks_original_allocation(control):
    manager, _ = control
    descriptor, blocks = finish(control)
    manager.pool.touch([blocks[0]])
    receipt = manager.apply(command(manager, descriptor, "DROP"))
    assert receipt.status is ActionStatus.PARTIAL
    assert receipt.gpu_reclaimed_bytes == 0
    assert blocks[0].block_hash is not None
    manager.pool.free_blocks([blocks[0]])
    manager.poll()
    assert blocks[0].block_hash is None
    status = manager.status(
        OperationQuery(
            operation_id=receipt.operation_id,
            owner_scope="scope",
            expected_engine_epoch=manager.identity.engine_epoch,
        )
    )
    assert status.status is ActionStatus.PARTIAL  # Preserve the initial snapshot.


def test_observed_new_store_bytes_match_native_commits_across_groups(control):
    manager, _ = control
    desc, _ = finish(control, computed=64)
    target, keys = manager._target(desc, command(manager, desc, "OFFLOAD"))
    assert len({desc.objects[k].group for k in keys}) > 1
    total = sum(desc.objects[k].num_bytes for k in keys)
    assert query(manager, desc).offload_new_object_bytes == total > 0

    # A later object is already resident despite a hole in the CPU prefix.
    backed = max(keys, key=lambda k: (desc.objects[k].token_end, desc.objects[k].group))
    manager.cpu.prepare_store([backed], desc.context)
    manager.cpu.complete_store([backed], desc.context)
    missing = total - desc.objects[backed].num_bytes
    partial = query(manager, desc)
    assert partial.cpu_standalone_tokens < target
    assert partial.offload_new_object_bytes == missing > 0
    assert not manager.connector._jobs  # observation did not enqueue a write

    receipt = manager.apply(command(manager, desc, "OFFLOAD"))
    inflight = query(manager, desc)
    assert inflight.offload_object_bytes == total
    assert inflight.offload_new_object_bytes == 0
    assert inflight.offload_pending_object_bytes == missing
    manager.connector.update_connector_output(
        KVConnectorOutput(
            kv_connector_worker_meta=OffloadingWorkerMetadata(
                completed_jobs={
                    job: manager.connector.config.num_workers
                    for job in manager.connector._jobs
                }
            )
        )
    )
    ready = query(manager, desc)
    assert ready.offload_new_object_bytes == ready.offload_pending_object_bytes == 0
    assert manager.operations[receipt.operation_id].committed_bytes == missing


def test_missing_store_source_cannot_quote_complete_write(control):
    manager, _ = control
    desc, blocks = finish(control)
    manager.pool._remove_cached_block_hashes(blocks[-1])
    assert query(manager, desc).offload_new_object_bytes is None


@pytest.mark.parametrize("computed", [16, 48])
def test_grace_includes_gpu_tail_smaller_than_cpu_chunk(
    full_attention_control, computed
):
    manager, _ = full_attention_control
    descriptor, blocks = finish(full_attention_control, computed=computed)
    observation = query(manager, descriptor)
    assert observation.gpu_ready_tokens == computed
    assert observation.gpu_resident_blocks_by_group == {0: computed // 16}
    assert all(block.ref_cnt == 1 for block in blocks)


@pytest.mark.parametrize("action", ["KEEP", "DROP"])
@pytest.mark.parametrize("target", [None, 16])
def test_gpu_policy_range_is_independent_of_cpu_chunks(
    full_attention_control, action, target
):
    manager, _ = full_attention_control
    descriptor, blocks = finish(full_attention_control, computed=48)
    receipt = manager.apply(
        command(manager, descriptor, action, target_resume_token_end=target)
    )
    assert receipt.status is ActionStatus.APPLIED
    assert receipt.target_resume_token_end == (target or 48)
    selected = (target or 48) // 16
    assert all(block.ref_cnt == 0 for block in blocks[:selected])
    assert all(block.ref_cnt == 1 for block in blocks[selected:])
    assert all(
        (block.block_hash is None) == (action == "DROP") for block in blocks[:selected]
    )


def test_offload_hands_off_complete_chunks_and_preserves_gpu_tail(
    full_attention_control,
):
    manager, _ = full_attention_control
    descriptor, blocks = finish(full_attention_control, computed=48)
    receipt = manager.apply(command(manager, descriptor, "OFFLOAD"))
    assert receipt.status is ActionStatus.ACCEPTED
    assert receipt.target_resume_token_end == 32
    assert [block.ref_cnt for block in blocks] == [1, 1, 1]
    jobs = list(manager.connector._jobs)
    manager.connector.update_connector_output(
        KVConnectorOutput(
            kv_connector_worker_meta=OffloadingWorkerMetadata(
                completed_jobs={
                    job: manager.connector.config.num_workers for job in jobs
                }
            )
        )
    )
    manager.poll()
    assert [block.ref_cnt for block in blocks] == [0, 0, 1]
    assert query(manager, descriptor).cpu_standalone_tokens == 32


def test_gpu_tail_drop_respects_another_lines_full_chunk_offload(
    full_attention_control,
):
    manager, _ = full_attention_control
    backed, _ = finish(full_attention_control, name="backed", line="backed")
    manager.apply(command(manager, backed, "OFFLOAD"))
    jobs = list(manager.connector._jobs)
    manager.connector.update_connector_output(
        KVConnectorOutput(
            kv_connector_worker_meta=OffloadingWorkerMetadata(
                completed_jobs={
                    job: manager.connector.config.num_workers for job in jobs
                }
            )
        )
    )
    dropped, blocks = finish(
        full_attention_control, name="dropped", line="dropped", computed=16
    )
    receipt = manager.apply(command(manager, dropped, "DROP"))
    assert receipt.status is ActionStatus.PARTIAL
    assert receipt.skipped_reasons["OTHER_DEMAND"]
    assert blocks[0].block_hash is not None
    manager.apply(command(manager, backed, "DROP", version=2))
    manager.poll()
    assert blocks[0].block_hash is None


@pytest.mark.parametrize("tier", ["gpu", "cpu"])
def test_deferred_drop_survives_metadata_expiry(control, tier):
    manager, clock = control
    descriptor, blocks = finish(control)
    key = next(iter(descriptor.objects))
    if tier == "gpu":
        manager.pool.touch([blocks[0]])
    else:
        manager.cpu.prepare_store([key], descriptor.context)
        manager.cpu.complete_store([key], descriptor.context)
        manager.cpu.prepare_load([key], descriptor.context)
    assert (
        manager.apply(command(manager, descriptor, "DROP")).status
        is ActionStatus.PARTIAL
    )
    clock[0] += 301
    manager.poll()
    with pytest.raises(KVControlError, match="DESCRIPTOR_EXPIRED"):
        query(manager, descriptor)
    if tier == "gpu":
        assert blocks[0].block_hash is not None
        manager.pool.free_blocks([blocks[0]])
    else:
        assert manager.cpu.replica_state(key) is not None
        manager.cpu.complete_load([key], descriptor.context)
    manager.poll()
    assert blocks[0].block_hash is None
    assert manager.cpu.replica_state(key) is None
    assert not manager.descriptors
    assert not manager.drop_gpu and not manager.drop_cpu
    assert (
        not manager.by_gpu_hash and not manager.by_cpu_key and not manager.by_allocation
    )


def test_expired_keep_returns_to_normal_lru_order(control):
    manager, clock = control
    descriptor, kept = finish(control)
    manager.apply(command(manager, descriptor, "KEEP"))
    allocated = manager.pool.get_new_blocks(
        manager.pool.get_num_free_blocks() - len(kept)
    )
    clock[0] += 301
    manager.poll()
    newer = allocated.pop()
    manager.pool._insert_block_hash(
        make_block_hash_with_group_id(BlockHash(b"newer"), 0), newer, 16
    )
    manager.pool.free_blocks([newer])
    assert manager.pool.get_new_blocks(1)[0] in kept


@pytest.mark.parametrize("retained_by_group", [(0, 0), (32, 0), (32, 16)])
def test_offload_pins_sources_until_dma_completion_then_plain_query_sees_cpu(
    control, retained_by_group
):
    manager, clock = control
    eager_reclaim(manager)
    descriptor, blocks = finish(control)
    held = [
        block
        for index, block in enumerate(blocks)
        if (index % 2 + 1) * 16 <= retained_by_group[index // 2]
    ]
    manager.pool.touch(held)
    receipt = manager.apply(command(manager, descriptor, "OFFLOAD"))
    assert receipt.status is ActionStatus.ACCEPTED
    clock[0] += 1
    manager.poll()
    jobs = list(manager.connector._jobs)
    assert jobs
    assert any(b.ref_cnt for b in blocks)
    completed = OffloadingWorkerMetadata(
        completed_jobs={job: manager.connector.config.num_workers for job in jobs}
    )
    manager.connector.update_connector_output(
        KVConnectorOutput(kv_connector_worker_meta=completed)
    )
    manager.poll()
    receipt = manager.status(
        OperationQuery(
            operation_id=receipt.operation_id,
            owner_scope="scope",
            expected_engine_epoch=manager.identity.engine_epoch,
        )
    )
    assert receipt.status is ActionStatus.APPLIED
    assert receipt.cpu_committed_bytes > 0
    assert all(b.ref_cnt == (1 if b in held else 0) for b in blocks)
    assert all(b.block_hash is None for b in blocks if b not in held)
    observation = query(manager, descriptor)
    assert observation.gpu_ready_tokens == min(retained_by_group)
    assert observation.cpu_standalone_tokens == 32
    assert observation.recoverable_tokens == 32
    assert observation.cpu_extension_tokens == 32 - min(retained_by_group)
    assert observation.reuse_basis == "DESCRIPTOR_ONLY"

    request = Request("successor", list(range(33)), SamplingParams(max_tokens=1), None)
    request.block_hashes = descriptor.hashes.copy()
    connector = OffloadingConnector.__new__(OffloadingConnector)
    connector.connector_scheduler = manager.connector
    scheduler = Scheduler.__new__(Scheduler)
    scheduler.connector = connector
    scheduler.kv_cache_manager = manager.cache
    _, local, _, divergent = scheduler._get_local_prefix_cache_hit(request)
    assert not divergent
    connector.on_new_request(request)
    external, _ = connector.get_num_new_matched_tokens(request, local)
    assert external is not None
    assert observation.gpu_ready_tokens == local
    assert observation.recoverable_tokens == local + external
    manager.pool.free_blocks(held)
    manager.poll()
    assert query(manager, descriptor).gpu_ready_tokens == 0
    assert query(manager, descriptor).cpu_standalone_tokens == 32


def test_offload_gpu_reclamation_waits_for_shared_keep_then_rechecks(control):
    manager, clock = control
    eager_reclaim(manager)
    kept, _ = finish(control, "kept", "keeper")
    manager.apply(command(manager, kept, "KEEP"))
    backed, blocks = finish(control, "backed", "offloader")
    receipt = manager.apply(command(manager, backed, "OFFLOAD"))
    manager.connector.update_connector_output(
        KVConnectorOutput(
            kv_connector_worker_meta=OffloadingWorkerMetadata(
                completed_jobs={
                    job: manager.connector.config.num_workers
                    for job in manager.connector._jobs
                }
            )
        )
    )
    manager.poll()
    assert all(b.block_hash is not None for b in blocks)
    assert manager.operations[receipt.operation_id].receipt.skipped_reasons[
        "OTHER_KEEP"
    ]
    clock[0] += 0.251
    manager.poll()
    assert all(b.block_hash is not None for b in blocks)
    successor = kept.handle.binding.model_copy(
        update={"llm_call_id": "next", "request_id": "next"}
    )
    manager.on_request(
        SimpleNamespace(
            request_id="next", kv_transfer_params={BINDING_KEY: successor.model_dump()}
        )
    )
    manager.poll()
    assert all(b.block_hash is None for b in blocks)
    assert query(manager, backed).cpu_standalone_tokens == 32
    assert backed.handle.descriptor_id not in manager.offload_gpu


def test_expired_keep_does_not_survive_metadata_held_by_older_dma(control):
    manager, clock = control
    descriptor, blocks = finish(control)
    manager.apply(command(manager, descriptor, "OFFLOAD"))
    manager.apply(command(manager, descriptor, "KEEP", version=2))
    assert manager._priority(blocks[0]) == 3
    clock[0] += 301
    manager.poll()
    assert descriptor.handle.descriptor_id in manager.descriptors
    assert manager._priority(blocks[0]) == 2


def test_target_query_validates_new_content_without_registering_or_touching(control):
    manager, _ = control
    descriptor, blocks = finish(control)
    target = Request("query", list(range(33)), SamplingParams(max_tokens=1), None)
    target.block_hashes = descriptor.hashes.copy()
    before = (
        [b.ref_cnt for b in blocks],
        len(manager.descriptors),
        dict(manager.line_calls),
    )
    observed = manager.query_target(target, manager.identity.engine_epoch, "q")
    assert observed.reuse_basis == "TARGET_REQUEST"
    assert observed.prompt_tokens == 33 and observed.gpu_ready_tokens == 32
    target.block_hashes = [BlockHash(b"different")] * len(target.block_hashes)
    cold = manager.query_target(target, manager.identity.engine_epoch, "q")
    assert cold.gpu_ready_tokens == cold.recoverable_tokens == 0
    assert before == (
        [b.ref_cnt for b in blocks],
        len(manager.descriptors),
        dict(manager.line_calls),
    )


def test_failed_offload_never_reclaims_gpu_sources(control):
    manager, clock = control
    descriptor, blocks = finish(control)
    receipt = manager.apply(command(manager, descriptor, "OFFLOAD"))
    jobs = list(manager.connector._jobs)
    manager.connector.update_connector_output(
        KVConnectorOutput(
            kv_connector_worker_meta=OffloadingWorkerMetadata(
                completed_jobs={j: manager.connector.config.num_workers for j in jobs},
                failed_jobs={j: ["worker copy failed"] for j in jobs},
            )
        )
    )
    clock[0] += 1
    manager.poll()
    assert (
        manager.operations[receipt.operation_id].receipt.status is ActionStatus.FAILED
    )
    assert all(b.block_hash is not None for b in blocks)
    assert descriptor.handle.descriptor_id not in manager.offload_gpu


def test_uncompleted_cow_index_is_not_published_as_ready(control):
    manager, _ = control
    descriptor, blocks = finish(control)
    manager.pending_writes[(blocks[-1].block_id, blocks[-1].allocation_generation)] = 1
    assert query(manager, descriptor).gpu_ready_tokens == 16
    manager.complete_step(SimpleNamespace(kv_control_step=1))
    # Only registered completion fences can publish a write, not a query.
    assert query(manager, descriptor).gpu_ready_tokens == 16


def test_metadata_expiry_reclaims_reverse_indexes_and_receipts(control):
    manager, clock = control
    descriptor, _ = finish(control)
    binding = descriptor.handle.binding
    manager.apply(command(manager, descriptor, "KEEP"))
    clock[0] += 301
    manager.poll()
    assert manager.resolve(binding).status == "DESCRIPTOR_EXPIRED"
    assert not manager.descriptors
    assert not manager.by_cpu_key
    assert not manager.by_gpu_hash
    assert not manager.by_allocation
    assert not manager.operations
    assert not manager.idempotency
    assert not manager.keep_gpu and not manager.keep_cpu
    assert not manager.demand_gpu and not manager.demand_cpu
    clock[0] += 301
    manager.poll()
    assert not manager.bindings
    assert not manager.binding_expected


def test_resolve_reports_engine_clock_without_renewing_descriptor(control):
    manager, clock = control
    descriptor, _ = finish(control)
    binding = descriptor.handle.binding
    first = manager.resolve(binding)
    assert first.observed_at_monotonic == clock[0]
    clock[0] += 42
    again = manager.resolve(binding)
    assert again.observed_at_monotonic == clock[0]
    assert again.descriptors[0].expires_at_monotonic == (
        first.descriptors[0].expires_at_monotonic
    )
    assert (
        again.descriptors[0].expires_at_monotonic - again.observed_at_monotonic
        == manager.config.metadata_ttl_seconds - 42
    )
    clock[0] += manager.config.metadata_ttl_seconds
    expired = manager.resolve(binding)
    assert expired.status == "DESCRIPTOR_EXPIRED"
    assert expired.observed_at_monotonic == clock[0]


def test_known_prompt_logprobs_disable_reuse_without_erasing_residency(control):
    manager, _ = control
    descriptor, _ = finish(control)
    observation = manager.query(
        QueryRequest(
            descriptor_id=descriptor.handle.descriptor_id,
            owner_scope="scope",
            expected_engine_epoch=manager.identity.engine_epoch,
            next_prompt_tokens=40,
            count_basis="EXACT",
            requests_prompt_logprobs=True,
        )
    )
    assert observation.gpu_ready_tokens == observation.recoverable_tokens == 0
    assert observation.prefill_after_restore_tokens == 40
    assert sum(observation.gpu_resident_blocks_by_group.values()) == 4


def test_metadata_ttl_cannot_shorten_an_active_grace(control):
    manager, clock = control
    manager.config = manager.config.model_copy(update={"metadata_ttl_seconds": 0.1})
    descriptor, blocks = finish(control)
    clock[0] += 0.15
    manager.poll()
    with pytest.raises(KVControlError, match="DESCRIPTOR_EXPIRED"):
        query(manager, descriptor)
    assert all(block.ref_cnt == 1 for block in blocks)
    clock[0] += 0.11
    manager.poll()
    assert all(block.ref_cnt == 0 for block in blocks)


def test_cpu_eviction_revokes_complete_bundle_preference(control):
    manager, _ = control
    descriptor, _ = finish(control)
    receipt = manager.apply(command(manager, descriptor, "OFFLOAD"))
    jobs = list(manager.connector._jobs)
    manager.connector.update_connector_output(
        KVConnectorOutput(
            kv_connector_worker_meta=OffloadingWorkerMetadata(
                completed_jobs={
                    job: manager.connector.config.num_workers for job in jobs
                }
            )
        )
    )
    manager.poll()
    did = descriptor.handle.descriptor_id
    assert manager.cpu_backed[did]
    key = next(iter(manager.operations[receipt.operation_id].target_keys))
    state = manager.cpu.replica_state(key)
    manager.cpu.evict_if_idle(key, state[1])
    manager.poll()
    assert not manager.cpu_backed[did]


def test_unimplemented_preference_mode_preserves_grace_on_rejection(control):
    manager, _ = control
    descriptor, blocks = finish(control)
    manager.config = manager.config.model_copy(update={"retention_preferences": False})
    receipt = manager.apply(command(manager, descriptor, "KEEP"))
    assert receipt.status is ActionStatus.UNSUPPORTED
    assert descriptor.grace.state is GraceState.ACTIVE
    assert all(b.ref_cnt == 1 for b in blocks)


@pytest.mark.parametrize("replace", [False, True])
@pytest.mark.parametrize("expired", [False, True])
def test_deferred_drop_cannot_revoke_a_new_hash_mapping(control, replace, expired):
    manager, clock = control
    descriptor, blocks = finish(control)
    block = blocks[0]
    manager.pool.touch([block])
    assert (
        manager.apply(command(manager, descriptor, "DROP")).status
        is ActionStatus.PARTIAL
    )
    if expired:
        clock[0] += 301
        manager.poll()
    if replace:
        manager.pool._remove_cached_block_hashes(block)
    new_hash = make_block_hash_with_group_id(BlockHash(b"new-content"), 0)
    manager.pool._insert_block_hash(new_hash, block, 16)
    manager.pool.free_blocks([block])
    manager.poll()
    assert manager.pool.cached_block_hash_to_block.contain(new_hash, block.block_id)


def test_completed_write_advances_observation_watermark(control):
    manager, _ = control
    descriptor, blocks = finish(control)
    block = blocks[-1]
    allocation = (block.block_id, block.allocation_generation)
    manager.pending_writes[allocation] = 1
    manager.writes_by_step[1].add(allocation)
    before = query(manager, descriptor)
    assert before.gpu_ready_tokens == 16
    manager.complete_step(SimpleNamespace(kv_control_step=1))
    after = query(manager, descriptor)
    assert after.gpu_ready_tokens == 32
    assert after.state_version > before.state_version
    assert after.event_seq > before.event_seq


def test_partial_handoff_preserves_the_other_grace_references(control):
    manager, clock = control
    descriptor, blocks = finish(control)
    manager.apply(command(manager, descriptor, "KEEP", target_resume_token_end=16))
    assert [block.ref_cnt for block in blocks] == [0, 1, 0, 1]
    clock[0] += 0.251
    manager.poll()
    assert all(block.ref_cnt == 0 for block in blocks)


def test_old_finish_cannot_reestablish_policy_or_grace_after_successor(control):
    manager, _ = control

    def start_successor(request):
        raw = dict(request.kv_transfer_params[BINDING_KEY])
        raw.update(llm_call_id="successor", request_id="successor")
        manager.on_request(
            SimpleNamespace(
                request_id="successor", kv_transfer_params={BINDING_KEY: raw}
            )
        )

    descriptor, blocks = finish(control, before_finish=start_successor)
    assert descriptor.grace is None
    assert (
        manager.apply(command(manager, descriptor, "KEEP")).status is ActionStatus.STALE
    )
    assert all(block.ref_cnt == 0 for block in blocks)


def test_invalidated_shared_keep_wakes_deferred_drop(control):
    manager, _ = control
    kept, _ = finish(control, "kept", "keeper")
    manager.apply(command(manager, kept, "KEEP"))
    dropped, blocks = finish(control, "dropped", "dropper")
    receipt = manager.apply(command(manager, dropped, "DROP"))
    assert receipt.status is ActionStatus.PARTIAL
    assert receipt.skipped_reasons["OTHER_DEMAND"]
    raw = kept.handle.binding.model_copy(
        update={"llm_call_id": "next", "request_id": "next"}
    )
    manager.on_request(
        SimpleNamespace(
            request_id="next", kv_transfer_params={BINDING_KEY: raw.model_dump()}
        )
    )
    manager.poll()
    assert all(block.block_hash is None for block in blocks)


@pytest.mark.parametrize(
    "next_tokens,hit", [(0, 0), (16, 12), (17, 16), (32, 28), (33, 32), (100, 32)]
)
def test_next_request_length_limits_consumable_prefix(control, next_tokens, hit):
    manager, _ = control
    descriptor, _ = finish(control)
    observed = manager.query(
        QueryRequest(
            descriptor_id=descriptor.handle.descriptor_id,
            owner_scope="scope",
            expected_engine_epoch=manager.identity.engine_epoch,
            next_prompt_tokens=next_tokens,
            count_basis="EXACT",
        )
    )
    # The native hybrid coordinator may require an earlier checkpoint.
    assert observed.gpu_ready_tokens <= hit
    assert (
        observed.prefill_without_restore_tokens
        == next_tokens - observed.gpu_ready_tokens
    )


def test_expired_event_history_reports_a_watermark_gap(control):
    manager, clock = control
    manager._event("ENGINE_RESET")
    clock[0] += 301
    result = manager.telemetry(
        TelemetryRequest(
            owner_scope="scope",
            expected_engine_epoch=manager.identity.engine_epoch,
            after_event_seq=0,
        )
    )
    assert result.events == ()
    assert result.events_gap


def test_policy_replacement_cannot_be_overwritten_by_old_copy_completion(control):
    manager, _ = control
    descriptor, blocks = finish(control)
    pending = manager.apply(command(manager, descriptor, "OFFLOAD"))
    kept = manager.apply(command(manager, descriptor, "KEEP", version=2))
    jobs = list(manager.connector._jobs)
    manager.connector.update_connector_output(
        KVConnectorOutput(
            kv_connector_worker_meta=OffloadingWorkerMetadata(
                completed_jobs={
                    job: manager.connector.config.num_workers for job in jobs
                }
            )
        )
    )
    manager.poll()
    assert manager.operations[pending.operation_id].receipt.status is ActionStatus.STALE
    assert manager.operations[kept.operation_id].receipt.status is ActionStatus.APPLIED
    assert descriptor.policy.action == "KEEP"
    assert all(block.ref_cnt == 0 for block in blocks)


def test_idle_core_uses_deadline_without_scheduling_a_gpu_step():
    import queue
    from unittest.mock import MagicMock

    from vllm.v1.engine.core import EngineCoreProc

    core = MagicMock()
    core.has_work.return_value = False
    core.is_running.side_effect = [True, False]
    core.process_input_queue_block = True
    core.input_queue.empty.return_value = True
    core.input_queue.get.side_effect = queue.Empty
    core.scheduler.flowpilot_retention = None
    core.scheduler.kv_control.next_timeout.return_value = 0.25
    EngineCoreProc._process_input_queue(core)
    core.input_queue.get.assert_called_once_with(block=True, timeout=0.25)
    assert core.scheduler.kv_control.poll.call_count == 2
    core.step_fn.assert_not_called()


def test_reset_fences_old_copy_and_ignores_its_late_completion(control):
    manager, _ = control
    descriptor, blocks = finish(control)
    manager.apply(command(manager, descriptor, "OFFLOAD"))
    jobs = set(manager.connector._jobs)
    old_epoch = manager.identity.engine_epoch
    manager.invalidate()
    manager.connector.reset_cache()
    assert manager.connector._current_batch_jobs_to_flush == jobs
    assert all(block.ref_cnt == 0 for block in blocks)
    allocated = manager.pool.get_new_blocks(manager.pool.get_num_free_blocks())
    refs = [block.ref_cnt for block in allocated]
    manager.connector.update_connector_output(
        KVConnectorOutput(
            kv_connector_worker_meta=OffloadingWorkerMetadata(
                completed_jobs={
                    job: manager.connector.config.num_workers for job in jobs
                }
            )
        )
    )
    manager.poll()
    assert [block.ref_cnt for block in allocated] == refs
    assert not manager.cpu._policy.blocks
    assert manager.resolve(descriptor.handle.binding).status == "DESCRIPTOR_EXPIRED"
    with pytest.raises(KVControlError, match="STALE_ENGINE_EPOCH"):
        manager.query(
            QueryRequest(
                descriptor_id=descriptor.handle.descriptor_id,
                owner_scope="scope",
                expected_engine_epoch=old_epoch,
            )
        )


def test_gpu_hole_is_not_replaced_by_remaining_block_count(control):
    manager, clock = control
    descriptor, blocks = finish(control)
    clock[0] += 0.251
    manager.poll()
    # FA's first block is missing; later attention and Mamba blocks remain.
    manager.pool.evict_if_idle(blocks[0].block_id, blocks[0].allocation_generation)
    observed = query(manager, descriptor)
    assert observed.gpu_ready_tokens == observed.recoverable_tokens == 0
    assert sum(observed.gpu_resident_blocks_by_group.values()) == 3
    assert observed.prefix_uncovered_tokens == 33


def test_query_capacity_is_real_and_does_not_renew_deadlines(control):
    manager, clock = control
    descriptor, blocks = finish(control)
    expires = descriptor.handle.expires_at_monotonic
    grace = descriptor.grace.deadline
    first = query(manager, descriptor)
    assert first.free_gpu_allocations == manager.pool.get_num_free_blocks()
    allocated = manager.pool.get_new_blocks(1)
    clock[0] += 0.01
    second = query(manager, descriptor)
    assert second.free_gpu_allocations == first.free_gpu_allocations - 1
    assert second.observed_at_monotonic == clock[0]
    assert descriptor.handle.expires_at_monotonic == expires
    assert descriptor.grace.deadline == grace
    assert all(block.ref_cnt == 1 for block in blocks)
    manager.pool.free_blocks(allocated)


def test_policy_visibility_precedes_offload_completion(control):
    manager, clock = control
    descriptor, _ = finish(control)
    cmd = command(manager, descriptor, "OFFLOAD")
    receipt = manager.apply(cmd)
    assert receipt.status is ActionStatus.ACCEPTED
    applied = [e for e in manager.events if e["kind"] == "POLICY_APPLIED"]
    assert len(applied) == 1
    assert applied[0]["action_id"] == cmd.action_id
    assert applied[0]["policy_version"] == 1
    assert applied[0]["operation_id"] == receipt.operation_id
    assert not [e for e in manager.events if e["kind"] == "OPERATION_FINISHED"]
    clock[0] += 0.1
    manager.connector.update_connector_output(
        KVConnectorOutput(
            kv_connector_worker_meta=OffloadingWorkerMetadata(
                completed_jobs={
                    job: manager.connector.config.num_workers
                    for job in manager.connector._jobs
                }
            )
        )
    )
    manager.poll()
    terminal = [e for e in manager.events if e["kind"] == "OPERATION_FINISHED"]
    assert len(terminal) == 1
    assert terminal[0]["observed_at_monotonic"] > applied[0]["observed_at_monotonic"]
    assert terminal[0]["action_id"] == cmd.action_id
    assert terminal[0]["operation_status"] == "APPLIED"


def test_free_capacity_classes_follow_soft_allocation_order(control):
    manager, _ = control
    descriptor, blocks = finish(control)
    manager.apply(command(manager, descriptor, "KEEP"))
    capacity = manager.free_capacity()
    assert (
        capacity["blank"] + capacity["evictable"] + capacity["keep"]
        == capacity["free"]
        == manager.pool.get_num_free_blocks()
    )
    kept = {b.block_id for b in blocks if b.ref_cnt == 0 and manager._priority(b) == 3}
    assert capacity["keep"] == len(kept) > 0
    assert capacity["headroom"] == capacity["free"] - len(kept)
    # Headroom is consumed before any KEEP preference is touched.
    taken = manager.pool.get_new_blocks(capacity["headroom"])
    assert not {b.block_id for b in taken} & kept
    after = manager.free_capacity()
    assert after["headroom"] == 0
    assert after["keep"] == len(kept)


def test_block_events_do_not_wake_descriptors_sharing_the_prefix(control):
    manager, _ = control
    first, _ = finish(control, "first", "line")
    manager.apply(command(manager, first, "KEEP"))
    assert manager.keep_gpu
    # The next turn of the same line invalidates the first descriptor, which
    # stays registered until its metadata TTL while sharing every prefix hash.
    second, blocks = finish(control, "second", "line", hashes=first.hashes)
    assert first.invalidated and not manager.keep_gpu
    manager.apply(command(manager, second, "KEEP"))
    manager.poll()
    assert not manager.dirty_descriptors
    shared = [b for b in blocks if b.ref_cnt == 0 and b.block_hash is not None]
    assert shared
    manager.pool.touch(shared[:1])
    manager.pool.free_blocks(shared[:1])
    # Only the touched block is re-indexed; no descriptor needs a refresh.
    assert not manager.dirty_descriptors
    assert manager._priority(shared[0]) == 3


def test_lazy_offload_keeps_gpu_copy_and_reuses_it_before_plain_cache(control):
    manager, clock = control
    assert not manager.capabilities().offload_gpu_reclaim
    other = [BlockHash(f"c{i}".encode()) for i in range(8)]
    _, cached = finish(control, "cache", "other", hashes=other)  # plain cache
    clock[0] += 0.251
    manager.poll()
    descriptor, blocks = finish(control, "backed", "offloader")
    receipt = manager.apply(command(manager, descriptor, "OFFLOAD"))
    complete_jobs(manager)
    manager.poll()
    status = manager.status(
        OperationQuery(
            operation_id=receipt.operation_id,
            owner_scope="scope",
            expected_engine_epoch=manager.identity.engine_epoch,
        )
    )
    assert status.status is ActionStatus.APPLIED
    assert status.gpu_reclaimed_bytes == 0
    # The GPU copy stays a hit while the CPU copy makes it free to reuse.
    observation = query(manager, descriptor)
    assert observation.gpu_ready_tokens == 32
    assert observation.cpu_standalone_tokens == 32
    backed = {
        b.block_id for b in blocks if b.ref_cnt == 0 and manager._priority(b) == 1
    }
    assert backed
    capacity = manager.free_capacity()
    assert capacity["backed"] == len(backed)
    assert capacity["zero_loss"] == capacity["blank"] + len(backed)
    # Blank blocks go first, then CPU-backed copies, then plain cache.
    taken = manager.pool.get_new_blocks(capacity["zero_loss"])
    assert backed <= {b.block_id for b in taken}
    assert all(b.block_hash is not None for b in cached if b.ref_cnt == 0)
    assert query(manager, descriptor).cpu_standalone_tokens == 32
    assert descriptor.handle.descriptor_id not in manager.offload_gpu


def test_lazy_offload_backing_follows_cpu_residency_and_policy(control):
    manager, _ = control
    descriptor, blocks = finish(control)
    receipt = manager.apply(command(manager, descriptor, "OFFLOAD"))
    complete_jobs(manager)
    manager.poll()
    did = descriptor.handle.descriptor_id
    assert did in manager.backed_descriptors
    assert any(manager._priority(b) == 1 for b in blocks if b.ref_cnt == 0)
    # Losing the CPU copy makes the GPU copy ordinary cache again.
    key = next(iter(manager.operations[receipt.operation_id].target_keys))
    manager.cpu.evict_if_idle(key, manager.cpu.replica_state(key)[1])
    manager.poll()
    assert did not in manager.backed_descriptors and not manager.backed_gpu
    assert all(manager._priority(b) != 1 for b in blocks if b.ref_cnt == 0)


def test_keep_overrides_lazy_backing_and_clears_it(control):
    manager, _ = control
    descriptor, blocks = finish(control)
    manager.apply(command(manager, descriptor, "OFFLOAD"))
    complete_jobs(manager)
    manager.poll()
    assert manager.backed_gpu
    manager.apply(command(manager, descriptor, "KEEP", version=2))
    manager.poll()
    assert not manager.backed_gpu and not manager.backed_descriptors
    assert all(manager._priority(b) == 3 for b in blocks if b.ref_cnt == 0)


def _pressure_runtime(control, **config):
    from flowpilot.scheduling.retention_policy import RetentionConfig
    from flowpilot.scheduling.wait_feedback import QueueWaitEstimate

    from vllm.v1.flowpilot.retention import EngineRetentionRuntime

    manager, clock = control
    scheduler = SimpleNamespace(
        kv_control=manager,
        flowpilot_admission=SimpleNamespace(
            queue_wait_estimate=lambda: QueueWaitEstimate(
                estimate_ms=0,
                source="engine:idle_capacity",
                observed_at_monotonic=clock[0],
            )
        ),
    )
    return EngineRetentionRuntime(
        scheduler,
        RetentionConfig(
            enabled=True,
            pressure_enter_ratio=0.3,
            pressure_exit_ratio=0.4,
            rebalance_interval_seconds=0.1,
            **config,
        ),
        None,
        load_snapshot=lambda scheduler, control: None,
        clock=lambda: clock[0],
    )


def _blocked(descriptor, clock, gap):
    return {
        "binding": descriptor.handle.binding.model_dump(),
        "descriptor_id": descriptor.handle.descriptor_id,
        "expected_engine_epoch": descriptor.handle.engine.engine_epoch,
        "tail_version": 1,
        "phase": "BLOCKED",
        "tool_gap_seconds": gap,
        "observed_at_monotonic": clock[0],
    }


def test_pressure_ranks_a_later_ready_fact_without_replacing_placement(control):
    manager, clock = control
    runtime = _calibrated_pressure_runtime(control)
    ready, _ = finish(control, "ready", "a")
    blocked, _ = finish(
        control, "blocked", "b", hashes=[BlockHash(f"b{i}".encode()) for i in range(8)]
    )
    old = _blocked(ready, clock, 100.0)
    initial = runtime.update(old)
    runtime.update(_blocked(blocked, clock, 20.0))
    clock[0] += 0.1
    fact = {**_blocked(ready, clock, None), "phase": "READY"}
    updated = runtime.update(fact)
    record = runtime.records[ready.handle.descriptor_id]
    assert record.phase == "READY" and record.reuse_deadline == clock[0]
    assert updated["decision_inputs"] == initial["decision_inputs"]
    assert updated["receipt"]["action_id"] == initial["receipt"]["action_id"]
    clock[0] += 0.1
    for repeat in (old, fact, {**fact, "observed_at_monotonic": clock[0]}):
        runtime.update(repeat)
        assert (
            record.phase == "READY"
            and record.reuse_deadline == fact["observed_at_monotonic"]
        )
    future = {**old, "observed_at_monotonic": clock[0] + 5}
    with pytest.raises(KVControlError, match="RETENTION_DEMAND_EXPIRED"):
        runtime.update(future)
    assert record.phase == "READY"
    taken = manager.pool.get_new_blocks(manager.free_capacity()["headroom"] - 2)
    runtime.poll()
    assert blocked.policy.action == "DROP"
    assert ready.policy.action == "KEEP" and ready.policy_version == 1
    manager.pool.free_blocks(taken)
    clock[0] += 0.1
    runtime.update(_blocked(ready, clock, 20.0))
    assert record.phase == "BLOCKED" and record.reuse_deadline == pytest.approx(
        clock[0] + 20
    )
    # Even a new fact after cleanup must not revive a completed descriptor.
    runtime.update({**fact, "phase": "TERMINAL", "terminal": True})
    clock[0] += 0.1
    runtime.update({**fact, "observed_at_monotonic": clock[0]})
    assert record.terminal and ready.policy.action == "DROP"


def test_pressure_revises_the_keep_with_the_longest_predicted_tool_wait(control):
    manager, clock = control
    runtime = _pressure_runtime(control)
    soon, soon_blocks = finish(control, "soon", "a")
    later_hashes = [BlockHash(f"later{i}".encode()) for i in range(8)]
    later, later_blocks = finish(control, "later", "b", hashes=later_hashes)
    first = runtime.update(_blocked(soon, clock, 1.0))
    second = runtime.update(_blocked(later, clock, 100.0))
    # Headroom: both responses stay on GPU without consulting any cost model.
    assert (
        first["decision"]["reason"] == second["decision"]["reason"] == ("gpu_headroom")
    )
    assert first["receipt"]["status"] == second["receipt"]["status"] == "APPLIED"
    runtime.poll()
    assert not runtime.pressure
    # Native allocations consume headroom until KEEP blocks would be next.
    taken = manager.pool.get_new_blocks(manager.free_capacity()["headroom"] - 2)
    clock[0] += 0.2
    runtime.poll()
    assert runtime.pressure
    revised = runtime.records[later.handle.descriptor_id]
    kept = runtime.records[soon.handle.descriptor_id]
    assert revised.decision.action == "OFFLOAD"
    assert revised.decision.reason == "gpu_pressure_reclaim:offload"
    assert revised.revisions[0]["hold_seconds"] == pytest.approx(99.8)
    assert later.policy.action == "OFFLOAD"
    assert kept.decision.action == "KEEP" and not kept.revisions
    assert soon.policy.action == "KEEP"
    # Sources stay pinned until the CPU copy lands, then become the first
    # reusable blocks while remaining GPU hits (lazy reclaim).
    complete_jobs(manager)
    manager.poll()
    released = revised.revisions[0]["released_blocks"]
    capacity = manager.free_capacity()
    # A GPU tail outside complete CPU chunks becomes plain cache, not backed.
    assert 0 < capacity["backed"] <= released
    assert capacity["headroom"] >= 2 + released
    assert query(manager, later).gpu_ready_tokens == 32
    # A later round never re-promotes or repeats the revision.
    clock[0] += 0.2
    runtime.poll()
    assert len(revised.revisions) == 1
    assert later.policy_version == 2
    manager.pool.free_blocks(taken)


def _calibrated_pressure_runtime(control):
    from flowpilot.scheduling.cost import OfflineCostModel

    manager, _ = control
    runtime = _pressure_runtime(control)
    runtime.cost_model = OfflineCostModel(
        source="test fixture",
        version="1",
        measured_at="2026-11-19T00:00:00Z",
        model="unit",
        engine_identity_digest=manager.identity.identity_digest,
        measurement_basis="deterministic test costs",
        prefill=[{"max_context_tokens": 128, "seconds_per_token": 0.001}],
    )
    return runtime


def test_pressure_prefers_currently_reclaimable_blocks(full_attention_control):
    control = full_attention_control
    manager, clock = control
    runtime = _calibrated_pressure_runtime(control)
    a, _ = finish(control, "A", "a")
    b, _ = finish(control, "B", "b", hashes=[BlockHash(b"b0"), BlockHash(b"b1")])
    runtime.update(_blocked(a, clock, 12.0))
    runtime.update(_blocked(b, clock, 10.0))
    # A third KEEP shares A's first hash and protects all of its replicas.
    anchor, _ = finish(control, "anchor", "anchor", computed=16)
    runtime.update({**_blocked(anchor, clock, None), "inputs_pending": True})
    assert manager.keep_exclusive_blocks(a.handle.descriptor_id) == 1
    assert manager.keep_exclusive_blocks(b.handle.descriptor_id) == 2
    taken = manager.pool.get_new_blocks(manager.free_capacity()["headroom"] - 4)
    clock[0] += 0.2
    runtime.poll()
    assert not runtime.records[a.handle.descriptor_id].revisions
    rev = runtime.records[b.handle.descriptor_id].revisions
    assert len(rev) == 1 and rev[0]["released_blocks"] == 2
    manager.pool.free_blocks(taken)


def test_pressure_rechecks_shared_blocks_within_a_sweep(full_attention_control):
    control = full_attention_control
    manager, clock = control
    runtime = _calibrated_pressure_runtime(control)
    a, _ = finish(control, "A", "a")
    b, _ = finish(control, "B", "b", computed=16)  # A and B share h0.
    c, _ = finish(control, "C", "c", hashes=[BlockHash(b"c0"), BlockHash(b"c1")])
    for d, gap in ((a, 100.0), (b, 80.0), (c, 5.0)):
        runtime.update(_blocked(d, clock, gap))
    assert manager.keep_exclusive_blocks(b.handle.descriptor_id) == 0
    taken = manager.pool.get_new_blocks(manager.free_capacity()["headroom"] - 3)
    clock[0] += 0.2
    runtime.poll()
    # A gives up h1. Both physical h0 replicas are now exclusive to B, so
    # revising B restores headroom without discarding C's soon-needed prefix.
    assert runtime.records[a.handle.descriptor_id].revisions[0]["released_blocks"] == 1
    assert runtime.records[b.handle.descriptor_id].revisions[0]["released_blocks"] == 2
    assert not runtime.records[c.handle.descriptor_id].revisions
    manager.pool.free_blocks(taken)


def test_pressure_zero_cost_tie_prefers_longer_hold_then_more_blocks(
    full_attention_control, monkeypatch
):
    control = full_attention_control
    manager, clock = control
    runtime = _calibrated_pressure_runtime(control)
    # A one-block deficit means we can identify exactly the first victim.
    runtime.config = runtime.config.model_copy(update={"pressure_enter_ratio": 0.4})
    near, _ = finish(control, "near", "n", hashes=[BlockHash(b"n0"), BlockHash(b"n1")])
    far, _ = finish(control, "far", "f", hashes=[BlockHash(b"f0")], computed=16)
    far_large, _ = finish(
        control, "large", "l", hashes=[BlockHash(b"l0"), BlockHash(b"l1")]
    )
    for d, gap in ((near, 1.0), (far, 20.0), (far_large, 20.0)):
        runtime.update(_blocked(d, clock, gap))
    monkeypatch.setattr(runtime, "_pressure_eviction", lambda *_: ("DROP", 0.0))
    taken = manager.pool.get_new_blocks(manager.free_capacity()["headroom"] - 5)
    clock[0] += 0.2
    runtime.poll()
    assert runtime.records[far_large.handle.descriptor_id].revisions[0]["score"] == 0.0
    assert not runtime.records[near.handle.descriptor_id].revisions
    assert not runtime.records[far.handle.descriptor_id].revisions
    manager.pool.free_blocks(taken)


def test_pressure_reprices_shared_write_in_flight_within_same_sweep(
    full_attention_control,
):
    from flowpilot.scheduling.cost import TransferCalibration

    control = full_attention_control
    manager, clock = control
    runtime = _calibrated_pressure_runtime(control)
    calibration = TransferCalibration(fixed_seconds=0.001, seconds_per_byte=1e-8)
    runtime.cost_model = runtime.cost_model.model_copy(
        update={"offload": calibration, "restore": calibration}
    )
    # A and B share the first native offload object but each can give up two
    # exclusive blocks. All three start with cheap, fully calibrated OFFLOAD.
    shared = [BlockHash(b"shared0"), BlockHash(b"shared1")]
    a, _ = finish(
        control, "A", "a", hashes=shared + [BlockHash(b"a2"), BlockHash(b"a3")],
        computed=64,
    )
    b, _ = finish(
        control, "B", "b", hashes=shared + [BlockHash(b"b2"), BlockHash(b"b3")],
        computed=64,
    )
    c, _ = finish(control, "C", "c", hashes=[BlockHash(b"c0"), BlockHash(b"c1")])
    for d, gap in ((a, 100.0), (b, 40.0), (c, 20.0)):
        result = runtime.update(_blocked(d, clock, gap))
        assert result["decision_inputs"]["evict_action"] == "OFFLOAD"
    taken = manager.pool.get_new_blocks(manager.free_capacity()["headroom"] - 3)
    clock[0] += 0.2
    runtime.poll()
    # The first eviction put A's store in flight. B can no longer assume a
    # known completion time for that object, so C is now the cheaper victim.
    assert runtime.records[a.handle.descriptor_id].revisions[0]["action"] == "OFFLOAD"
    assert query(manager, b).offload_pending_object_bytes > 0
    assert not runtime.records[b.handle.descriptor_id].revisions
    assert runtime.records[c.handle.descriptor_id].revisions[0]["action"] == "OFFLOAD"
    assert runtime.metrics["rebalance_rounds"] == 1
    assert runtime.metrics["rebalance_actions"] == 2
    manager.pool.free_blocks(taken)


def test_marginal_counts_deduplicate_and_respect_physical_aliases(
    full_attention_control,
):
    control = full_attention_control
    manager, clock = control
    runtime = _calibrated_pressure_runtime(control)
    a, (a0, a1) = finish(control, "A", "a")
    b, (b0,) = finish(control, "B", "b", hashes=[BlockHash(b"b0")], computed=16)
    runtime.update(_blocked(a, clock, 10.0))
    runtime.update(_blocked(b, clock, 10.0))
    # Two aliases owned by A on the same physical block still count once.
    manager.pool._insert_block_hash(a1.block_hash, a0, 16)
    assert manager.keep_exclusive_blocks(a.handle.descriptor_id) == 2
    # Another KEEP now covers that physical block by a different hash.
    manager.pool._insert_block_hash(b0.block_hash, a0, 16)
    assert manager.keep_exclusive_blocks(a.handle.descriptor_id) == 1
    assert manager.keep_exclusive_blocks(b.handle.descriptor_id) == 1


def test_pressure_rejected_revision_does_not_cover_deficit(
    full_attention_control, monkeypatch
):
    control = full_attention_control
    manager, clock = control
    runtime = _calibrated_pressure_runtime(control)
    a, _ = finish(control, "A", "a")
    b, _ = finish(control, "B", "b", hashes=[BlockHash(b"b0"), BlockHash(b"b1")])
    runtime.update(_blocked(a, clock, 100.0))
    runtime.update(_blocked(b, clock, 10.0))
    apply = manager.apply

    def reject_first(command):
        if command.descriptor_id == a.handle.descriptor_id:
            command = command.model_copy(update={"expected_policy_version": 0})
        return apply(command)

    monkeypatch.setattr(manager, "apply", reject_first)
    taken = manager.pool.get_new_blocks(manager.free_capacity()["headroom"] - 4)
    clock[0] += 0.2
    runtime.poll()
    assert runtime.records[a.handle.descriptor_id].receipt["status"] == "STALE"
    assert manager.keep_exclusive_blocks(a.handle.descriptor_id) == 2
    assert not runtime.records[a.handle.descriptor_id].revisions
    assert runtime.records[b.handle.descriptor_id].revisions[0]["released_blocks"] == 2
    assert runtime.metrics["rebalance_actions"] == 1
    manager.pool.free_blocks(taken)


@pytest.mark.parametrize("prefix_count,expected_drops", [(7, 5), (3, 3)])
def test_one_pressure_sweep_stops_at_exit_headroom_or_last_candidate(
    full_attention_control, prefix_count, expected_drops
):
    manager, clock = full_attention_control
    runtime = _calibrated_pressure_runtime(full_attention_control)
    prefixes = []
    for i in range(prefix_count):
        name = f"prefix-{i}"
        prefix, _ = finish(
            full_attention_control,
            name,
            name,
            hashes=[BlockHash(name.encode())],
            computed=16,
        )
        runtime.update(_blocked(prefix, clock, 10.0 + i))
        prefixes.append(prefix)

    # This pool has 15 usable blocks. The 40% exit threshold is six blocks.
    taken = manager.pool.get_new_blocks(manager.free_capacity()["headroom"] - 1)
    runtime.poll()
    assert runtime.metrics["rebalance_rounds"] == 1
    assert runtime.metrics["rebalance_actions"] == expected_drops
    assert manager.free_capacity()["headroom"] == 1 + expected_drops
    # Each prefix owns one block. The longest predicted waits are reclaimed first.
    assert [p.policy.action for p in prefixes] == (
        ["KEEP"] * (prefix_count - expected_drops) + ["DROP"] * expected_drops
    )
    assert runtime.next_timeout() is None
    manager.pool.free_blocks(taken)


@pytest.mark.parametrize(
    "old_gap,new_gap,new_phase,queue_ms,early,defer,loser",
    [
        (20.0, 0.2, "BLOCKED", 0, False, False, "old"),
        (0.2, 20.0, "BLOCKED", 0, False, True, "new"),
        (2.0, 0.0, "READY", 0, True, True, "old"),
        (2.0, 0.0, "READY", 20000, True, True, "new"),
        (0.2, 0.0, "READY", 0, True, False, "old"),
    ],
)
def test_calibrated_arrival_competes_with_resident_keep(
    control, old_gap, new_gap, new_phase, queue_ms, early, defer, loser
):
    from flowpilot.scheduling.wait_feedback import QueueWaitEstimate

    manager, clock = control
    runtime = _calibrated_pressure_runtime(control)
    older, _ = finish(control, "old", "old")
    newer, _ = finish(
        control, "new", "new", hashes=[BlockHash(f"new{i}".encode()) for i in range(8)]
    )
    old_payload = _blocked(older, clock, old_gap)
    runtime.update({**old_payload, "inputs_pending": True, "tool_gap_seconds": None})
    assert older.policy.action == "KEEP"
    old = runtime.update(old_payload)
    assert old["decision"]["reason"] == "gpu_headroom"
    assert older.policy_version == 1
    if defer:
        runtime.poll()  # Next sweep must respect the interval even during idle.
    taken = manager.pool.get_new_blocks(manager.free_capacity()["headroom"] - 2)
    runtime.scheduler.flowpilot_admission.queue_wait_estimate = lambda: (
        QueueWaitEstimate(
            estimate_ms=queue_ms, observed_at_monotonic=clock[0], source="test_queue"
        )
    )
    if early:
        pending = {**_blocked(newer, clock, None), "inputs_pending": True}
        runtime.update(pending)
        record = runtime.records[newer.handle.descriptor_id]
        assert record.decision.reason == "awaiting_tool_inputs"
        assert newer.policy.action == "KEEP"
        assert record.reuse_deadline is None
        assert record.evict_action is None
        assert runtime.next_timeout() is None
        policy_version = newer.policy_version
        runtime.update(pending)
        assert newer.policy_version == policy_version
    result = runtime.update({**_blocked(newer, clock, new_gap), "phase": new_phase})
    assert (
        "held_for_tool_inputs_since_monotonic" in result["decision_inputs"]
    ) is early
    if early:
        assert record.reuse_deadline == pytest.approx(
            clock[0] + new_gap + queue_ms / 1000
        )
        assert newer.policy_version == policy_version
    if defer:
        assert result["decision"]["reason"] == "gpu_pressure_ranked"
        assert older.policy.action == newer.policy.action == "KEEP"
        assert runtime.next_timeout() == pytest.approx(0.1)
        clock[0] += 0.101
        runtime.maintenance()  # Idle path: no further workflow or GPU step.
    else:
        assert runtime.next_timeout() is None
    victim, survivor = (older, newer) if loser == "old" else (newer, older)
    assert victim.policy.action == "DROP"
    assert survivor.policy.action == "KEEP"
    assert (
        runtime.records[victim.handle.descriptor_id].revisions[0]["released_blocks"] > 0
    )
    assert runtime.metrics["rebalance_actions"] == 1
    assert runtime.next_timeout() is None
    manager.pool.free_blocks(taken)


@pytest.mark.parametrize("terminal", [False, True])
def test_pressure_keeps_pending_prefix_until_tool_inputs_or_terminal(control, terminal):
    manager, clock = control
    runtime = _pressure_runtime(control)
    descriptor, _ = finish(control)
    taken = manager.pool.get_new_blocks(manager.free_capacity()["headroom"] - 2)
    pending = {**_blocked(descriptor, clock, None), "inputs_pending": True}
    runtime.update(pending)
    record = runtime.records[descriptor.handle.descriptor_id]
    assert record.receipt["action"] == "KEEP" and record.receipt["status"] == "APPLIED"
    assert "queue_wait_estimate" not in record.inputs
    for _ in range(3):
        clock[0] += 1
        manager.poll()
        runtime.poll()
        assert runtime.pressure
        assert runtime.next_timeout() is None
        assert descriptor.policy_version == 1 and descriptor.policy.action == "KEEP"
        assert not record.revisions
    resolved = {**_blocked(descriptor, clock, None), "terminal": terminal}
    result = runtime.update(resolved)
    # Without calibration the normal pressure fallback is OFFLOAD after a miss.
    assert result["receipt"]["action"] == ("DROP" if terminal else "OFFLOAD")
    assert (
        result["decision_inputs"]["decision_monotonic"]
        > pending["observed_at_monotonic"]
    )
    runtime.update(pending)  # A delayed duplicate cannot reinstate the initial KEEP.
    assert descriptor.policy_version == 2
    manager.pool.free_blocks(taken)


def test_rebalance_is_idle_without_pressure_or_when_gate_is_disabled(control):
    manager, clock = control
    for gate in (True, False):
        runtime = _pressure_runtime(control, headroom_keep=gate)
        name = f"call-{gate}"
        hashes = [BlockHash(f"{name}{i}".encode()) for i in range(8)]
        descriptor, _ = finish(control, name, name, hashes=hashes)
        runtime.update(_blocked(descriptor, clock, 100.0))
        clock[0] += 0.2
        runtime.poll()
        assert runtime.metrics["rebalance_actions"] == 0
        assert not runtime.records[descriptor.handle.descriptor_id].revisions


@pytest.mark.parametrize("initially_backed", [False, True])
def test_pressure_reprices_cpu_coverage_since_placement(
    full_attention_control, initially_backed
):
    from flowpilot.scheduling.cost import TransferCalibration

    manager, clock = full_attention_control
    runtime = _calibrated_pressure_runtime(full_attention_control)
    # A new write costs more than a cold prefill. A restore alone costs less.
    runtime.cost_model = runtime.cost_model.model_copy(
        update={
            "offload": TransferCalibration(fixed_seconds=0.08, seconds_per_byte=1e-8),
            "restore": TransferCalibration(fixed_seconds=0.001, seconds_per_byte=1e-8),
        }
    )
    descriptor, _ = finish(full_attention_control, computed=32)
    keys = list(descriptor.objects)
    assert keys

    def back_on_cpu():
        manager.cpu.prepare_store(keys, descriptor.context)
        manager.cpu.complete_store(keys, descriptor.context)

    if initially_backed:
        back_on_cpu()
    first = runtime.update(_blocked(descriptor, clock, 20))
    assert first["decision"]["action"] == "KEEP"
    initial_alternative = "OFFLOAD" if initially_backed else "DROP"
    assert first["decision_inputs"]["evict_action"] == initial_alternative
    if initially_backed:
        for key in keys:
            manager.cpu.evict_if_idle(key, manager.cpu.replica_state(key)[1])
    else:
        back_on_cpu()
    borrowed = manager.pool.get_new_blocks(manager.free_capacity()["headroom"] - 2)
    clock[0] += 0.2
    runtime.poll()
    assert descriptor.policy.action == ("DROP" if initially_backed else "OFFLOAD")
    manager.pool.free_blocks(borrowed)


def _pending_pressure_offload(control):
    manager, clock = control
    runtime = _pressure_runtime(control)
    descriptor, _ = finish(control)
    assert runtime.next_timeout() is None
    runtime.update(_blocked(descriptor, clock, 100.0))
    assert runtime.next_timeout() is None
    manager.pool.get_new_blocks(manager.free_capacity()["headroom"] - 2)
    clock[0] += 0.2
    runtime.poll()
    record = runtime.records[descriptor.handle.descriptor_id]
    assert record.decision.action == "OFFLOAD"
    assert record.receipt["status"] == "ACCEPTED"
    assert runtime.next_timeout() is not None
    return runtime, descriptor, record


def _finish_store_jobs(manager, *, partial=False):
    jobs = list(manager.connector._jobs)
    assert jobs
    if partial:
        assert len(jobs) > 1
    failed = jobs[:1] if partial else jobs
    manager.connector.update_connector_output(
        KVConnectorOutput(
            kv_connector_worker_meta=OffloadingWorkerMetadata(
                completed_jobs={j: manager.connector.config.num_workers for j in jobs},
                failed_jobs={j: ["worker copy failed"] for j in failed},
            )
        )
    )
    manager.poll()


def test_pressure_offload_completion_is_observed_without_another_update(control):
    manager, _ = control
    runtime, descriptor, record = _pending_pressure_offload(control)
    operation_id = record.receipt["operation_id"]
    complete_jobs(manager)
    manager.poll()
    assert manager.operations[operation_id].receipt.status is ActionStatus.APPLIED
    runtime.maintenance()
    assert record.receipt["status"] == "APPLIED"
    assert record.receipt["operation_id"] == operation_id
    assert runtime.snapshot()["sources"][0]["receipt"]["status"] == "APPLIED"
    assert runtime.next_timeout() is None
    assert query(manager, descriptor).cpu_standalone_tokens == 32


@pytest.mark.parametrize("partial", [False, True], ids=["failed", "partial"])
def test_pressure_offload_retries_after_deadline_without_another_update(
    control, partial
):
    manager, clock = control
    runtime, descriptor, record = _pending_pressure_offload(control)
    operation_id = record.receipt["operation_id"]
    retry_at = record.retry_at
    _finish_store_jobs(manager, partial=partial)
    runtime.maintenance()
    assert record.receipt["status"] == ("PARTIAL" if partial else "FAILED")
    assert record.receipt["operation_id"] == operation_id
    assert descriptor.policy_version == 2
    assert runtime.next_timeout() == pytest.approx(retry_at - clock[0])
    clock[0] = retry_at - 0.01
    runtime.maintenance()
    assert descriptor.policy_version == 2
    clock[0] = retry_at + 0.01
    runtime.maintenance()
    assert descriptor.policy_version == 3
    assert record.receipt["operation_id"] != operation_id
    assert record.receipt["status"] == "ACCEPTED"
    complete_jobs(manager)
    manager.poll()
    runtime.maintenance()
    assert record.receipt["status"] == "APPLIED"
    assert runtime.next_timeout() is None


def test_pressure_offload_stops_retrying_after_gpu_source_is_lost(control):
    manager, clock = control
    runtime, descriptor, record = _pending_pressure_offload(control)
    _finish_store_jobs(manager)
    runtime.maintenance()
    assert record.receipt["status"] == "FAILED"
    # The failed copy released its source references; native allocation may now
    # reuse every remaining free GPU block before the retry runs.
    manager.pool.get_new_blocks(manager.pool.get_num_free_blocks())
    clock[0] = record.retry_at + 0.01
    runtime.maintenance()
    assert record.receipt["status"] == "FAILED"
    assert record.receipt["skipped_reasons"]["SOURCE_LOST"] > 0
    version = descriptor.policy_version
    assert runtime.next_timeout() is None
    clock[0] += 10
    runtime.maintenance()
    assert descriptor.policy_version == version
    assert runtime.next_timeout() is None


@pytest.mark.parametrize("successor", [False, True], ids=["superseded", "invalidated"])
def test_pressure_retry_does_not_replace_newer_policy_or_successor(control, successor):
    manager, clock = control
    runtime, descriptor, record = _pending_pressure_offload(control)
    _finish_store_jobs(manager)
    if successor:
        binding = descriptor.handle.binding.model_copy(
            update={"request_id": "next", "llm_call_id": "next"}
        )
        manager.on_request(
            SimpleNamespace(
                request_id="next",
                kv_transfer_params={BINDING_KEY: binding.model_dump()},
            )
        )
        assert descriptor.invalidated
    else:
        manager.apply(command(manager, descriptor, "KEEP", version=3))
    version = descriptor.policy_version
    clock[0] = record.retry_at + 0.01
    runtime.maintenance()
    assert descriptor.policy_version == version
    assert runtime.next_timeout() is None


def test_terminal_drop_supersedes_due_offload_retry(control):
    manager, clock = control
    runtime, descriptor, record = _pending_pressure_offload(control)
    _finish_store_jobs(manager)
    runtime.maintenance()
    clock[0] = record.retry_at + 0.01
    result = runtime.update(
        {**_blocked(descriptor, clock, 100.0), "phase": "TERMINAL", "terminal": True}
    )
    assert result["receipt"]["action"] == "DROP"
    assert descriptor.policy_version == 3  # No obsolete OFFLOAD retry before DROP.
    assert runtime.next_timeout() is None
    clock[0] += 10
    runtime.maintenance()
    assert descriptor.policy_version == 3


@pytest.mark.parametrize("epoch_changed", [False, True], ids=["expired", "new_epoch"])
def test_pending_retention_is_removed_when_its_record_expires(control, epoch_changed):
    manager, clock = control
    runtime, _, record = _pending_pressure_offload(control)
    if epoch_changed:
        manager.invalidate()
    else:
        clock[0] = record.expires_at + 0.01
    runtime.maintenance()
    assert not runtime.records
    assert runtime.next_timeout() is None


def test_expired_pressure_operation_does_not_fail_engine_maintenance(control):
    manager, clock = control
    runtime, descriptor, record = _pending_pressure_offload(control)
    operation_id = record.receipt["operation_id"]
    complete_jobs(manager)
    manager.poll()
    manager.operations.pop(operation_id)
    runtime.maintenance()
    assert runtime.next_timeout() is None
    version = descriptor.policy_version
    clock[0] += 10
    runtime.maintenance()
    assert descriptor.policy_version == version
