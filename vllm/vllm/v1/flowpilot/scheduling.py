# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""FlowPilot ordering and wait observations owned by the native scheduler.

This object holds request timestamps, not another admission queue. Resource
allocation, running requests, asynchronous KV loads and preemption remain owned
by Scheduler. Only requests which have never acquired engine resources are
ranked; resumed requests keep their native positions.
"""

from __future__ import annotations

import hashlib
import json
import time
import uuid
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from flowpilot.scheduling.admission import AdmissionConfig
from flowpilot.scheduling.cost import RequestWork, estimate_work
from flowpilot.scheduling.wait_feedback import AdmissionWaitFeedback, QueueWaitEstimate

if TYPE_CHECKING:
    from vllm.v1.core.sched.scheduler import Scheduler
    from vllm.v1.request import Request


@dataclass
class _RequestTiming:
    entered_at: float
    sequence: int
    admitted_at: float | None = None


class NativeAdmissionPolicy:
    def __init__(
        self,
        scheduler: Scheduler,
        config: AdmissionConfig,
        *,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.scheduler = scheduler
        self.config = config
        self.clock = clock
        self._timings: dict[str, _RequestTiming] = {}
        self._sequence = 0
        self._wait = AdmissionWaitFeedback(config.wait_feedback)
        self._admitted = 0
        self._cancelled_waits = 0
        self._cancelled_wait_ms = 0.0
        self._unadmitted_terminals = 0
        self._sweeps = 0
        self._last_sweep: dict[str, Any] | None = None
        self._last_admission: dict[str, Any] | None = None
        self._gpu_identity: tuple[str, str] | None = None
        if config.enabled and scheduler.policy.value != "fcfs":
            raise ValueError(
                "FlowPilot waiting ordering requires scheduling_policy=fcfs; "
                "native priority also controls running-request preemption"
            )
        if config.adaptive.enabled:
            raise ValueError(
                "FlowPilot embedded admission does not use gateway adaptive credits; "
                "disable admission.adaptive and configure native engine capacity"
            )

    def on_enqueue(self, request: Request) -> None:
        if request.request_id in self._timings:
            raise ValueError("duplicate native admission request")
        self._sequence += 1
        self._timings[request.request_id] = _RequestTiming(self.clock(), self._sequence)

    def on_admitted(self, request: Request) -> None:
        timing = self._timings[request.request_id]
        if timing.admitted_at is not None:
            return
        now = self.clock()
        timing.admitted_at = now
        self._wait.record(dispatched_at=now, entered_at=timing.entered_at)
        self._admitted += 1
        self._last_admission = {
            "request_id": request.request_id,
            "queue_entered_monotonic": timing.entered_at,
            "first_admitted_monotonic": now,
            "queue_wait_ms": (now - timing.entered_at) * 1000,
            "source": "engine_first_resource_admission",
        }

    def on_finished(self, request: Request) -> None:
        timing = self._timings.pop(request.request_id, None)
        if timing is not None and timing.admitted_at is None:
            self._unadmitted_terminals += 1
            if request.status.name == "FINISHED_ABORTED":
                self._cancelled_waits += 1
                self._cancelled_wait_ms += (self.clock() - timing.entered_at) * 1000

    def queue_wait_estimate(self) -> QueueWaitEstimate:
        # Zero is justified for an idle, unpaused engine. A running engine with
        # no measured waits remains unknown rather than inventing free credit.
        idle = (
            not self.scheduler.waiting
            and not self.scheduler.skipped_waiting
            and not self.scheduler.running
            and self.scheduler.num_waiting_for_streaming_input == 0
            and self.scheduler.pause_state.name == "UNPAUSED"
            and self.scheduler.kv_cache_manager.block_pool.get_num_free_blocks()
            > self.scheduler.kv_cache_manager.watermark_blocks
        )
        result = self._wait.estimate(now=self.clock(), idle_capacity=idle)
        return result.model_copy(
            update={
                "schema_version": "engine-admission-wait-v1",
                "source": "engine:" + result.source,
            }
        )

    def _is_candidate(self, request: Request) -> bool:
        timing = self._timings.get(request.request_id)
        return (
            timing is not None
            and timing.admitted_at is None
            and request.status.name == "WAITING"
            and request.num_preemptions == 0
            and not request.num_stale_output_tokens
        )

    def _observe_work(self, request: Request, load: Any, now: float) -> RequestWork:
        if self.config.cost_model is None:
            return RequestWork(
                prompt_tokens=request.num_prompt_tokens,
                cost_basis="unknown:no_calibration",
            )
        control = self.scheduler.kv_control
        if control is None:
            observation = self._gpu_observation(request, now)
            return estimate_work([observation], self.config.cost_model, observed_at=now)
        observation = control.query_target(
            request,
            control.identity.engine_epoch,
            request.request_id,
            run_maintenance=False,
        ).model_dump(mode="json")
        observation["prefill_load"] = load
        return estimate_work([observation], self.config.cost_model, observed_at=now)

    def _gpu_observation(self, request: Request, now: float) -> dict[str, Any]:
        """Read native local cache without requiring a CPU offload backend.

        No get_computed_blocks call here: that helper may emit cache events.
        The coordinator lookup neither allocates nor acquires block references.
        CPU recovery is unknown if no KV-control observer is installed.
        """
        from vllm.v1.kv_control.identity import inference_config_hash

        scheduler = self.scheduler
        cache = scheduler.kv_cache_manager
        config = scheduler.vllm_config
        groups = cache.kv_cache_config.kv_cache_groups
        if self._gpu_identity is None:
            identity = {
                "model": config.model_config.model,
                "revision": config.model_config.revision,
                "dtype": str(config.model_config.dtype),
                "config_hash": inference_config_hash(config),
                "hash_tokens": cache.block_pool.hash_block_size,
                "groups": [repr(group.kv_cache_spec) for group in groups],
                "tp": config.parallel_config.tensor_parallel_size,
            }
            self._gpu_identity = (
                uuid.uuid4().hex,
                hashlib.sha256(
                    json.dumps(identity, sort_keys=True).encode()
                ).hexdigest(),
            )
        epoch, digest = self._gpu_identity
        prompt = request.num_prompt_tokens
        hit = 0
        params = request.sampling_params
        if cache.prefix_cache_lookup_enabled(request) and not (
            params is not None and params.prompt_logprobs is not None
        ):
            _, hit, _ = cache.coordinator.find_longest_cache_hit(
                request.block_hashes, max(0, prompt - 1)
            )
        load = None
        blocks = {group.kv_cache_spec.block_size for group in groups}
        if len(blocks) == 1:
            running = [r for r in scheduler.running if not r.is_finished()]
            decodes = [
                r
                for r in running
                if not r.is_prefill_chunk
                and r.num_computed_tokens >= r.num_prompt_tokens
            ]
            load = {
                "schema_version": 1,
                "basis": "running_decode_snapshot",
                "engine_epoch": epoch,
                "engine_identity_digest": digest,
                "observed_at_monotonic": now,
                "decode_requests": len(decodes),
                "decode_context_tokens": sum(r.num_tokens for r in decodes),
                "active_prefill_requests": len(running) - len(decodes),
                "token_budget": scheduler.max_num_scheduled_tokens,
                "max_num_seqs": scheduler.max_num_running_reqs,
                "block_tokens": next(iter(blocks)),
                "max_model_len": scheduler.max_model_len,
                "async_scheduling": bool(config.scheduler_config.async_scheduling),
                "enable_chunked_prefill": (
                    config.scheduler_config.enable_chunked_prefill
                ),
                "mamba_cache_mode": config.cache_config.mamba_cache_mode,
            }
        return {
            "query_id": request.request_id,
            "engine_epoch": epoch,
            "engine_identity_digest": digest,
            "state_version": scheduler.current_step,
            "reuse_basis": "TARGET_REQUEST",
            "prompt_tokens": prompt,
            "gpu_ready_tokens": hit,
            "recoverable_tokens": None,
            "cpu_load_object_bytes": None,
            "prefill_load": load,
        }

    def reorder_waiting(self) -> None:
        """Refresh one full selection snapshot at an actual admission opportunity.

        In FCFS the native scheduler traverses skipped_waiting before waiting.
        Replacing candidate slots in that combined traversal ranks fresh requests
        across both containers without moving resumed/blocked requests out of
        their native positions. No request is duplicated or held elsewhere.
        """
        if not self.config.enabled:
            return
        scheduler = self.scheduler
        skipped = list(scheduler.skipped_waiting)
        waiting = list(scheduler.waiting)
        traversal = skipped + waiting
        # A completed grammar is ready now, so include it in this same sweep.
        # KV recovery and preempted requests retain the native promotion path.
        for request in traversal:
            if request.status.name == "WAITING_FOR_STRUCTURED_OUTPUT_GRAMMAR":
                scheduler._try_promote_blocked_waiting_request(request)
        slots = [
            i for i, request in enumerate(traversal) if self._is_candidate(request)
        ]
        if not slots:
            return
        now = self.clock()
        load = None
        if scheduler.kv_control is not None and self.config.cost_model is not None:
            from vllm.v1.kv_control.manager import prefill_load_snapshot

            snapshot = prefill_load_snapshot(scheduler, scheduler.kv_control)
            load = snapshot.model_dump(mode="json") if snapshot is not None else None
        work = (
            {
                traversal[i].request_id: self._observe_work(traversal[i], load, now)
                for i in slots
            }
            if self.config.policy == "wait_cost"
            else {}
        )
        missing = Counter(
            value.cost_basis for value in work.values() if value.cost_seconds is None
        )
        basis = (
            "fifo:configured"
            if self.config.policy == "fifo"
            else "fifo:cost_unknown"
            if missing
            else "wait_cost"
        )

        def key(request: Request) -> tuple[float, int]:
            timing = self._timings[request.request_id]
            if basis == "wait_cost":
                cost = work[request.request_id].cost_seconds
                assert cost is not None
                return timing.entered_at + cost, timing.sequence
            return float(timing.sequence), timing.sequence

        ranked = sorted((traversal[i] for i in slots), key=key)
        for index, request in zip(slots, ranked, strict=True):
            traversal[index] = request
        scheduler.skipped_waiting.remove_requests(skipped)
        scheduler.waiting.remove_requests(waiting)
        for request in traversal[: len(skipped)]:
            scheduler.skipped_waiting.add_request(request)
        for request in traversal[len(skipped) :]:
            scheduler.waiting.add_request(request)
        self._sweeps += 1
        self._last_sweep = {
            "sweep": self._sweeps,
            "candidate_count": len(slots),
            "ordering_basis": basis,
            "cost_unknown_reasons": dict(missing),
            "observed_at_monotonic": now,
        }

    def snapshot(self) -> dict[str, Any]:
        return {
            "enabled": self.config.enabled,
            "owner": "vllm_engine_core",
            "external_queue": False,
            "policy": self.config.policy,
            "waiting": sum(t.admitted_at is None for t in self._timings.values()),
            # Admitted requests may still be loading CPU KV or be preempted.
            # Report the native running list separately for concurrency evidence.
            "running": len(self.scheduler.running),
            "admitted_active": sum(
                t.admitted_at is not None for t in self._timings.values()
            ),
            "admitted_count": self._admitted,
            "cancelled_wait_count": self._cancelled_waits,
            "cancelled_wait_ms": self._cancelled_wait_ms,
            "unadmitted_terminal_count": self._unadmitted_terminals,
            "queue_wait": self.queue_wait_estimate().model_dump(),
            "last_sweep": self._last_sweep,
            "last_admission": self._last_admission,
        }
