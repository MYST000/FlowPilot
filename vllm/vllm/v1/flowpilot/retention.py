"""Engine-owned response retention, driven by workflow facts over IPC.

While Tool inputs are pending, the engine gives the prefix a KEEP preference.
Once the inputs arrive, a resident prefix gets KEEP with GPU headroom. Under
pressure, eligible KEEPs compete by recovery cost per block over predicted
hold time. This runtime runs in the EngineCore thread. KVControlManager owns
references, transfers and receipts.
"""

from __future__ import annotations

import heapq
import logging
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING, Any, Literal
from uuid import uuid4

from flowpilot.scheduling.cost import OfflineCostModel
from flowpilot.scheduling.retention_policy import (
    Action,
    Capabilities,
    PrefixObservation,
    RetentionConfig,
    RetentionDecision,
    choose_retention,
    eviction_choice,
    hold_seconds,
    pressure_thresholds,
    reclaim_score,
    update_pressure,
)
from flowpilot.scheduling.wait_feedback import QueueWaitEstimate
from pydantic import BaseModel, ConfigDict, Field

from vllm.v1.kv_control.errors import KVControlError
from vllm.v1.kv_control.protocol import (
    CallBinding,
    OperationQuery,
    PolicyRequest,
    PrefillLoadSnapshot,
    PrefixObservation as EnginePrefixObservation,
    QueryRequest,
)

if TYPE_CHECKING:
    from vllm.v1.kv_control.manager import Descriptor

logger = logging.getLogger(__name__)


class RetentionDemand(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    schema_version: Literal[1] = 1
    binding: CallBinding
    descriptor_id: str = Field(min_length=1)
    expected_engine_epoch: str = Field(min_length=1)
    tail_version: int = Field(ge=0)
    phase: Literal["EMPTY", "ACTIVE", "BLOCKED", "READY", "TERMINAL"]
    tool_gap_seconds: float | None = Field(default=None, ge=0)
    observed_at_monotonic: float = Field(ge=0)
    prediction_failed: bool = False
    inputs_pending: bool = False
    terminal: bool = False


@dataclass
class _FrozenResponse:
    binding: CallBinding
    tail_version: int
    decision: RetentionDecision
    inputs: dict[str, Any]
    expires_at: float
    receipt: dict[str, Any] | None = None
    pending_command: PolicyRequest | None = None
    retry_at: float = 0.0
    terminal: bool = False
    phase: str = "BLOCKED"
    demand_observed_at: float | None = None
    reuse_deadline: float | None = None
    evict_action: str | None = None
    evict_loss_seconds: float | None = None
    gpu_blocks: int = 0
    revisions: list[dict[str, Any]] | None = None
    maintenance_error: str | None = None


class EngineRetentionRuntime:
    def __init__(
        self,
        scheduler: Any,
        config: RetentionConfig,
        cost_model: OfflineCostModel | None,
        *,
        load_snapshot: Callable[[Any, Any], Any] | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.scheduler = scheduler
        self.control = scheduler.kv_control
        if self.control is None:
            raise KVControlError("KV_CONTROL_DISABLED")
        self.config = config
        self.cost_model = cost_model
        self.clock = clock
        if load_snapshot is None:
            from vllm.v1.kv_control.manager import prefill_load_snapshot

            load_snapshot = prefill_load_snapshot
        self.load_snapshot = load_snapshot
        self.epoch = self.control.identity.engine_epoch
        self.records: dict[str, _FrozenResponse] = {}
        self._pending: set[str] = set()
        self.deadlines: list[tuple[float, str]] = []
        self.pressure = False
        self.next_rebalance = 0.0
        self._rank_pending = False
        self.metrics: dict[str, float] = {
            "rebalance_rounds": 0,
            "rebalance_actions": 0,
            "rebalance_seconds": 0.0,
        }

    def poll(self) -> None:
        self.maintenance()
        self._rebalance(self.clock())

    def maintenance(self) -> None:
        """Follow unfinished operations after native control maintenance."""
        self._expire()
        now = self.clock()
        for descriptor_id in tuple(self._pending):
            record = self.records[descriptor_id]
            try:
                self._advance_operation(
                    descriptor_id, record, now, run_maintenance=False
                )
            except KVControlError as exc:
                self._pending.discard(descriptor_id)
                record.pending_command = None
                record.maintenance_error = exc.code
                logger.warning(
                    "Retention operation tracking stopped for %s: %s",
                    descriptor_id,
                    exc.code,
                )

        if self._rank_pending:
            self._rebalance(now)

    def next_timeout(self) -> float | None:
        deadline = self.next_rebalance if self._rank_pending else None
        if self._pending:
            retry_at = min(self.records[did].retry_at for did in self._pending)
            deadline = retry_at if deadline is None else min(deadline, retry_at)
        return max(0.0, deadline - self.clock()) if deadline is not None else None

    @staticmethod
    def _retryable(record: _FrozenResponse) -> bool:
        receipt = record.receipt
        return bool(
            not record.terminal
            and record.maintenance_error is None
            and receipt is not None
            and receipt["action"] == "OFFLOAD"
            and receipt["status"] in {"FAILED", "PARTIAL"}
            and not receipt["skipped_reasons"].get("SOURCE_LOST")
        )

    def _track_operation(self, descriptor_id: str, record: _FrozenResponse) -> None:
        self._pending.discard(descriptor_id)
        if (
            record.maintenance_error is None
            and record.receipt is not None
            and (record.receipt["status"] == "ACCEPTED" or self._retryable(record))
        ):
            self._pending.add(descriptor_id)

    def _advance_operation(
        self,
        descriptor_id: str,
        record: _FrozenResponse,
        now: float,
        *,
        run_maintenance: bool = True,
    ) -> None:
        if record.pending_command is not None:
            record.receipt = self.control.apply(record.pending_command).model_dump(
                mode="json"
            )
            record.pending_command = None
            record.retry_at = now + self.config.refresh_seconds
        if record.receipt is not None and record.receipt["status"] == "ACCEPTED":
            receipt = self.control.status(
                OperationQuery(
                    owner_scope=record.binding.owner_scope,
                    expected_engine_epoch=self.epoch,
                    operation_id=record.receipt["operation_id"],
                ),
                # Engine hooks already progressed every native operation once.
                # Polling again per receipt would make this O(pending * active).
                run_maintenance=run_maintenance,
            )
            if receipt.status == "ACCEPTED":
                # Native ACCEPTED receipts stay fixed until completion.
                record.retry_at = now + self.config.refresh_seconds
            else:
                record.receipt = receipt.model_dump(mode="json")
        if self._retryable(record):
            descriptor = self.control.descriptors.get(descriptor_id)
            # A successor or another policy ends ownership of this retry.
            if (
                descriptor is None
                or descriptor.invalidated
                or descriptor.policy is None
                or descriptor.policy.action_id != record.receipt["action_id"]
            ):
                self._pending.discard(descriptor_id)
                return
            if now >= record.retry_at:
                self._issue(
                    descriptor_id, record, "OFFLOAD", record.decision.reason, now
                )
        self._track_operation(descriptor_id, record)

    def _expire(self) -> None:
        if self.epoch != self.control.identity.engine_epoch:
            self.epoch = self.control.identity.engine_epoch
            self.records.clear()
            self._pending.clear()
            self.deadlines.clear()
            self._rank_pending = False
            self.next_rebalance = 0.0
            self.pressure = False
        now = self.clock()
        while self.deadlines and self.deadlines[0][0] <= now:
            _, descriptor_id = heapq.heappop(self.deadlines)
            self.records.pop(descriptor_id, None)
            self._pending.discard(descriptor_id)

    def _policy_capabilities(self, load: PrefillLoadSnapshot | None) -> Capabilities:
        caps = self.control.capabilities().model_dump()
        caps["prefill_cost_context"] = load is not None
        return Capabilities.model_validate(caps)

    @staticmethod
    def _policy_observation(
        raw: EnginePrefixObservation, load: PrefillLoadSnapshot | None
    ) -> PrefixObservation:
        return PrefixObservation.model_validate(
            raw.model_copy(update={"prefill_load": load}).model_dump()
        )

    def _pressure_eviction(
        self,
        descriptor: Descriptor,
        load: PrefillLoadSnapshot | None,
        capabilities: Capabilities,
    ) -> tuple[Action | None, float | None]:
        # The original KEEP can outlive new native CPU writes. Sample actual
        # coverage here without running global maintenance for each candidate.
        raw = self.control._observe(descriptor)
        return eviction_choice(
            capabilities, self._policy_observation(raw, load), self.cost_model
        )

    def _gpu_pressure(self) -> tuple[bool, dict[str, Any]]:
        """Hysteresis over blocks allocatable without touching KEEP: O(1)."""
        capacity = self.control.free_capacity()
        total = self.control.pool.num_gpu_blocks - 1
        enter, leave = pressure_thresholds(self.config, total)
        self.pressure = update_pressure(
            self.pressure, capacity["headroom"], enter, leave
        )
        return self.pressure, {
            **capacity,
            "pressure_enter_blocks": enter,
            "pressure_exit_blocks": leave,
            "gpu_pressure": self.pressure,
        }

    def _rebalance(self, now: float) -> None:
        """Reclaim lowest-score KEEPs until their blocks cover the headroom deficit."""
        if not self.config.headroom_keep or now < self.next_rebalance:
            return
        self._rank_pending = False
        self.next_rebalance = now + self.config.rebalance_interval_seconds
        pressure, capacity = self._gpu_pressure()
        if not pressure:
            return
        started = time.perf_counter()
        deficit = capacity["pressure_exit_blocks"] - capacity["headroom"]
        candidates = {}
        for descriptor_id, record in self.records.items():
            if (
                record.terminal
                or record.decision.action != "KEEP"
                or record.evict_action is None  # Includes KEEP awaiting Tool inputs.
                or record.receipt is None
                or record.receipt["status"] != "APPLIED"
            ):
                continue
            descriptor = self.control.descriptors.get(descriptor_id)
            if descriptor is None or descriptor.invalidated:
                continue
            # A factually READY line can still wait in the inference queue.
            # Once its estimated wait elapses, it is due now, not an overdue Tool.
            if record.phase == "READY" and record.reuse_deadline is not None:
                hold = max(0.0, record.reuse_deadline - now)
            else:
                hold = hold_seconds(record.reuse_deadline, now, self.config)
            candidates[descriptor_id] = (len(candidates), descriptor, record, hold)

        # The engine thread owns this sweep. Decode load is stable, while a
        # single action can change both shared GPU ownership and the CPU
        # objects ready or in flight for another prefix.
        load = self.load_snapshot(self.scheduler, self.control) if candidates else None
        caps = self._policy_capabilities(load) if candidates else None
        actions = 0
        while deficit > 0 and candidates:
            best = None
            margins = self.control.exclusive_keep_counts()
            for did, blocks in margins.items():
                if did not in candidates:
                    continue
                order, descriptor, record, hold = candidates[did]
                assert caps is not None
                try:
                    action, loss = self._pressure_eviction(descriptor, load, caps)
                except KVControlError:
                    del candidates[did]
                    continue
                if action is None or (record.phase == "READY" and loss is None):
                    continue
                score = reclaim_score(loss, blocks, hold, self.config)
                rank = (score, -hold, -blocks, order)
                if best is None or rank < best[0]:
                    best = (rank, did, action, loss, blocks)
            if best is None:
                break
            rank, descriptor_id, action, loss, released = best
            _, descriptor, record, hold = candidates.pop(descriptor_id)
            reason = f"gpu_pressure_reclaim:{action.lower()}"
            headroom_before_action = self.control.free_capacity()["headroom"]
            try:
                self._issue(descriptor_id, record, action, reason, now)
            except KVControlError:
                # Expired or superseded meanwhile; never fail a scheduler step.
                continue
            assert record.receipt is not None
            if (
                descriptor.policy is None
                or descriptor.policy.action_id != record.receipt["action_id"]
            ):
                # A stale or unsupported command never replaced the KEEP.
                continue
            record.decision = RetentionDecision(action, reason)
            record.revisions = (record.revisions or []) + [
                {
                    "monotonic": now,
                    "action": action,
                    "score": rank[0],
                    "evict_loss_seconds": loss,
                    "phase": record.phase,
                    "reuse_deadline": record.reuse_deadline,
                    "hold_seconds": hold,
                    "released_blocks": released,
                    "headroom": capacity["headroom"],
                    "headroom_before_action": headroom_before_action,
                }
            ]
            # The accepted policy removed this descriptor's soft protection,
            # even if a store still pins its sources or completes only partly.
            # Physical GPU reclamation is reported separately by the receipt.
            deficit -= released
            actions += 1
        self.metrics["rebalance_rounds"] += 1
        self.metrics["rebalance_actions"] += actions
        self.metrics["rebalance_seconds"] += time.perf_counter() - started

    def _issue(
        self,
        descriptor_id: str,
        record: _FrozenResponse,
        action: str,
        decision_ref: str,
        now: float,
    ) -> None:
        descriptor = self.control._get(
            descriptor_id, record.binding.owner_scope, self.epoch
        )
        action_id = "kv-action-" + uuid4().hex
        version = descriptor.policy_version
        command = PolicyRequest(
            action_id=action_id,
            idempotency_key=action_id,
            action=action,
            descriptor_id=descriptor_id,
            owner_scope=record.binding.owner_scope,
            expected_engine_epoch=self.epoch,
            expected_policy_version=version,
            policy_version=version + 1,
            source_llm_call_id=record.binding.llm_call_id,
            expected_tail_request_id=record.binding.request_id,
            expected_tail_version=record.tail_version,
            decision_ref=decision_ref,
        )
        record.pending_command = command
        record.maintenance_error = None
        record.receipt = self.control.apply(command).model_dump(mode="json")
        record.pending_command = None
        record.retry_at = now + self.config.refresh_seconds
        self._track_operation(descriptor_id, record)

    def _timing(
        self, demand: RetentionDemand, now: float
    ) -> tuple[dict[str, Any], float | None]:
        admission = getattr(self.scheduler, "flowpilot_admission", None)
        queue = (
            admission.queue_wait_estimate()
            if admission is not None
            else QueueWaitEstimate(
                source="engine_admission_unavailable", observed_at_monotonic=now
            )
        )
        age = max(0.0, now - demand.observed_at_monotonic)
        gap = None
        if demand.tool_gap_seconds is not None:
            gap = max(0.0, demand.tool_gap_seconds - age)
        elif demand.phase == "READY":
            gap = 0.0
        wait = (
            0.0
            if self.config.window_basis == "tool_only"
            else queue.estimate_ms / 1000
            if queue.estimate_ms is not None
            else None
        )
        window = gap + wait if gap is not None and wait is not None else None
        # Preserve the Tool estimate when queue feedback has no samples yet.
        hold = None
        if gap is not None and (
            demand.phase == "READY" or not demand.prediction_failed
        ):
            hold = gap + (wait or 0.0)
        return {
            "window_basis": self.config.window_basis,
            "tool_gap_seconds": gap,
            "queue_wait_estimate": queue.model_dump(),
            "retention_window_seconds": window,
            "prediction_failed": demand.prediction_failed,
        }, now + hold if hold is not None else None

    def update(self, payload: dict[str, Any]) -> dict[str, Any]:
        demand = RetentionDemand.model_validate(payload)
        self._expire()
        now = self.clock()
        if demand.expected_engine_epoch != self.epoch:
            raise KVControlError("STALE_ENGINE_EPOCH")
        descriptor = self.control._get(
            demand.descriptor_id, demand.binding.owner_scope, self.epoch
        )
        if descriptor.handle.binding != demand.binding:
            raise KVControlError("RETENTION_BINDING_MISMATCH")
        if descriptor.invalidated and not demand.terminal:
            raise KVControlError("STALE_RETENTION_DEMAND")
        record = self.records.get(demand.descriptor_id)
        if record is not None and (
            record.binding != demand.binding
            or record.tail_version != demand.tail_version
        ):
            raise KVControlError("RETENTION_VERSION_CONFLICT")
        new_record = record is None
        waiting = demand.inputs_pending and not demand.terminal
        select_placement = not waiting and (
            record is None or record.decision.reason == "awaiting_tool_inputs"
        )
        # An existing KEEP can acquire new readiness facts without reissuing
        # its placement. Retransmissions and older facts have no effect.
        refresh_rank = (
            record is not None
            and not select_placement
            and not waiting
            and not demand.terminal
            and not record.terminal
            and record.decision.action == "KEEP"
            and record.demand_observed_at is not None
            and demand.observed_at_monotonic > record.demand_observed_at
        )
        if new_record or select_placement or refresh_rank:
            age = now - demand.observed_at_monotonic
            if not demand.terminal and (
                age < 0 or age > self.config.observation_ttl_seconds
            ):
                raise KVControlError("RETENTION_DEMAND_EXPIRED")
        if record is None:
            if waiting and not self.control.capabilities().gpu_retention_preference:
                return {"schema_version": 1}
            record = _FrozenResponse(
                demand.binding,
                demand.tail_version,
                RetentionDecision("KEEP", "awaiting_tool_inputs"),
                {"held_for_tool_inputs_since_monotonic": now} if waiting else {},
                descriptor.handle.expires_at_monotonic,
            )
        if select_placement:
            raw = self.control.query(
                QueryRequest(
                    descriptor_id=demand.descriptor_id,
                    owner_scope=demand.binding.owner_scope,
                    expected_engine_epoch=self.epoch,
                )
            )
            load = self.load_snapshot(self.scheduler, self.control)
            observation = self._policy_observation(raw, load)
            capabilities = self._policy_capabilities(load)
            pressure, capacity = self._gpu_pressure()
            free = self.control.pool.get_num_free_blocks()
            evict_action, evict_loss = eviction_choice(
                capabilities, observation, self.cost_model
            )
            timing, deadline = self._timing(demand, now)
            decision = choose_retention(
                config=self.config,
                capabilities=capabilities,
                observation=observation,
                phase="TERMINAL" if demand.terminal else demand.phase,
                retention_window_seconds=timing["retention_window_seconds"],
                free_gpu_allocations=free,
                cost_model=self.cost_model,
                gpu_pressure=pressure,
                rank_under_pressure=evict_loss is not None,
            )
            record.inputs.update(
                {
                    **timing,
                    "observation": observation.model_dump(),
                    "capabilities": capabilities.model_dump(),
                    "free_gpu_allocations": free,
                    "gpu_capacity": capacity,
                    "evict_action": evict_action,
                    "evict_loss_seconds": evict_loss,
                    "calibration": self.cost_model.model_dump()
                    if self.cost_model
                    else None,
                    "decision_monotonic": now,
                    "decision_owner": "engine_core",
                }
            )
            record.decision = decision
            record.phase = demand.phase
            record.demand_observed_at = demand.observed_at_monotonic
            record.reuse_deadline = deadline
            record.evict_action = evict_action
            record.evict_loss_seconds = evict_loss
            record.gpu_blocks = (observation.gpu_retention_bytes or 0) // max(
                1, getattr(self.control, "gpu_allocation_bytes", 1)
            )
        elif refresh_rank:
            # A second observation of the same ready tail cannot restart the
            # queue wait. A genuine subsequent dependency or retry can block it.
            if record.phase != "READY" or demand.phase != "READY":
                _, record.reuse_deadline = self._timing(demand, now)
            record.phase = demand.phase
            record.demand_observed_at = demand.observed_at_monotonic
        if new_record:
            self.records[demand.descriptor_id] = record
            heapq.heappush(self.deadlines, (record.expires_at, demand.descriptor_id))

        # Demand refreshes only change the inputs for the next pressure sweep.
        # The initial placement and its receipt remain available for auditing.
        cleanup = demand.terminal and not record.terminal
        record.terminal |= demand.terminal
        first_rank = (
            not cleanup
            and (select_placement or record.receipt is None)
            and record.decision.reason == "gpu_pressure_ranked"
        )
        if not cleanup:
            self._advance_operation(demand.descriptor_id, record, now)
        action = (
            ("DROP" if record.inputs["capabilities"]["safe_direct_drop"] else None)
            if cleanup
            else record.decision.action
        )
        if action is not None and (
            record.receipt is None
            or cleanup
            or (
                select_placement
                and (
                    record.receipt["action"] != action
                    or record.receipt["status"] != "APPLIED"
                )
            )
        ):
            self._issue(
                demand.descriptor_id,
                record,
                action,
                "line_finished" if cleanup else record.decision.reason,
                now,
            )
        if (
            first_rank
            and record.receipt is not None
            and record.receipt["status"] == "APPLIED"
        ):
            self._rank_pending = True
            self._rebalance(now)
        if demand.inputs_pending:
            return {"schema_version": 1}
        return {
            "schema_version": 1,
            "descriptor_id": demand.descriptor_id,
            "engine_epoch": self.epoch,
            "binding": record.binding.model_dump(mode="json"),
            "decision": asdict(record.decision),
            "decision_inputs": record.inputs,
            "receipt": record.receipt,
            "terminal_cleanup": record.terminal,
            "revisions": record.revisions or [],
            "maintenance_error": record.maintenance_error,
        }

    def snapshot(self) -> dict[str, Any]:
        self._expire()
        return {
            "schema_version": 1,
            "decision_owner": "engine_core",
            "engine_epoch": self.epoch,
            "gpu_pressure": self.pressure,
            "metrics": dict(self.metrics),
            "sources": [
                {
                    "descriptor_id": did,
                    "decision": asdict(r.decision),
                    "decision_inputs": r.inputs,
                    "demand_phase": r.phase,
                    "demand_observed_at_monotonic": r.demand_observed_at,
                    "reuse_deadline_monotonic": r.reuse_deadline,
                    "receipt": r.receipt,
                    "terminal_cleanup": r.terminal,
                    "revisions": r.revisions or [],
                    "maintenance_error": r.maintenance_error,
                }
                for did, r in self.records.items()
            ],
        }
