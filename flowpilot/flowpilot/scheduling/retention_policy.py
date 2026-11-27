"""Pure response-retention types and cost policy shared with EngineCore.

No network, event loop, frontier, database or filesystem access belongs here.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from flowpilot.scheduling.cost import OfflineCostModel
from flowpilot.scheduling.prefill import PrefillLoad

Action = Literal["KEEP", "OFFLOAD", "DROP"]


class RetentionConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)
    enabled: bool = False
    owner_scope: str = Field(default="flowpilot-local", min_length=1)
    timeout_seconds: float = Field(default=1.0, gt=0)
    refresh_seconds: float = Field(default=1.0, gt=0)
    max_concurrency: int = Field(default=8, ge=1)
    observation_ttl_seconds: float = Field(default=1.0, gt=0)
    window_basis: Literal["tool_and_queue", "tool_only"] = "tool_and_queue"
    keep_horizon_seconds: float = Field(default=1.0, ge=0)
    # Accepted for compatibility with older profiles; no longer policy inputs.
    gpu_seconds_per_gib_second: float | None = Field(default=None, ge=0, exclude=True)
    cpu_seconds_per_gib_second: float | None = Field(default=None, ge=0, exclude=True)
    # Headroom gate: without GPU pressure a resident prefix is kept on GPU and
    # the cost model is not consulted; costs decide placement only under
    # pressure. Disable to evaluate the cost model alone.
    headroom_keep: bool = True
    # Engine pressure hysteresis over free blocks that can be allocated without
    # touching KEEP (blank, CPU-backed, plain cache), as a fraction of the pool.
    pressure_enter_ratio: float = Field(default=0.05, ge=0, le=1)
    pressure_exit_ratio: float = Field(default=0.10, ge=0, le=1)
    # Under pressure, new and existing KEEP decisions are ranked by
    # recovery-cost-per-block / remaining hold time (lowest first).
    rebalance_interval_seconds: float = Field(default=0.25, gt=0)
    # Hold time assumed when the Tool duration is unknown or already overdue.
    unknown_tool_seconds: float = Field(default=10.0, ge=0)

    @model_validator(mode="after")
    def validate_pressure_band(self) -> RetentionConfig:
        if self.pressure_exit_ratio < self.pressure_enter_ratio:
            raise ValueError("pressure_exit_ratio must not be below enter ratio")
        return self


class EngineIdentity(BaseModel):
    engine_epoch: str
    identity_digest: str | None = None


class Capabilities(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)
    schema_version: Literal[1]
    engine: EngineIdentity
    observed_at_monotonic: float | None = Field(default=None, ge=0)
    metadata_ttl_seconds: float | None = Field(default=None, gt=0)
    descriptor_query: bool
    gpu_retention_preference: bool
    cpu_backed_eviction_preference: bool
    safe_direct_drop: bool
    cpu_store: bool
    engine_cpu_reuse: bool
    restore_cost_estimate: bool
    continuation_proof: bool
    prefill_cost_context: bool = False


class PrefixObservation(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)
    observed_at_monotonic: float | None = Field(default=None, ge=0)
    free_gpu_allocations: int | None = Field(default=None, ge=0)
    schema_version: Literal[1]
    descriptor_id: str
    engine_epoch: str
    state_version: int = Field(ge=0)
    event_seq: int = Field(ge=0)
    prefix_token_count: int = Field(ge=0)
    gpu_ready_tokens: int = Field(ge=0)
    recoverable_tokens: int | None = Field(ge=0)
    cpu_standalone_tokens: int | None = Field(default=None, ge=0)
    lookup_state: Literal["COMPLETE", "PENDING", "UNSUPPORTED"]
    reuse_basis: Literal["DESCRIPTOR_ONLY", "ASSUMED_CONTINUATION"]
    effective_policy_version: int | None = None
    effective_policy_action: Action | None = None
    gpu_retention_bytes: int | None = Field(default=None, ge=0)
    offload_target_tokens: int | None = Field(default=None, ge=0)
    offload_object_bytes: int | None = Field(default=None, ge=0)
    offload_new_object_bytes: int | None = Field(default=None, ge=0)
    offload_pending_object_bytes: int = Field(default=0, ge=0)
    prefill_load: PrefillLoad | None = None


@dataclass(frozen=True)
class RetentionCandidate:
    action: Action
    cost_seconds: float | None
    reason: str


@dataclass(frozen=True)
class RetentionDecision:
    action: Action | None
    reason: str
    candidates: tuple[RetentionCandidate, ...] = ()


def choose_retention(
    *,
    config: RetentionConfig,
    capabilities: Capabilities,
    observation: PrefixObservation,
    phase: str,
    retention_window_seconds: float | None,
    free_gpu_allocations: int,
    cost_model: OfflineCostModel | None = None,
    gpu_pressure: bool | None = None,
    rank_under_pressure: bool = False,
) -> RetentionDecision:
    """Select a placement using engine pressure or exhausted legacy capacity."""
    if phase == "TERMINAL" or (
        observation.lookup_state == "COMPLETE" and observation.recoverable_tokens == 0
    ):
        return RetentionDecision(
            "DROP" if capabilities.safe_direct_drop else None,
            "terminal_or_no_recoverable_prefix",
        )
    window = retention_window_seconds
    near = window is not None and window <= config.keep_horizon_seconds
    pressure = free_gpu_allocations <= 0 if gpu_pressure is None else gpu_pressure
    if (
        config.headroom_keep
        and capabilities.gpu_retention_preference
        and observation.gpu_ready_tokens > 0
    ):
        if not pressure:
            return RetentionDecision("KEEP", "gpu_headroom")
        if rank_under_pressure:
            # A soft KEEP lets native accounting include this prefix in the sweep.
            return RetentionDecision("KEEP", "gpu_pressure_ranked")
    candidates = _cost_retention(capabilities, observation, cost_model, window)
    evaluable = [c for c in candidates if c.cost_seconds is not None]
    if evaluable:
        selected = min(
            evaluable,
            key=lambda c: (
                c.cost_seconds if c.cost_seconds is not None else float("inf")
            ),
        )
        return RetentionDecision(
            selected.action, "calibrated_cost:assumed_continuation", candidates
        )
    if near and not pressure and capabilities.gpu_retention_preference:
        return RetentionDecision(
            "KEEP", "fallback_cost_unknown:near_factual_successor", candidates
        )
    if (
        capabilities.cpu_backed_eviction_preference
        and capabilities.cpu_store
        and capabilities.engine_cpu_reuse
    ):
        return RetentionDecision(
            "OFFLOAD",
            "fallback_cost_unknown:"
            + ("gpu_pressure" if pressure else "waiting_for_successor"),
            candidates,
        )
    if capabilities.gpu_retention_preference:
        return RetentionDecision("KEEP", "cpu_retention_unsupported", candidates)
    return RetentionDecision(None, "retention_unsupported", candidates)


def _offload_write_cost(
    obs: PrefixObservation, model: OfflineCostModel
) -> tuple[float | None, str]:
    """Cost of completing the CPU target using the observed native objects."""
    if obs.offload_pending_object_bytes:
        # The connector joins the existing job. Its remaining time is unknown.
        return None, "offload_write_in_flight"
    if obs.offload_new_object_bytes is None:
        # Older engine responses have only a contiguous CPU prefix estimate.
        # A current engine emits explicit null for an unavailable GPU source.
        if (
            "offload_new_object_bytes" not in obs.model_fields_set
            and obs.cpu_standalone_tokens is not None
            and obs.offload_target_tokens is not None
            and obs.cpu_standalone_tokens >= obs.offload_target_tokens
        ):
            return 0.0, "calibrated:cpu_already_covered"
        return None, "offload_new_bytes_unknown"
    if obs.offload_new_object_bytes == 0:
        return 0.0, "calibrated:cpu_already_covered"
    if model.offload is None:
        return None, "offload_calibration_missing"
    return model.offload.seconds(obs.offload_new_object_bytes), "calibrated:new_d2h"


def _cost_retention(
    caps: Capabilities,
    obs: PrefixObservation,
    model: OfflineCostModel | None,
    window: float | None,
) -> tuple[RetentionCandidate, ...]:
    missing = (
        "retention_window_unknown"
        if window is None
        else "calibration_missing"
        if model is None
        else "calibration_identity_mismatch"
        if caps.engine.identity_digest != model.engine_identity_digest
        else None
    )
    if missing is not None:
        return tuple(
            RetentionCandidate(action, None, missing)
            for action in ("DROP", "KEEP", "OFFLOAD")
        )
    assert model is not None and window is not None
    # Future Tool output is unknown; this is an assumed continuation scenario.
    p = obs.prefix_token_count + 1
    load = obs.prefill_load if caps.prefill_cost_context else None
    cold_estimate = model.prefill_estimate(
        p, 0, load=load, engine_epoch=obs.engine_epoch
    )
    keep_estimate = model.prefill_estimate(
        p, obs.gpu_ready_tokens, load=load, engine_epoch=obs.engine_epoch
    )
    cold, keep = cold_estimate.seconds, keep_estimate.seconds
    drop_reason = (
        "safe_drop_unsupported"
        if not caps.safe_direct_drop
        else (cold_estimate.basis if cold is None else "calibrated")
    )
    candidates = [
        RetentionCandidate(
            "DROP", cold if drop_reason == "calibrated" else None, drop_reason
        )
    ]
    keep_reason = (
        "gpu_retention_unsupported"
        if not caps.gpu_retention_preference
        else "no_gpu_prefix"
        if not obs.gpu_ready_tokens
        else keep_estimate.basis
        if keep is None
        else "calibrated"
    )
    candidates.append(
        RetentionCandidate(
            "KEEP", keep if keep_reason == "calibrated" else None, keep_reason
        )
    )
    offload_reason = (
        "cpu_retention_unsupported"
        if not (
            caps.cpu_store
            and caps.cpu_backed_eviction_preference
            and caps.engine_cpu_reuse
        )
        else "restore_calibration_missing"
        if model.restore is None
        else "offload_bytes_unknown"
        if obs.offload_object_bytes is None
        else "offload_target_unknown"
        if not obs.offload_target_tokens
        else None
    )
    offload_cost = None
    if offload_reason is None:
        assert (
            model.restore is not None
            and obs.offload_object_bytes is not None
            and obs.offload_target_tokens is not None
        )
        after_estimate = model.prefill_estimate(
            p,
            min(p, obs.offload_target_tokens),
            load=load,
            engine_epoch=obs.engine_epoch,
        )
        after = after_estimate.seconds
        d2h, offload_reason = _offload_write_cost(obs, model)
        if after is None:
            offload_reason = after_estimate.basis
        elif d2h is not None:
            if d2h > window:
                offload_reason = "estimated_d2h_exceeds_window"
            else:
                offload_cost = (
                    d2h + model.restore.seconds(obs.offload_object_bytes) + after
                )
    candidates.append(RetentionCandidate("OFFLOAD", offload_cost, offload_reason))
    return tuple(candidates)


def pressure_thresholds(config: RetentionConfig, total_blocks: int) -> tuple[int, int]:
    """(enter, exit) headroom in blocks; pressure holds while below them."""
    enter = math.ceil(config.pressure_enter_ratio * total_blocks)
    leave = math.ceil(config.pressure_exit_ratio * total_blocks)
    return enter, leave


def update_pressure(active: bool, headroom: int, enter: int, leave: int) -> bool:
    """Hysteresis: enter below ``enter``, stay until headroom reaches ``leave``."""
    return headroom < leave if active else headroom < enter


def hold_seconds(deadline: float | None, now: float, config: RetentionConfig) -> float:
    """Remaining time until the successor is expected to reuse the prefix.

    Unknown and overdue predictions use ``unknown_tool_seconds``: a real Tool
    completion arrives as the successor request, never as an expired guess.
    """
    if deadline is None or deadline <= now:
        return config.unknown_tool_seconds
    return deadline - now


def eviction_choice(
    caps: Capabilities,
    obs: PrefixObservation,
    model: OfflineCostModel | None,
) -> tuple[Action | None, float | None]:
    """Estimate incremental write cost plus successor recovery loss on reclamation.

    Lazy OFFLOAD keeps its GPU copy until reuse by the allocator. Charge
    only new D2H bytes; an optimistic successor prefill cannot refund a write.
    """
    can_offload = (
        caps.cpu_store and caps.cpu_backed_eviction_preference and caps.engine_cpu_reuse
    )
    fallback: Action | None = (
        "OFFLOAD" if can_offload else "DROP" if caps.safe_direct_drop else None
    )
    if model is None or caps.engine.identity_digest != model.engine_identity_digest:
        return fallback, None
    p = obs.prefix_token_count + 1
    load = obs.prefill_load if caps.prefill_cost_context else None

    def prefill(hit: int) -> float | None:
        return model.prefill_estimate(
            p, min(p, hit), load=load, engine_epoch=obs.engine_epoch
        ).seconds

    keep = prefill(obs.gpu_ready_tokens)
    if keep is None:
        return fallback, None
    options: list[tuple[float, Action]] = []
    cold = prefill(0)
    if caps.safe_direct_drop and cold is not None:
        options.append((max(0.0, cold - keep), "DROP"))
    if (
        can_offload
        and model.restore is not None
        and obs.offload_target_tokens
        and obs.offload_object_bytes is not None
    ):
        write, _ = _offload_write_cost(obs, model)
        after = prefill(obs.offload_target_tokens)
        if write is not None and after is not None:
            restore = model.restore.seconds(obs.offload_object_bytes)
            options.append((write + max(0.0, restore + after - keep), "OFFLOAD"))
    if not options:
        return fallback, None
    loss, action = min(options, key=lambda option: option[0])
    return action, loss


def reclaim_score(
    loss_seconds: float | None,
    gpu_blocks: int,
    hold: float,
    config: RetentionConfig,
) -> float:
    """Successor latency per GPU block per second held; reclaim lowest first.

    Without calibration every block costs the same and only the predicted hold
    time orders candidates.
    """
    per_block = (1.0 if loss_seconds is None else loss_seconds) / max(1, gpu_blocks)
    return per_block / max(hold, config.rebalance_interval_seconds)
