from __future__ import annotations

import asyncio
from datetime import UTC, datetime, timedelta
from typing import Any

from flowpilot.protocol import (
    ForecastRequest,
    ForecastResult,
    ToolResolutionKind,
    ToolResolutionRecord,
    ToolResolutionSource,
    ToolResolutionStatus,
    ToolReuseDecision,
    ToolTelemetryEvent,
)
from flowpilot.scheduling.duration import SyntheticToolDurationPrior

type ForecastKey = tuple[str, str, str]


class ToolResolutionStore:
    """Authoritative Tool facts and bounded, scoped forecast priors."""

    def __init__(
        self,
        *,
        forecast_max_entries: int = 10_000,
        forecast_sweep_interval_seconds: float = 1.0,
        resolution_ttl_seconds: float = 3_600.0,
        resolution_max_entries: int = 50_000,
        duration_prior: SyntheticToolDurationPrior | None = None,
    ) -> None:
        if (
            forecast_max_entries <= 0
            or forecast_sweep_interval_seconds <= 0
            or resolution_ttl_seconds <= 0
            or resolution_max_entries <= 0
        ):
            raise ValueError("forecast/resolution capacity and TTL must be positive")
        self._records: dict[tuple[str, str, str, str], ToolResolutionRecord] = {}
        self._forecasts: dict[ForecastKey, ForecastResult] = {}
        self._forecast_max_entries = forecast_max_entries
        self._forecast_sweep_interval_seconds = forecast_sweep_interval_seconds
        self._resolution_ttl_seconds = resolution_ttl_seconds
        self._resolution_max_entries = resolution_max_entries
        self._duration_prior = duration_prior
        self._lock = asyncio.Lock()
        self._sweeper: asyncio.Task[None] | None = None

    async def close(self) -> None:
        async with self._lock:
            sweeper = self._sweeper
            self._sweeper = None
        if sweeper is not None:
            sweeper.cancel()
            await asyncio.gather(sweeper, return_exceptions=True)

    async def save_forecast(
        self,
        request: ForecastRequest | ForecastResult,
        result: ForecastResult | None = None,
    ) -> None:
        """Persist a prior under its full scope.

        Passing only ``ForecastResult`` is kept for old local callers; it is
        accepted only if the result carries explicit scope.
        """
        if isinstance(request, ForecastResult):
            result = request
            if not (result.job_id and result.line_id):
                raise ValueError(
                    "unscoped forecast cannot be stored; provide ForecastRequest"
                )
            key = (
                result.job_id,
                result.line_id,
                result.based_on_request_id,
            )
        else:
            if result is None:
                raise ValueError("forecast result is required")
            key = (
                request.job_id,
                request.line_id,
                request.tail_request_id or request.request_id,
            )
        async with self._lock:
            self._ensure_sweeper_locked()
            self._forecasts[key] = result
            self._trim_forecasts_locked()

    async def forecast(
        self,
        request_id: str,
        *,
        job_id: str | None = None,
        line_id: str | None = None,
    ) -> ForecastResult | None:
        if any(item is not None for item in (job_id, line_id)):
            if not (job_id and line_id):
                raise ValueError("job_id and line_id must be supplied together")
            key = (job_id, line_id, request_id)
        else:
            raise ValueError("forecast lookup requires job/line scope")
        async with self._lock:
            result = self._forecasts.get(key)
            if result is not None and result.expires_at <= datetime.now(UTC):
                self._forecasts.pop(key, None)
                return None
            return result

    async def sweep_forecasts(self) -> int:
        now = datetime.now(UTC)
        async with self._lock:
            expired = [
                key
                for key, result in self._forecasts.items()
                if result.expires_at <= now
            ]
            for key in expired:
                self._forecasts.pop(key, None)
            self._trim_forecasts_locked()
            return len(expired)

    async def sweep_resolutions(self) -> int:
        """Evict stale readiness records and enforce bounded storage."""
        cutoff = datetime.now(UTC) - timedelta(seconds=self._resolution_ttl_seconds)
        async with self._lock:
            expired = [
                key
                for key, record in self._records.items()
                if record.updated_at <= cutoff
            ]
            for key in expired:
                self._records.pop(key, None)
            removed = len(expired)
            if len(self._records) > self._resolution_max_entries:
                ordered = sorted(
                    self._records.items(), key=lambda item: item[1].updated_at
                )
                for key, _record in ordered[
                    : len(self._records) - self._resolution_max_entries
                ]:
                    self._records.pop(key, None)
                    removed += 1
            return removed

    async def observe_tool_call(
        self,
        *,
        job_id: str,
        line_id: str,
        tail_request_id: str,
        llm_call_id: str,
        tool_call_id: str,
        tool_family: str,
    ) -> ToolResolutionRecord:
        key = (job_id, line_id, tail_request_id, tool_call_id)
        async with self._lock:
            self._ensure_sweeper_locked()
            prior = self._records.get(key)
            if prior is not None:
                return prior
            record = ToolResolutionRecord(
                job_id=job_id,
                line_id=line_id,
                tail_request_id=tail_request_id,
                llm_call_id=llm_call_id,
                tool_call_id=tool_call_id,
                tool_family=tool_family,
                resolution=ToolResolutionKind.LOCAL_ONLY,
                status=ToolResolutionStatus.RESOLVING,
                source=ToolResolutionSource.LOCAL_MODEL,
                confidence=1.0,
                version=1,
                updated_at=datetime.now(UTC),
            )
            self._records[key] = record
            self._trim_resolutions_locked()
            return record

    async def update(
        self, record: ToolResolutionRecord, *, allow_stale: bool = False
    ) -> ToolResolutionRecord:
        key = self._key(record)
        async with self._lock:
            self._ensure_sweeper_locked()
            prior = self._records.get(key)
            if prior is not None:
                if record.version < prior.version and not allow_stale:
                    raise ValueError("Tool resolution version regressed")
                if (
                    record.version == prior.version
                    and record.model_dump() != prior.model_dump()
                ):
                    raise ValueError("Tool resolution version conflicts")
                if record.version <= prior.version:
                    return prior
            self._records[key] = record
            self._trim_resolutions_locked()
            return record

    def record_for_call(self, identity: Any) -> ToolResolutionRecord | None:
        # Records are replaced atomically on this event loop. The caller only
        # reads the snapshot and never holds the reuse controller's lock across I/O.
        record = self._records.get(
            (
                identity.job_id,
                identity.line_id,
                identity.tail_request_id,
                identity.tool_call_id,
            )
        )
        return (
            record
            if record is not None and record.llm_call_id == identity.llm_call_id
            else None
        )

    def predictor_duration_for(self, execution: ToolTelemetryEvent) -> float | None:
        record = self.record_for_call(execution)
        if (
            record is not None
            and record.resolution
            in {ToolResolutionKind.LOCAL_ONLY, ToolResolutionKind.LOCAL_LEADER}
            and record.status == ToolResolutionStatus.RESOLVING
            and record.duration_estimate_basis
            in {"predictor_t1_q50", "predictor_t1_q90"}
            and record._prediction_attempt
            == (
                execution.request_id,
                execution.attempt,
                execution.context_epoch,
                execution.execution_attempt,
            )
        ):
            return record.duration_estimate_ms
        return None

    async def resolve_reuse(
        self,
        *,
        identity: Any,
        tool_family: str,
        resolution: ToolResolutionKind,
        status: ToolResolutionStatus,
        source: ToolResolutionSource,
        ready_at_estimate: datetime | None = None,
        actual_latency_ms: float | None = None,
        actual_result_bytes: int | None = None,
        confidence: float = 1.0,
        execution_started_at: datetime | None = None,
        reuse_decision: ToolReuseDecision | None = None,
    ) -> ToolResolutionRecord | None:
        key = (
            identity.job_id,
            identity.line_id,
            identity.tail_request_id,
            identity.tool_call_id,
        )
        async with self._lock:
            self._ensure_sweeper_locked()
            prior = self._records.get(key)
            if reuse_decision is not None:
                poll = reuse_decision._polled_binding_id
                if poll is not None and (
                    prior is None
                    or prior._reuse_binding_id != poll
                    or prior.llm_call_id != identity.llm_call_id
                ):
                    return None
            if (
                reuse_decision is not None
                and prior is not None
                and prior.llm_call_id == identity.llm_call_id
            ):
                # Independent poll handlers may reach this lock out of order.
                if (
                    reuse_decision._reuse_observed_ns
                    and reuse_decision._reuse_observed_ns < prior._reuse_observed_ns
                ):
                    return None
                prior._reuse_observed_ns = max(
                    prior._reuse_observed_ns, reuse_decision._reuse_observed_ns
                )
                if prior.status in {
                    ToolResolutionStatus.READY,
                    ToolResolutionStatus.FAILED,
                    ToolResolutionStatus.CANCELLED,
                } and (
                    status == ToolResolutionStatus.WAITING
                    or reuse_decision._polled_binding_id is not None
                ):
                    return None
                if (
                    prior._reuse_binding_id == reuse_decision.binding_id
                    and prior.resolution == resolution
                    and prior.status == status
                    and (
                        status == ToolResolutionStatus.READY
                        or (
                            status == ToolResolutionStatus.WAITING
                            and prior.ready_at_estimate == ready_at_estimate
                        )
                    )
                ):
                    return None
            version = prior.version + 1 if prior else 1
            duration_estimate_ms = prior.duration_estimate_ms if prior else None
            duration_estimate_basis = prior.duration_estimate_basis if prior else None
            local = {ToolResolutionKind.LOCAL_ONLY, ToolResolutionKind.LOCAL_LEADER}
            # A failed follower can fall back to its own execution. Its former
            # producer's deadline is not a prediction for this new local work.
            if (
                resolution in local
                and prior is not None
                and prior.resolution not in local
            ):
                duration_estimate_ms = duration_estimate_basis = None
            if resolution in {
                ToolResolutionKind.HISTORICAL_HIT,
                ToolResolutionKind.INFLIGHT_FOLLOWER,
            }:
                if status == ToolResolutionStatus.READY:
                    # A validated reusable result needs no further Tool execution.
                    # Lookup/delivery latency is measured separately, never used
                    # as a zero-valued local RTT training label.
                    duration_estimate_ms = 0.0
                    duration_estimate_basis = "reuse_ready"
                    ready_at_estimate = datetime.now(UTC)
                else:
                    # A pending follower must not inherit the local RTT prior.
                    duration_estimate_ms = (
                        max(
                            0.0,
                            (ready_at_estimate - datetime.now(UTC)).total_seconds()
                            * 1000,
                        )
                        if ready_at_estimate is not None
                        else None
                    )
                    duration_estimate_basis = (
                        "inflight_leader_remaining"
                        if duration_estimate_ms is not None
                        else None
                    )
            if (
                status == ToolResolutionStatus.RESOLVING
                and ready_at_estimate is None
                and resolution in local
            ):
                if (
                    prior is not None
                    and prior.resolution in local
                    and prior.ready_at_estimate is not None
                ):
                    ready_at_estimate = prior.ready_at_estimate
                else:
                    forecast = self._forecasts.get(
                        (identity.job_id, identity.line_id, identity.tail_request_id)
                    )
                    if forecast is not None and forecast.expires_at <= datetime.now(
                        UTC
                    ):
                        forecast = None
                    # A multi-call response may consume the same candidate for
                    # several factual Tool Calls without creating new calls.
                    candidate = (
                        next(
                            (
                                item
                                for item in forecast.candidates
                                if item.tool_family == tool_family
                            ),
                            None,
                        )
                        if forecast is not None
                        else None
                    )
                    if candidate is not None:
                        duration_estimate_ms = candidate.duration_p50
                        duration_estimate_basis = "forecast_p50"
                        confidence = candidate.probability
                    elif self._duration_prior is not None:
                        duration_estimate_ms = self._duration_prior.estimate_ms(
                            tool_family
                        )
                        duration_estimate_basis = "synthetic_factual_family_v1"
                    if duration_estimate_ms is not None:
                        ready_at_estimate = datetime.now(UTC) + timedelta(
                            milliseconds=duration_estimate_ms
                        )
            record = ToolResolutionRecord(
                job_id=identity.job_id,
                line_id=identity.line_id,
                tail_request_id=identity.tail_request_id,
                llm_call_id=identity.llm_call_id,
                tool_call_id=identity.tool_call_id,
                tool_family=tool_family,
                resolution=resolution,
                status=status,
                source=source,
                ready_at_estimate=ready_at_estimate,
                duration_estimate_ms=duration_estimate_ms,
                duration_estimate_basis=duration_estimate_basis,
                actual_latency_ms=actual_latency_ms,
                execution_started_at=execution_started_at
                or (prior.execution_started_at if prior else None),
                actual_result_bytes=actual_result_bytes,
                confidence=confidence,
                version=version,
                updated_at=datetime.now(UTC),
            )
            record._reuse_binding_id = (
                reuse_decision.binding_id
                if reuse_decision is not None
                else getattr(identity, "binding_id", None)
            )
            record._reuse_observed_ns = max(
                prior._reuse_observed_ns if prior else 0,
                reuse_decision._reuse_observed_ns if reuse_decision else 0,
            )
            if prior is not None and duration_estimate_basis in {
                "predictor_t1_q50",
                "predictor_t1_q90",
            }:
                record._prediction_attempt = prior._prediction_attempt
            self._records[key] = record
            self._trim_resolutions_locked()
            return record

    async def apply_duration_estimate(
        self,
        identity,
        *,
        expected_version: int,
        duration_ms: float,
        quantile: str,
        is_current,
    ) -> bool:
        """CAS a factual per-call RTT prior; readiness policies remain unchanged."""
        import math

        if (
            quantile not in {"q50", "q90"}
            or not math.isfinite(duration_ms)
            or duration_ms < 0
        ):
            raise ValueError("invalid predictor duration")
        key = (
            identity.job_id,
            identity.line_id,
            identity.tail_request_id,
            identity.tool_call_id,
        )
        async with self._lock:
            prior = self._records.get(key)
            if (
                prior is None
                or prior.version != expected_version
                or prior.llm_call_id != identity.llm_call_id
                or prior.status != ToolResolutionStatus.RESOLVING
                or prior.resolution
                not in {ToolResolutionKind.LOCAL_ONLY, ToolResolutionKind.LOCAL_LEADER}
                or not await is_current()
            ):
                return False
            now = datetime.now(UTC)
            updated = prior.model_copy(
                update={
                    "duration_estimate_ms": duration_ms,
                    "duration_estimate_basis": "predictor_t1_" + quantile,
                    "ready_at_estimate": (prior.execution_started_at or now)
                    + timedelta(milliseconds=duration_ms),
                    "version": prior.version + 1,
                    "updated_at": now,
                }
            )
            if getattr(identity, "execution_attempt", None) is not None:
                updated._prediction_attempt = (
                    identity.request_id,
                    identity.attempt,
                    identity.context_epoch,
                    identity.execution_attempt,
                )
            self._records[key] = updated
            return True

    async def get_for_line(
        self, job_id: str, line_id: str, tail_request_id: str
    ) -> list[ToolResolutionRecord]:
        async with self._lock:
            return [
                item
                for key, item in self._records.items()
                if key[:3] == (job_id, line_id, tail_request_id)
            ]

    async def snapshot(self) -> list[dict[str, Any]]:
        async with self._lock:
            return [item.model_dump(mode="json") for item in self._records.values()]

    def _ensure_sweeper_locked(self) -> None:
        if self._sweeper is None or self._sweeper.done():
            self._sweeper = asyncio.create_task(self._sweep_loop())

    async def _sweep_loop(self) -> None:
        try:
            while True:
                await asyncio.sleep(self._forecast_sweep_interval_seconds)
                await self.sweep_forecasts()
                await self.sweep_resolutions()
        except asyncio.CancelledError:
            return

    def _trim_forecasts_locked(self) -> None:
        if len(self._forecasts) <= self._forecast_max_entries:
            return
        ordered = sorted(self._forecasts.items(), key=lambda item: item[1].expires_at)
        for key, _ in ordered[: len(self._forecasts) - self._forecast_max_entries]:
            self._forecasts.pop(key, None)

    def _trim_resolutions_locked(self) -> None:
        if len(self._records) <= self._resolution_max_entries:
            return
        ordered = sorted(self._records.items(), key=lambda item: item[1].updated_at)
        for key, _record in ordered[
            : len(self._records) - self._resolution_max_entries
        ]:
            self._records.pop(key, None)

    @staticmethod
    def _key(record: ToolResolutionRecord) -> tuple[str, str, str, str]:
        return (
            record.job_id,
            record.line_id,
            record.tail_request_id,
            record.tool_call_id,
        )
