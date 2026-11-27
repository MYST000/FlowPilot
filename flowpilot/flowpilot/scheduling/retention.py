"""vLLM KV control v1 client and factual response retention policy.

No restore method, restore queue, GPU-ready wait, or token-to-byte conversion.
"""

from __future__ import annotations

import asyncio
import json
import logging
from collections import Counter, defaultdict
from collections.abc import Awaitable, Callable
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from time import monotonic
from typing import Any, Literal
from uuid import uuid4

import httpx
from pydantic import BaseModel, ConfigDict, Field

from flowpilot.frontier.store import FrontierConflict, LineTailFrontier
from flowpilot.observability.trace import TraceRecorder
from flowpilot.protocol import RequestIdentity
from flowpilot.scheduling.cost import OfflineCostModel
from flowpilot.scheduling.projection import ProjectionCalculator
from flowpilot.scheduling.retention_policy import (
    Capabilities as Capabilities,
)
from flowpilot.scheduling.retention_policy import (
    EngineIdentity as EngineIdentity,
)
from flowpilot.scheduling.retention_policy import (
    PrefixObservation as PrefixObservation,
)
from flowpilot.scheduling.retention_policy import (
    RetentionCandidate as RetentionCandidate,
)
from flowpilot.scheduling.retention_policy import (
    RetentionConfig as RetentionConfig,
)
from flowpilot.scheduling.retention_policy import (
    RetentionDecision as RetentionDecision,
)
from flowpilot.scheduling.retention_policy import (
    _cost_retention as _cost_retention,
)
from flowpilot.scheduling.retention_policy import (
    choose_retention as choose_retention,
)
from flowpilot.scheduling.wait_feedback import QueueWaitEstimate

logger = logging.getLogger(__name__)
Action = Literal["KEEP", "OFFLOAD", "DROP"]


class _ResolvedDescriptor(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)
    descriptor_id: str
    engine: EngineIdentity
    binding: dict[str, Any]
    expires_at_monotonic: float = Field(ge=0)
    prefix_token_count: int | None = Field(default=None, ge=0)


class _ResolveResult(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)
    binding: dict[str, Any]
    status: Literal["PENDING", "READY", "UNKNOWN_BINDING", "DESCRIPTOR_EXPIRED"]
    descriptors: tuple[_ResolvedDescriptor, ...]
    observed_at_monotonic: float = Field(ge=0)


class _FinishSnapshot(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    schema_version: Literal[1]
    engine_identity_digest: str = Field(min_length=1)
    observation: PrefixObservation


@dataclass
class _ResponseInputs:
    waiting_tools: set[str]
    changed: asyncio.Event
    prediction: asyncio.Future[Any] | None
    ready: bool = False
    prediction_failed: bool = False


@dataclass
class _Source:
    identity: RequestIdentity
    tail_version: int
    descriptor_id: str
    engine_epoch: str
    # Local clock, converted from the engine's remaining TTL at resolve.
    expires_at_monotonic: float
    expiry_handle: asyncio.TimerHandle | None = None
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    observation_started: float = 0.0
    operation_id: str | None = None
    policy_version: int = 0
    action_id: str | None = None
    last_action: Action | None = None
    last_status: str | None = None
    pending_command: dict[str, Any] | None = None
    dirty: bool = True
    observation: PrefixObservation | None = None
    decision_reason: str | None = None
    retry_at: float = 0.0
    inputs: _ResponseInputs | None = None
    pending_keep_sent: bool = False
    decision: RetentionDecision | None = None
    tool_gap_seconds: float | None = None
    queue_wait_estimate: QueueWaitEstimate | None = None
    retention_window_seconds: float | None = None
    decision_inputs: dict[str, Any] | None = None


class RetentionController:
    def __init__(
        self,
        client: httpx.AsyncClient,
        base_url: str,
        config: RetentionConfig,
        frontier: LineTailFrontier,
        projections: ProjectionCalculator,
        recorder: TraceRecorder,
        *,
        api_key: str | None = None,
        cost_model: OfflineCostModel | None = None,
    ) -> None:
        self.client = client
        self.base_url = base_url.removesuffix("/v1") + "/v1/kv"
        self.config = config
        self.frontier = frontier
        self.projections = projections
        self.recorder = recorder
        self.headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        self.capabilities: Capabilities | None = None
        self.status = "unnegotiated"
        self._sources: dict[str, _Source] = {}
        self._line_sources: dict[tuple[str, str], set[str]] = defaultdict(set)
        self._work: set[str] = set()
        self._tasks: set[asyncio.Task[None]] = set()
        self._event_refresh_task: asyncio.Task[None] | None = None
        self._events_pending = False
        self._lock = asyncio.Lock()
        self._workers = asyncio.Semaphore(config.max_concurrency)
        self._telemetry_task: asyncio.Task[dict[str, Any]] | None = None
        self._event_seq = 0
        self._engine_epoch: str | None = None
        self._binding_supported = False
        self._metadata_ttl_seconds: float | None = None
        self._engine_clock: tuple[float, float, float] | None = None
        self._last_error: str | None = None
        self._bound: set[tuple[str, str]] = set()
        self._response_inputs: dict[tuple[str, str], _ResponseInputs] = {}
        self._finished_lines: set[tuple[str, str, int]] = set()
        self._source_expirations: Counter[str] = Counter()
        self.cost_model = cost_model
        self._queue_wait_provider: Callable[[], Awaitable[QueueWaitEstimate]] | None = (
            None
        )

    def set_queue_wait_provider(
        self, provider: Callable[[], Awaitable[QueueWaitEstimate]]
    ) -> None:
        self._queue_wait_provider = provider

    async def _queue_wait(self) -> QueueWaitEstimate:
        if self._queue_wait_provider is not None:
            return await self._queue_wait_provider()
        return QueueWaitEstimate(
            source="admission_disabled", observed_at_monotonic=monotonic()
        )

    def _remove_source(self, source: _Source) -> bool:
        if self._sources.get(source.descriptor_id) is not source:
            return False
        del self._sources[source.descriptor_id]
        line = (source.identity.job_id, source.identity.line_id)
        self._line_sources[line].remove(source.descriptor_id)
        if not self._line_sources[line]:
            del self._line_sources[line]
        self._work.discard(source.descriptor_id)
        if source.expiry_handle is not None:
            source.expiry_handle.cancel()
            source.expiry_handle = None
        return True

    def _clear_sources(self) -> None:
        for source in list(self._sources.values()):
            self._remove_source(source)

    def _expire_source(self, source: _Source, reason: str) -> None:
        # Runs on the event loop without awaiting the RPC lock. Engine expiry
        # owns physical cleanup, including any still-running OFFLOAD or DROP.
        if self._remove_source(source):
            self._source_expirations[reason] += 1

    def _source_live(self, source: _Source) -> bool:
        if monotonic() >= source.expires_at_monotonic:
            self._expire_source(source, "deadline")
        return self._sources.get(source.descriptor_id) is source

    def _register_source(self, source: _Source) -> _Source:
        prior = self._sources.get(source.descriptor_id)
        if prior is not None:
            if (
                prior.identity != source.identity
                or prior.engine_epoch != source.engine_epoch
                or prior.tail_version != source.tail_version
            ):
                raise ValueError("KV descriptor identity changed")
            prior.expires_at_monotonic = min(
                prior.expires_at_monotonic, source.expires_at_monotonic
            )
            if prior.expiry_handle is not None:
                prior.expiry_handle.cancel()
            source = prior
        self._sources[source.descriptor_id] = source
        self._line_sources[source.identity.job_id, source.identity.line_id].add(
            source.descriptor_id
        )
        self._work.add(source.descriptor_id)
        if self._source_live(source):
            source.expiry_handle = asyncio.get_running_loop().call_later(
                max(0.0, source.expires_at_monotonic - monotonic()),
                self._expire_source,
                source,
                "deadline",
            )

        return source

    async def _rpc(self, method: str, path: str, body: Any = None) -> dict[str, Any]:
        rpc_id = uuid4().hex
        started = monotonic()
        fields = {
            "rpc_id": rpc_id,
            "path": path,
            "started_monotonic": started,
            **{
                key: body.get(key)
                for key in (
                    "descriptor_id",
                    "action_id",
                    "operation_id",
                    "llm_call_id",
                    "expected_engine_epoch",
                    "policy_version",
                )
                if isinstance(body, dict) and key in body
            },
        }
        await self.recorder.emit("kv_rpc_start", fields=fields)
        error = None
        try:
            response = await self.client.request(
                method,
                self.base_url + path,
                json=body,
                headers=self.headers,
                timeout=self.config.timeout_seconds,
            )
            response.raise_for_status()
            result = response.json()
            if not isinstance(result, dict) or result.get("schema_version") != 1:
                raise ValueError("incompatible KV control schema")
            return result
        except BaseException as exc:
            error = type(exc).__name__
            raise
        finally:
            await self.recorder.emit(
                "kv_rpc_end",
                fields={
                    **fields,
                    "ended_monotonic": monotonic(),
                    "elapsed_ms": (monotonic() - started) * 1000,
                    "error": error,
                },
            )

    async def negotiate(self) -> None:
        started = monotonic()
        try:
            capability = Capabilities.model_validate(
                await self._rpc("GET", "/capabilities")
            )
            if self._engine_epoch is not None and (
                capability.engine.engine_epoch != self._engine_epoch
            ):
                self._clear_sources()
                self._event_seq = 0
            self._engine_epoch = capability.engine.engine_epoch
            self._engine_clock = (
                (started, monotonic(), capability.observed_at_monotonic)
                if capability.observed_at_monotonic is not None
                else None
            )
            self._binding_supported = capability.descriptor_query
            self._metadata_ttl_seconds = capability.metadata_ttl_seconds
            self.capabilities = capability
            self.status = "supported" if capability.descriptor_query else "unsupported"
            self._last_error = None
        except (httpx.HTTPError, ValueError) as exc:
            self._engine_clock = None
            self.capabilities = None
            self.status = (
                "unsupported"
                if isinstance(exc, httpx.HTTPStatusError)
                and (exc.response.status_code in {404, 501})
                else "unavailable"
            )
            self._last_error = type(exc).__name__
            if self.status == "unsupported":
                self._binding_supported = False
            await self.recorder.increment("kv_capability_failures")

    def bind(self, body: bytes, identity: RequestIdentity) -> bytes:
        # Binding is ingress metadata, not permission to issue a KV action.
        # A transient control outage must not lose a known engine's association.
        if not self._binding_supported:
            return body
        payload = json.loads(body)
        transfer = dict(payload.get("kv_transfer_params") or {})
        if "kv_control_binding" in transfer:
            raise ValueError("kv_control_binding is owned by FlowPilot")
        transfer["kv_control_binding"] = self._binding(identity)
        payload["kv_transfer_params"] = transfer
        # A closed conversation may be reopened under the same line identity.
        # Its old retirement fact must not terminalize the new incarnation.
        self._finished_lines = {
            item
            for item in self._finished_lines
            if item[:2] != (identity.job_id, identity.line_id)
        }
        self._bound.add((identity.job_id, identity.llm_call_id))
        return json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode()

    def _binding(self, identity: RequestIdentity) -> dict[str, Any]:
        return {
            "schema_version": 1,
            "owner_scope": self.config.owner_scope,
            "job_id": identity.job_id,
            "line_id": identity.line_id,
            "request_id": identity.request_id,
            "llm_call_id": identity.llm_call_id,
            "attempt": identity.attempt,
            "context_epoch": identity.context_epoch,
        }

    def finished(
        self,
        identity: RequestIdentity,
        version: int | None,
        *,
        reuse_tool_call_ids: tuple[str, ...] = (),
        prediction: Awaitable[Any] | None = None,
        response_descriptor: dict[str, Any] | None = None,
        response_received_at: float | None = None,
    ) -> None:
        key = (identity.job_id, identity.llm_call_id)
        if key not in self._bound:
            return
        self._bound.discard(key)
        if version is not None:
            inputs = _ResponseInputs(
                set(reuse_tool_call_ids),
                asyncio.Event(),
                asyncio.ensure_future(prediction) if prediction is not None else None,
            )
            self._response_inputs[key] = inputs
            task = asyncio.create_task(
                self._resolve(
                    identity, version, inputs, response_descriptor, response_received_at
                )
            )
            self._tasks.add(task)
            task.add_done_callback(self._tasks.discard)

    def tool_resolved(self, identity: Any) -> None:
        inputs = self._response_inputs.get((identity.job_id, identity.llm_call_id))
        if inputs is not None:
            inputs.waiting_tools.discard(identity.tool_call_id)
            inputs.changed.set()

    def forget(self, job_id: str, llm_call_id: str) -> None:
        self._bound.discard((job_id, llm_call_id))

    def line_finished(self, job_id: str, line_id: str, version: int) -> None:
        # Frontier prunes finished lines. Keep only the retirement fact until
        # in-flight descriptor resolution and safe DROP receipts have finished.
        self._finished_lines.add((job_id, line_id, version))
        self.line_changed(job_id, line_id)

    def line_changed(self, job_id: str, line_id: str) -> None:
        descriptors = self._line_sources.get((job_id, line_id))
        if not descriptors:
            return
        for did in descriptors:
            self._sources[did].dirty = True
        self._work.update(descriptors)
        self._events_pending = True
        if self._event_refresh_task is not None and not self._event_refresh_task.done():
            return
        task = asyncio.create_task(self._refresh_events())
        self._event_refresh_task = task
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)

    async def _refresh_events(self) -> None:
        try:
            while self._events_pending:
                self._events_pending = False
                await self.refresh()
        except Exception as exc:
            self._last_error = type(exc).__name__
            await self.recorder.increment("kv_refresh_failures")
            logger.warning("KV event refresh failed: %s", type(exc).__name__)

    async def _current(self, identity: RequestIdentity, version: int) -> bool:
        try:
            snapshot = await self.frontier.line_snapshot(
                identity.job_id, identity.line_id
            )
        except FrontierConflict:
            return (identity.job_id, identity.line_id, version) in self._finished_lines
        return (
            snapshot["version"] == version
            and snapshot["tail_request_id"] == identity.tail_request_id
            and snapshot["llm_call_id"] == identity.llm_call_id
            and snapshot["phase"] != "ACTIVE"
        )

    def _response_handle(
        self,
        metadata: dict[str, Any] | None,
        identity: RequestIdentity,
        received_at: float | None,
    ) -> _ResolvedDescriptor | None:
        if not metadata or received_at is None:
            return None
        # Existing engines already return handles. They are identities, not KV
        # snapshots. A real query supplies both residency and the engine clock.
        if monotonic() - received_at > self.config.observation_ttl_seconds:
            return None
        try:
            if metadata.get("schema_version", 1) != 1:
                return None
            raw = metadata["descriptor"]
            if not isinstance(raw, dict) or raw.get("schema_version", 1) != 1:
                return None
            if any(
                raw.get(k) != v
                for k, v in (
                    ("input_count", 1),
                    ("output_count", 1),
                    ("input_index", 0),
                    ("output_index", 0),
                )
            ):
                return None  # Aggregated/missing branches require resolve.
            descriptor = _ResolvedDescriptor.model_validate(raw)
            if (
                descriptor.binding != self._binding(identity)
                or descriptor.engine.engine_epoch != self._engine_epoch
                or not raw.get("engine_request_id")
            ):
                return None
            return descriptor
        except (ValueError, KeyError, TypeError):
            return None

    def _response_snapshot(
        self,
        metadata: dict[str, Any],
        descriptor: _ResolvedDescriptor,
        received_at: float,
    ) -> tuple[PrefixObservation | None, float, str]:
        """Bound engine sample age using an existing capability RPC clock interval."""
        try:
            raw = metadata.get("finish_snapshot")
            if raw is None:
                return None, 0.0, "missing"
            snapshot = _FinishSnapshot.model_validate(raw)
            obs = snapshot.observation
            caps = self.capabilities
            if (
                caps is None
                or caps.engine.engine_epoch != descriptor.engine.engine_epoch
                or snapshot.engine_identity_digest != caps.engine.identity_digest
                or snapshot.engine_identity_digest != descriptor.engine.identity_digest
                or obs.descriptor_id != descriptor.descriptor_id
                or obs.engine_epoch != descriptor.engine.engine_epoch
                or obs.prefix_token_count != descriptor.prefix_token_count
            ):
                return None, 0.0, "identity_mismatch"
            if (
                obs.lookup_state != "COMPLETE"
                or obs.reuse_basis != "DESCRIPTOR_ONLY"
                or obs.observed_at_monotonic is None
                or obs.free_gpu_allocations is None
                or obs.gpu_retention_bytes is None
                or obs.offload_target_tokens is None
                or obs.offload_object_bytes is None
                or obs.cpu_standalone_tokens is None
                or obs.recoverable_tokens is None
                or not obs.gpu_ready_tokens
                <= obs.recoverable_tokens
                <= obs.prefix_token_count
                or obs.cpu_standalone_tokens > obs.prefix_token_count
                or obs.offload_target_tokens > obs.prefix_token_count
            ):
                return None, 0.0, "incomplete_observation"
            load = obs.prefill_load
            if load is None and (
                caps.prefill_cost_context
                or (
                    self.cost_model is not None
                    and self.cost_model.prefill_cadence is not None
                )
            ):
                return None, 0.0, "missing_prefill_load"
            if load is not None and (
                load.engine_epoch != obs.engine_epoch
                or load.engine_identity_digest != snapshot.engine_identity_digest
            ):
                return None, 0.0, "load_identity_mismatch"
            if self._engine_clock is None:
                return None, 0.0, "missing_clock_bound"
            start, end, engine_sample = self._engine_clock
            now, ttl = monotonic(), self.config.observation_ttl_seconds
            if now - start > ttl or end < start:
                return None, 0.0, "stale_clock_bound"
            # Engine-local differences preserve age without assuming synchronized
            # host clocks. RPC start gives the earliest possible local sample time.
            sampled = start + obs.observed_at_monotonic - engine_sample
            if sampled > received_at or now - sampled > ttl:
                return None, 0.0, "stale_or_future_snapshot"
            if load is not None:
                load_sampled = start + load.observed_at_monotonic - engine_sample
                if load_sampled > received_at or now - load_sampled > ttl:
                    return None, 0.0, "stale_or_future_load"
                sampled = min(sampled, load_sampled)
            if descriptor.expires_at_monotonic <= obs.observed_at_monotonic:
                return None, 0.0, "expired_descriptor"
            return obs, sampled, "accepted"
        except (ValueError, TypeError, KeyError):
            return None, 0.0, "invalid_snapshot"

    async def _resolve(
        self,
        identity: RequestIdentity,
        version: int,
        inputs: _ResponseInputs,
        response_descriptor: dict[str, Any] | None = None,
        response_received_at: float | None = None,
    ) -> None:
        epoch = self._engine_epoch
        lifetime = self._metadata_ttl_seconds or self.config.timeout_seconds

        async def collect() -> None:
            await self._collect_response_inputs(identity, inputs)
            inputs.ready = True
            await self.recorder.emit(
                "kv_inputs_ready",
                identity=identity.model_dump(),
                fields={"monotonic": monotonic()},
            )

        collecting = asyncio.create_task(collect())
        try:
            await self.recorder.emit(
                "kv_response_received",
                identity=identity.model_dump(),
                fields={
                    "monotonic": response_received_at or monotonic(),
                    "has_descriptor": response_descriptor is not None,
                },
            )
            async with asyncio.timeout(lifetime):
                descriptor = self._response_handle(
                    response_descriptor, identity, response_received_at
                )
                initial = None
                if descriptor is not None and await self._current(identity, version):
                    initial, resolve_started, reason = self._response_snapshot(
                        response_descriptor, descriptor, response_received_at
                    )
                    await self.recorder.emit(
                        "kv_response_snapshot",
                        identity=identity.model_dump(),
                        fields={
                            "descriptor_id": descriptor.descriptor_id,
                            "outcome": reason,
                            "age_upper_ms": (monotonic() - resolve_started) * 1000
                            if initial is not None
                            else None,
                        },
                    )
                    try:
                        if initial is None:
                            resolve_started = monotonic()
                            async with self._workers:
                                initial = PrefixObservation.model_validate(
                                    await self._rpc(
                                        "POST",
                                        "/query",
                                        {
                                            "schema_version": 1,
                                            "owner_scope": self.config.owner_scope,
                                            "expected_engine_epoch": epoch,
                                            "descriptor_id": descriptor.descriptor_id,
                                        },
                                    )
                                )
                        if (
                            initial.descriptor_id != descriptor.descriptor_id
                            or initial.engine_epoch != epoch
                        ):
                            raise ValueError("KV response query identity mismatch")
                        if initial.observed_at_monotonic is not None:
                            result = _ResolveResult(
                                binding=self._binding(identity),
                                status="READY",
                                descriptors=(descriptor,),
                                observed_at_monotonic=initial.observed_at_monotonic,
                            )
                        else:
                            descriptor = None  # Old query without a clock: resolve.
                    except (httpx.HTTPError, ValueError):
                        descriptor = None
                        initial = None
                else:
                    descriptor = None
                if descriptor is None:
                    await self.recorder.emit(
                        "kv_response_descriptor_fallback",
                        identity=identity.model_dump(),
                        fields={
                            "reason": "missing_stale_incomplete_or_unusable_handle"
                        },
                    )
                    initial = None
                    while self._engine_epoch == epoch and await self._current(
                        identity, version
                    ):
                        resolve_started = monotonic()
                        try:
                            async with self._workers:
                                result = _ResolveResult.model_validate(
                                    await self._rpc(
                                        "POST", "/resolve", self._binding(identity)
                                    )
                                )
                        except httpx.HTTPError as exc:
                            if isinstance(exc, httpx.HTTPStatusError) and (
                                exc.response.status_code < 500
                                or exc.response.status_code == 501
                            ):
                                raise
                            self._last_error = type(exc).__name__
                            await self.recorder.increment("kv_resolution_retries")
                            await asyncio.sleep(self.config.refresh_seconds)
                            continue
                        if result.binding != self._binding(identity):
                            raise ValueError("KV resolve binding mismatch")
                        if result.status != "PENDING":
                            break
                        await asyncio.sleep(self.config.refresh_seconds)
                    else:
                        return
                if result.status != "READY":
                    await self.recorder.increment("kv_resolve_" + result.status.lower())
                    return
                if self._engine_epoch != epoch or not await self._current(
                    identity, version
                ):
                    await self.recorder.emit(
                        "kv_first_policy_skipped",
                        identity=identity.model_dump(),
                        fields={"reason": "epoch_or_tail_changed"},
                    )
                    return
                sources = []
                lock_started = monotonic()
                async with self._lock:
                    lock_acquired = monotonic()
                    for descriptor in result.descriptors:
                        if descriptor.binding != self._binding(identity):
                            raise ValueError("KV descriptor binding mismatch")
                        if descriptor.engine.engine_epoch != epoch:
                            raise ValueError("KV resolve engine epoch mismatch")
                        source = _Source(
                            identity,
                            version,
                            descriptor.descriptor_id,
                            descriptor.engine.engine_epoch,
                            resolve_started
                            + max(
                                0.0,
                                descriptor.expires_at_monotonic
                                - result.observed_at_monotonic,
                            ),
                            inputs=inputs,
                            observation=initial,
                            observation_started=resolve_started if initial else 0.0,
                        )
                        sources.append(self._register_source(source))
                    lock_released = monotonic()
                await self.recorder.emit(
                    "kv_state_lock",
                    identity=identity.model_dump(),
                    fields={
                        "wait_ms": (lock_acquired - lock_started) * 1000,
                        "hold_ms": (lock_released - lock_acquired) * 1000,
                    },
                )
                # Embedded retention can apply KEEP while reuse/prediction runs.
                await asyncio.gather(*(self._advance(s) for s in sources))
                await collecting
                await asyncio.gather(
                    *(
                        self._advance(s)
                        for s in sources
                        if s.decision is None and not s.dirty
                    )
                )
        except Exception as exc:
            self._last_error = type(exc).__name__
            await self.recorder.increment("kv_resolution_failures")
            logger.warning("KV resolve failed: %s", type(exc).__name__)
        finally:
            collecting.cancel()
            await asyncio.gather(collecting, return_exceptions=True)
            self._response_inputs.pop((identity.job_id, identity.llm_call_id), None)
            if inputs.prediction is not None and not inputs.prediction.done():
                inputs.prediction.cancel()
            if inputs.prediction is not None:
                await asyncio.gather(inputs.prediction, return_exceptions=True)
                inputs.prediction = None

    async def _collect_response_inputs(
        self, identity: RequestIdentity, inputs: _ResponseInputs
    ) -> None:
        while True:
            # Clear before reading facts so a concurrent update cannot be lost.
            inputs.changed.clear()
            if inputs.waiting_tools:
                await inputs.changed.wait()
                continue
            prediction = inputs.prediction
            if prediction is None:
                return
            records = await self.projections.resolutions.get_for_line(
                identity.job_id, identity.line_id, identity.tail_request_id
            )
            needs_prediction = any(
                r.status == "resolving"
                and r.resolution in {"local_only", "local_leader"}
                for r in records
            )
            if not needs_prediction:
                prediction.cancel()
                await asyncio.gather(prediction, return_exceptions=True)
                return
            if prediction.done():
                try:
                    await prediction
                except (Exception, asyncio.CancelledError) as exc:
                    if (
                        isinstance(exc, asyncio.CancelledError)
                        and (task := asyncio.current_task()) is not None
                        and task.cancelling()
                    ):
                        raise
                    inputs.prediction_failed = True
                    await self.recorder.increment("tool_duration_prediction_failures")
                    logger.warning(
                        "Tool duration prediction unavailable: %s", type(exc).__name__
                    )
                return
            changed = asyncio.create_task(inputs.changed.wait())
            try:
                await asyncio.wait(
                    (prediction, changed), return_when=asyncio.FIRST_COMPLETED
                )
            finally:
                changed.cancel()
                await asyncio.gather(changed, return_exceptions=True)

    async def _valid(self, source: _Source) -> bool:
        current = await self._current(source.identity, source.tail_version)
        valid = (
            current
            and self._source_live(source)
            and self._engine_epoch == source.engine_epoch
            and self.capabilities is not None
            and self.capabilities.engine.engine_epoch == source.engine_epoch
        )
        if not current:
            self._remove_source(source)
        return valid

    async def _telemetry(self) -> dict[str, Any]:
        # Coalesce legacy capacity fallback and maintenance into one in-flight RPC.
        if self._telemetry_task is None or self._telemetry_task.done():
            self._telemetry_task = asyncio.create_task(self._read_telemetry())
        return await asyncio.shield(self._telemetry_task)

    async def _read_telemetry(self) -> dict[str, Any]:
        epoch = self._engine_epoch
        telemetry = await self._rpc(
            "POST",
            "/telemetry",
            {
                "schema_version": 1,
                "owner_scope": self.config.owner_scope,
                "expected_engine_epoch": epoch,
                "after_event_seq": self._event_seq,
            },
        )
        if telemetry["engine_epoch"] != epoch or self._engine_epoch != epoch:
            raise ValueError("KV telemetry epoch mismatch")
        for event in telemetry.get("events", ()):
            if (
                event["kind"] == "DESCRIPTOR_EXPIRED"
                and event["engine_epoch"] == epoch
                and event["owner_scope"] == self.config.owner_scope
                and self._event_seq < event["event_seq"] <= telemetry["event_seq"]
            ):
                source = self._sources.get(event["descriptor_id"])
                if source is not None and source.engine_epoch == epoch:
                    self._expire_source(source, "engine_event")
        self._event_seq = max(self._event_seq, telemetry["event_seq"])
        return telemetry

    def _needs_work(self, source: _Source) -> bool:
        if (
            source.last_action == "DROP"
            and source.pending_command is None
            and source.operation_id is None
        ):
            return source.dirty
        return (
            source.dirty
            or source.pending_command is not None
            or source.operation_id is not None
            or (
                source.decision is None
                and (source.inputs is None or source.inputs.ready)
            )
            or (
                source.last_action == "OFFLOAD"
                and source.last_status in {"FAILED", "PARTIAL"}
                and monotonic() >= source.retry_at
            )
        )

    async def refresh(self) -> None:
        # Stable policies need no polling. Local TTL and engine deadlines own expiry.
        sources = [
            self._sources[did]
            for did in tuple(self._work)
            if did in self._sources and self._needs_work(self._sources[did])
        ]
        await asyncio.gather(*(self._advance(s) for s in sources))

    async def _advance(self, source: _Source) -> None:
        started = monotonic()
        async with source.lock:
            acquired = monotonic()
            async with self._workers:
                if not await self._valid(source):
                    return
                query = source.dirty and source.observation is None
                source.dirty = False
                try:
                    await self._refresh_source(source, None, query=query)
                except httpx.HTTPStatusError as exc:
                    source.dirty = True
                    if exc.response.status_code in {409, 410}:
                        self._remove_source(source)
                    await self.recorder.increment("kv_policy_http_failures")
                    self._last_error = f"HTTP_{exc.response.status_code}"
                except (httpx.HTTPError, ValueError, FrontierConflict) as exc:
                    source.dirty = True
                    self._last_error = type(exc).__name__
                    await self.recorder.increment("kv_policy_refresh_failures")
                    logger.warning("KV source refresh failed: %s", type(exc).__name__)
                finally:
                    if self._sources.get(source.descriptor_id) is source:
                        if self._needs_work(source) or (
                            source.last_action == "OFFLOAD"
                            and source.last_status in {"PARTIAL", "FAILED"}
                        ):
                            self._work.add(source.descriptor_id)
                        else:
                            self._work.discard(source.descriptor_id)
            released = monotonic()
        await self.recorder.emit(
            "kv_source_lock",
            fields={
                "descriptor_id": source.descriptor_id,
                "wait_ms": (acquired - started) * 1000,
                "hold_ms": (released - acquired) * 1000,
            },
        )

    async def _refresh_source(
        self, source: _Source, free: int | None, *, query: bool = True
    ) -> None:
        if not await self._valid(source):
            return
        finished = (
            source.identity.job_id,
            source.identity.line_id,
            source.tail_version,
        ) in self._finished_lines
        common = {
            "schema_version": 1,
            "owner_scope": self.config.owner_scope,
            "expected_engine_epoch": source.engine_epoch,
        }
        if source.pending_command is not None:
            receipt = await self._rpc("POST", "/apply", source.pending_command)
            if not await self._valid(source):
                return
            await self._record_receipt(source, receipt)
            source.pending_command = None
        if source.operation_id is not None:
            receipt = await self._rpc(
                "POST",
                "/status",
                {
                    **common,
                    "operation_id": source.operation_id,
                },
            )
            if not await self._valid(source):
                return
            await self._record_receipt(source, receipt)
            if source.last_status == "ACCEPTED" and not finished:
                return
        if not await self._valid(source):
            return
        finished = (
            source.identity.job_id,
            source.identity.line_id,
            source.tail_version,
        ) in self._finished_lines
        retry_offload = (
            source.last_action == "OFFLOAD"
            and source.last_status in {"FAILED", "PARTIAL"}
            and monotonic() >= source.retry_at
        )
        cleanup = finished and source.last_action != "DROP"
        if source.decision is not None and not cleanup and not retry_offload:
            return
        # Once selected, only execution retries and terminal cleanup need a
        # fresh policy version. Tool/capacity changes never reselect placement.
        query = (query and source.decision is None) or retry_offload or cleanup
        if (
            query
            or source.observation is None
            or monotonic() - source.observation_started
            > self.config.observation_ttl_seconds
        ):
            query_started = monotonic()
            observation = PrefixObservation.model_validate(
                await self._rpc(
                    "POST", "/query", {**common, "descriptor_id": source.descriptor_id}
                )
            )
            if not await self._valid(source):
                return
            if (
                observation.descriptor_id != source.descriptor_id
                or observation.engine_epoch != source.engine_epoch
            ):
                raise ValueError("KV query identity mismatch")
            if source.observation is not None and (
                observation.state_version < source.observation.state_version
                or observation.event_seq < source.observation.event_seq
            ):
                raise ValueError("KV query state regressed")
            source.observation = observation
            source.observation_started = query_started
            query = True
        if not await self._valid(source):
            return
        observation = source.observation
        if (
            observation.descriptor_id != source.descriptor_id
            or observation.engine_epoch != source.engine_epoch
        ):
            raise ValueError("KV query identity mismatch")
        finished = (
            source.identity.job_id,
            source.identity.line_id,
            source.tail_version,
        ) in self._finished_lines
        if not finished and source.inputs is not None and not source.inputs.ready:
            return
        caps = Capabilities.model_validate(self.capabilities)
        if finished:
            # Releasing a finished line is lifecycle cleanup, not a second
            # optimization of the response's frozen placement decision.
            decision = RetentionDecision(
                "DROP" if caps.safe_direct_drop else None, "line_finished"
            )
        elif source.decision is not None:
            decision = source.decision
        else:
            free = observation.free_gpu_allocations
            if free is None:
                free = (await self._telemetry())["free_gpu_allocations"]
                if not await self._valid(source):
                    return
            projection = await self.projections.for_line(
                source.identity.job_id, source.identity.line_id
            )
            snapshot = await self.frontier.line_snapshot(
                source.identity.job_id, source.identity.line_id
            )
            gap = (
                0.0
                if projection.ready
                else max(0.0, (projection.t_need - datetime.now(UTC)).total_seconds())
                if projection.t_need is not None
                else None
            )
            if source.inputs is not None and source.inputs.prediction_failed:
                records = await self.projections.resolutions.get_for_line(
                    source.identity.job_id,
                    source.identity.line_id,
                    source.identity.tail_request_id,
                )
                if any(
                    r.status == "resolving"
                    and r.resolution in {"local_only", "local_leader"}
                    for r in records
                ):
                    gap = None
            queue_wait = await self._queue_wait()
            window = (
                gap
                if self.config.window_basis == "tool_only"
                else (
                    gap + queue_wait.estimate_ms / 1000
                    if gap is not None and queue_wait.estimate_ms is not None
                    else None
                )
            )
            if not await self._valid(
                source
            ) or not await self.projections.validate_current(projection):
                return
            if (
                not await self._valid(source)
                or monotonic() - source.observation_started
                > self.config.observation_ttl_seconds
            ):
                source.dirty = True
                return
            decision = choose_retention(
                config=self.config,
                capabilities=caps,
                observation=observation,
                phase=snapshot["phase"],
                retention_window_seconds=window,
                free_gpu_allocations=free,
                cost_model=self.cost_model,
            )
            source.queue_wait_estimate = queue_wait
            source.retention_window_seconds = window
            source.decision_inputs = {
                "window_basis": self.config.window_basis,
                "queue_wait_estimate": queue_wait.model_dump(),
                "retention_window_seconds": window,
                "missing_inputs": (["tool_gap"] if gap is None else [])
                + (
                    ["queue_wait"]
                    if self.config.window_basis == "tool_and_queue"
                    and queue_wait.estimate_ms is None
                    else []
                ),
                "free_gpu_allocations": free,
                "gpu_pressure": free <= 0,
                "observation": observation.model_dump(),
                "capabilities": caps.model_dump(),
                "calibration": self.cost_model.model_dump(mode="json")
                if self.cost_model
                else None,
                "candidates": [asdict(candidate) for candidate in decision.candidates],
            }
            source.decision = decision
            source.tool_gap_seconds = gap
            await self.recorder.emit(
                "kv_retention_decision",
                identity={
                    "job_id": source.identity.job_id,
                    "line_id": source.identity.line_id,
                    "llm_call_id": source.identity.llm_call_id,
                },
                fields={
                    "descriptor_id": source.descriptor_id,
                    "decision_monotonic": monotonic(),
                    "action": decision.action,
                    "reason": decision.reason,
                    "tool_gap_seconds": gap,
                    **source.decision_inputs,
                    "prediction_failed": bool(
                        source.inputs and source.inputs.prediction_failed
                    ),
                },
            )
        source.decision_reason = decision.reason
        if decision.action is None:
            await self.recorder.increment("kv_retention_unsupported")
            return
        if decision.action == source.last_action and not retry_offload:
            return
        if not await self._current(source.identity, source.tail_version):
            return
        if not await self._valid(source):
            return
        now_finished = (
            source.identity.job_id,
            source.identity.line_id,
            source.tail_version,
        ) in self._finished_lines
        if now_finished and decision.action != "DROP":
            source.dirty = True
            return
        action_id = "kv-action-" + uuid4().hex
        current_version = observation.effective_policy_version or 0
        if current_version < source.policy_version:
            raise ValueError("KV policy version regressed")
        source.policy_version = current_version + 1
        source.operation_id = None
        source.action_id = action_id
        source.pending_command = {
            **common,
            "action_id": action_id,
            "idempotency_key": action_id,
            "action": decision.action,
            "descriptor_id": source.descriptor_id,
            "expected_policy_version": current_version,
            "policy_version": current_version + 1,
            "source_llm_call_id": source.identity.llm_call_id,
            # vLLM binds this field to CallBinding.request_id (logical request).
            "expected_tail_request_id": source.identity.request_id,
            "expected_tail_version": source.tail_version,
            "decision_ref": decision.reason,
        }
        source.last_action = decision.action
        receipt = await self._rpc("POST", "/apply", source.pending_command)
        if not await self._valid(source):
            return
        await self._record_receipt(source, receipt)
        source.pending_command = None

    async def _record_receipt(self, source: _Source, receipt: dict[str, Any]) -> None:
        if (
            receipt["action_id"] != source.action_id
            or receipt["descriptor_id"] != source.descriptor_id
            or receipt["owner_scope"] != self.config.owner_scope
            or receipt["engine_epoch"] != source.engine_epoch
            or receipt["action"] != source.last_action
            or (
                source.operation_id is not None
                and receipt["operation_id"] != source.operation_id
            )
            or (
                source.pending_command is not None
                and receipt.get("idempotency_key")
                != source.pending_command["idempotency_key"]
            )
            or (
                receipt["status"] in {"ACCEPTED", "APPLIED", "PARTIAL"}
                and receipt.get("applied_policy_version") != source.policy_version
            )
        ):
            raise ValueError("KV policy receipt identity mismatch")
        status = receipt["status"]
        if status not in {
            "ACCEPTED",
            "APPLIED",
            "PARTIAL",
            "FAILED",
            "EXPIRED",
            "STALE",
            "UNSUPPORTED",
        }:
            raise ValueError("unknown KV receipt status")
        source.last_status = status
        if source.last_action == "OFFLOAD" and status in {"FAILED", "PARTIAL"}:
            source.retry_at = monotonic() + self.config.refresh_seconds
        source.operation_id = receipt["operation_id"] if status == "ACCEPTED" else None
        await self.recorder.emit(
            "kv_policy_receipt",
            identity={
                "job_id": source.identity.job_id,
                "line_id": source.identity.line_id,
                "llm_call_id": source.identity.llm_call_id,
            },
            fields={
                k: receipt.get(k)
                for k in (
                    "action",
                    "status",
                    "action_id",
                    "descriptor_id",
                    "operation_id",
                    "applied_policy_version",
                    "cpu_committed_bytes",
                    "gpu_reclaimed_bytes",
                    "skipped_reasons",
                )
            },
        )
        if status in {"FAILED", "PARTIAL", "EXPIRED", "STALE", "UNSUPPORTED"}:
            await self.recorder.increment("kv_policy_" + status.lower())
        if source.last_action == "DROP" and status == "APPLIED":
            self._remove_source(source)

    def snapshot(self) -> dict[str, Any]:
        for source in list(self._sources.values()):
            self._source_live(source)
        return {
            "status": self.status,
            "last_error": self._last_error,
            "capabilities": self.capabilities.model_dump()
            if self.capabilities
            else None,
            "sources": [
                {
                    "descriptor_id": s.descriptor_id,
                    "action": s.last_action,
                    "receipt_status": s.last_status,
                    "decision_reason": s.decision_reason,
                    "selected_action": s.decision.action if s.decision else None,
                    "tool_gap_seconds": s.tool_gap_seconds,
                    "decision_inputs": s.decision_inputs,
                    "inputs_ready": s.inputs is None or s.inputs.ready,
                    "remaining_ttl_seconds": max(
                        0.0, s.expires_at_monotonic - monotonic()
                    ),
                }
                for s in self._sources.values()
            ],
            "target_prefix_basis": "COLD:no_target_proof",
            "cost_model": self.cost_model.version
            if self.cost_model
            else "unknown:no_calibration",
            "refresh_scope": "receipts_retries_expiry_and_line_cleanup",
            "source_expirations": dict(self._source_expirations),
        }

    async def run(self) -> None:
        while True:
            await self.negotiate()
            try:
                await self.refresh()
            except Exception as exc:
                self._last_error = type(exc).__name__
                await self.recorder.increment("kv_refresh_failures")
                logger.warning("KV refresh failed: %s", type(exc).__name__)
            if not self._tasks and not self._bound:
                self._finished_lines.intersection_update(
                    {
                        (s.identity.job_id, s.identity.line_id, s.tail_version)
                        for s in self._sources.values()
                    }
                )
            await asyncio.sleep(self.config.refresh_seconds)

    async def close(self) -> None:
        if self._telemetry_task is not None:
            self._telemetry_task.cancel()
            await asyncio.gather(self._telemetry_task, return_exceptions=True)
        for task in self._tasks:
            task.cancel()
        await asyncio.gather(*self._tasks, return_exceptions=True)
        self._clear_sources()
