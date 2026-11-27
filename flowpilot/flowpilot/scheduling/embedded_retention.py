"""Workflow input collection backed by native EngineCore utility calls.

The inherited controller manages Tool/predictor collection and source lifetimes.
Only EngineCore selects retention and creates KV policy commands in this mode.
"""

import asyncio
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime
from time import monotonic
from typing import Any
from uuid import uuid4

import httpx

from flowpilot.scheduling.retention import RetentionController, _Source
from flowpilot.scheduling.retention_policy import RetentionCandidate, RetentionDecision
from flowpilot.scheduling.wait_feedback import QueueWaitEstimate

UtilityCall = Callable[..., Awaitable[Any]]


class NativeKVControlClient:
    """Same control semantics over the existing IPC; performs no HTTP requests."""

    METHODS = {
        "/capabilities": "kv_control_capabilities",
        "/query": "query_kv_descriptor",
        "/apply": "apply_kv_policy",
        "/status": "kv_operation_status",
        "/resolve": "resolve_finished_descriptor",
        "/telemetry": "kv_control_telemetry",
        "/retention/update": "flowpilot_retention_update",
        "/retention/snapshot": "flowpilot_retention_snapshot",
    }

    def __init__(self, utility_call: UtilityCall) -> None:
        self.utility_call = utility_call

    async def call(self, path: str, body: Any = None) -> dict[str, Any]:
        method = self.METHODS[path]
        try:
            result = await self.utility_call(
                method, *((body,) if body is not None else ())
            )
        except Exception as exc:
            # EngineCore reports failed utility calls as generic Exceptions.
            # Preserve the collector's recoverable transport-error contract;
            # cancellation remains unwrapped and still terminates shutdown.
            raise httpx.TransportError(f"EngineCore utility {method} failed") from exc
        if not isinstance(result, dict):
            raise ValueError("invalid native KV control response")
        if "kv_control_error" in result:
            code = result["kv_control_error"]
            status = (
                501
                if code.endswith("DISABLED")
                else 403
                if code == "OWNER_MISMATCH"
                else 410
                if code.endswith("EXPIRED") and code != "RETENTION_DEMAND_EXPIRED"
                else 503
                if code == "RETENTION_DEMAND_EXPIRED"
                else 409
            )
            # Keep the controller's existing explicit error/expiry contract. The
            # request object is diagnostic metadata, never sent over a network.
            request = httpx.Request("POST", "http://engine-core" + path)
            response = httpx.Response(status, request=request, json=result)
            raise httpx.HTTPStatusError(code, request=request, response=response)
        if result.get("schema_version") != 1:
            raise ValueError("incompatible native KV control schema")
        return result


class EngineRetentionController(RetentionController):
    def __init__(self, *args: Any, utility_call: UtilityCall, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.native_control = NativeKVControlClient(utility_call)

    def tool_resolved(self, identity: Any) -> None:
        super().tool_resolved(identity)
        self.line_changed(identity.job_id, identity.line_id)

    async def _rpc(self, method: str, path: str, body: Any = None) -> dict[str, Any]:
        started = monotonic()
        fields = {
            "rpc_id": uuid4().hex,
            "path": path,
            "transport": "ipc",
            "started_monotonic": started,
            **{
                key: body[key]
                for key in (
                    "descriptor_id",
                    "action_id",
                    "operation_id",
                    "llm_call_id",
                    "expected_engine_epoch",
                    "tail_version",
                )
                if isinstance(body, dict) and key in body
            },
        }
        await self.recorder.emit("kv_rpc_start", fields=fields)
        error = None
        try:
            try:
                async with asyncio.timeout(self.config.timeout_seconds):
                    return await self.native_control.call(path, body)
            except TimeoutError as exc:
                raise httpx.ReadTimeout("EngineCore utility deadline exceeded") from exc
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
        inputs_pending = (
            not finished and source.inputs is not None and not source.inputs.ready
        )
        if inputs_pending and (
            source.pending_keep_sent or not self.capabilities.gpu_retention_preference
        ):
            return
        observed = monotonic()
        gap = source.tool_gap_seconds
        phase = "TERMINAL" if finished else "BLOCKED"
        if (
            not finished
            and not inputs_pending
            and (source.decision is None or source.decision.action == "KEEP")
        ):
            projection = await self.projections.for_line(
                source.identity.job_id, source.identity.line_id
            )
            phase = "READY" if projection.ready else "BLOCKED"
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
            if not await self.projections.validate_current(projection):
                source.dirty = True
                return
        if not await self._valid(source):
            return
        result = await self._rpc(
            "POST",
            "/retention/update",
            {
                "schema_version": 1,
                "binding": self._binding(source.identity),
                "descriptor_id": source.descriptor_id,
                "expected_engine_epoch": source.engine_epoch,
                "tail_version": source.tail_version,
                "phase": phase,
                "inputs_pending": inputs_pending,
                "tool_gap_seconds": gap,
                "observed_at_monotonic": observed,
                "prediction_failed": bool(
                    source.inputs and source.inputs.prediction_failed
                ),
                "terminal": finished,
            },
        )
        if inputs_pending:
            # The normal delivery still sends the Tool facts once collection ends.
            source.pending_keep_sent = True
            return
        if not await self._valid(source):
            return
        if (
            result["descriptor_id"] != source.descriptor_id
            or result["engine_epoch"] != source.engine_epoch
            or result["binding"] != self._binding(source.identity)
        ):
            raise ValueError("native retention decision identity mismatch")
        raw = result["decision"]
        first = source.decision is None
        source.decision = RetentionDecision(
            raw["action"],
            raw["reason"],
            tuple(RetentionCandidate(**item) for item in raw["candidates"]),
        )
        source.decision_reason = raw["reason"]
        source.decision_inputs = result["decision_inputs"]
        source.tool_gap_seconds = result["decision_inputs"]["tool_gap_seconds"]
        source.retention_window_seconds = result["decision_inputs"][
            "retention_window_seconds"
        ]
        source.queue_wait_estimate = QueueWaitEstimate.model_validate(
            result["decision_inputs"]["queue_wait_estimate"]
        )
        if first:
            await self.recorder.emit(
                "kv_retention_decision",
                identity={
                    "job_id": source.identity.job_id,
                    "line_id": source.identity.line_id,
                    "llm_call_id": source.identity.llm_call_id,
                },
                fields={
                    "descriptor_id": source.descriptor_id,
                    "action": raw["action"],
                    "reason": raw["reason"],
                    **result["decision_inputs"],
                },
            )
        receipt = result["receipt"]
        if receipt is not None:
            if (
                receipt["action"] == "KEEP"
                and receipt["status"] == source.last_status == "APPLIED"
                and receipt["action_id"] == source.action_id
            ):
                return
            source.last_action = receipt["action"]
            source.action_id = receipt["action_id"]
            source.policy_version = receipt.get("applied_policy_version") or 0
            source.operation_id = None
            source.pending_command = None
            await self._record_receipt(source, receipt)

    def snapshot(self) -> dict[str, Any]:
        return {
            **super().snapshot(),
            "decision_owner": "engine_core",
            "transport": "ipc",
        }
