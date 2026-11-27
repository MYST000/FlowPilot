"""Host the existing workflow state machines inside the native vLLM server."""

from __future__ import annotations

from typing import Any

import httpx
from fastapi.routing import APIRoute
from starlette.requests import Request
from starlette.routing import compile_path

from flowpilot.app import _proxy_request, create_app
from flowpilot.frontier.store import FrontierConflict
from flowpilot.gateway.call_state import GatewayCallPhase

from .backend import NativeServingBackend


class NoNetworkTransport(httpx.AsyncBaseTransport):
    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        raise RuntimeError("Embedded FlowPilot must use native serving/EngineCore IPC")


class EmbeddedSchedulingRuntime:
    """Collect workflow facts without an admission queue or heartbeat loop."""

    queue = None

    def __init__(
        self, engine_client: Any, *, client, settings, frontier, projections, recorder
    ):
        self.engine_client = engine_client
        self.frontier = frontier
        self.retention = None
        self._retention_task = None
        if settings.retention.enabled:
            from flowpilot.scheduling.embedded_retention import (
                EngineRetentionController,
            )

            self.retention = EngineRetentionController(
                client,
                settings.instances[0].base_url,
                settings.retention,
                frontier,
                projections,
                recorder,
                api_key=settings.upstream_control_api_key,
                cost_model=settings.admission.cost_model,
                utility_call=engine_client.engine_core.call_utility_async,
            )

    async def start(self):
        if self.retention is not None:
            import asyncio

            await self.retention.negotiate()
            self._retention_task = asyncio.create_task(self.retention.run())

    async def admit(
        self, identity, call, snapshot, payload, tail_version, api_kind="chat"
    ):
        current = await self.frontier.line_snapshot(identity.job_id, identity.line_id)
        if (
            current["version"] != tail_version
            or current["tail_request_id"] != identity.tail_request_id
            or current["llm_call_id"] != identity.llm_call_id
            or current["phase"] != "ACTIVE"
            or current["dependencies"]
        ):
            raise FrontierConflict("request no longer matches ready tail")

    async def terminal(self, call):
        if self.retention is not None and call.phase != GatewayCallPhase.COMPLETED:
            self.retention.forget(call.job_id, call.llm_call_id)

    async def dependencies_changed(self, job_id):
        # Incomplete workflow successors have no native Request yet.
        return None

    async def snapshot(self):
        state = await self.engine_client.engine_core.call_utility_async(
            "flowpilot_snapshot"
        )
        return {
            **state,
            "execution_mode": "embedded",
            "external_admission_queue": False,
            "kv": self.retention.snapshot()
            if self.retention is not None
            else {"status": "disabled"},
        }

    async def close(self):
        if self._retention_task is not None:
            import asyncio

            self._retention_task.cancel()
            await asyncio.gather(self._retention_task, return_exceptions=True)
        if self.retention is not None:
            await self.retention.close()


class WorkflowRuntime:
    def __init__(
        self, native_app, settings, *, tool_duration_adapter=None, trace_sink=None
    ):
        self.native_app = native_app
        self.client = httpx.AsyncClient(transport=NoNetworkTransport())
        backend = NativeServingBackend(native_app)
        self.app = create_app(
            settings,
            http_client=self.client,
            inference_backend=backend,
            scheduling_factory=lambda **kwargs: EmbeddedSchedulingRuntime(
                native_app.state.engine_client, **kwargs
            ),
            tool_duration_adapter=tool_duration_adapter,
            trace_sink=trace_sink,
        )
        self.app.state.embedded = True
        # Only control routes live in the mounted app. The original native
        # Chat/Responses endpoints invoke generate() explicitly below.
        controls = []
        for route in self.app.router.routes:
            if not isinstance(route, APIRoute):
                continue
            path = route.path
            if not path.startswith("/flowpilot/"):
                continue
            route.path = path.removeprefix("/flowpilot")
            route.path_regex, route.path_format, route.param_convertors = compile_path(
                route.path
            )
            controls.append(route)
        self.app.router.routes = controls
        self._lifespan = None

    async def start(self):
        if self._lifespan is None:
            context = self.app.router.lifespan_context(self.app)
            await context.__aenter__()
            self._lifespan = context

    async def close(self):
        try:
            if self._lifespan is not None:
                context, self._lifespan = self._lifespan, None
                await context.__aexit__(None, None, None)
        finally:
            await self.client.aclose()

    async def generate(self, request: Request, api_kind: str):
        scope = dict(request.scope)
        scope["app"] = self.app
        forwarded = Request(scope, receive=request.receive)
        forwarded._body = await request.body()
        path = "/v1/chat/completions" if api_kind == "chat" else "/v1/responses"
        return await _proxy_request(forwarded, path, api_kind)


def wants_workflow(request: Request) -> bool:
    # Partial metadata must reach the identity validator, never bypass it.
    return any(name.startswith("x-flowpilot-") for name in request.headers)


def attach(app: Any, args: Any) -> None:
    additional = getattr(args, "additional_config", None) or {}
    if additional.get("flowpilot", {}).get("enabled", False):
        app.state.flowpilot_parent_app = app


async def init(engine_client: Any, state: Any, args: Any) -> None:
    from flowpilot.embedded_config import (
        embedded_config_from_vllm,
        settings_from_vllm,
        validate_embedded_server,
    )

    config = embedded_config_from_vllm(engine_client.vllm_config)
    if not config.enabled:
        return
    validate_embedded_server(engine_client.vllm_config, args)
    app = state.flowpilot_parent_app
    settings = settings_from_vllm(engine_client.vllm_config)
    predictor = None
    if config.predictor_config_path is not None:
        from pathlib import Path

        from flowpilot_predictor_bridge.framework import FrameworkPredictor
        from flowpilot_predictor_bridge.runtime import PredictorRuntime

        predictor = FrameworkPredictor(
            PredictorRuntime.from_config(Path(config.predictor_config_path))
        )
    runtime = WorkflowRuntime(app, settings, tool_duration_adapter=predictor)
    state.flowpilot = runtime
    app.mount("/flowpilot", runtime.app)


async def start(state: Any) -> None:
    runtime = getattr(state, "flowpilot", None)
    if runtime is not None:
        await runtime.start()


async def shutdown(state: Any) -> None:
    runtime = getattr(state, "flowpilot", None)
    if runtime is not None:
        await runtime.close()
