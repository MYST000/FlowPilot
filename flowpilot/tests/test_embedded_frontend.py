"""Exercise the native frontend boundary without importing GPU executors."""

from __future__ import annotations

import asyncio
import builtins
import json
from datetime import UTC, datetime
from types import SimpleNamespace

import httpx
import pytest
from cryptography.fernet import Fernet
from fastapi import FastAPI, Request
from pydantic import BaseModel, ConfigDict
from test_gateway import _headers

from flowpilot.config import InferenceInstance, Settings
from flowpilot.embedded.backend import NativeByteStream, NativeServingBackend
from flowpilot.embedded.frontend import WorkflowRuntime, wants_workflow
from flowpilot.observability.trace import InMemoryTraceSink
from flowpilot.protocol import ToolRegistryEntry


class NativeRequest(BaseModel):
    model_config = ConfigDict(extra="allow")
    model: str
    stream: bool = False


class NativeResult(BaseModel):
    model_config = ConfigDict(extra="allow")
    id: str


class Engine:
    def __init__(self):
        self.aborted = []
        self.health_checks = 0
        self.engine_core = self

    async def abort(self, ids):
        self.aborted.extend(ids)

    async def check_health(self):
        self.health_checks += 1

    async def call_utility_async(self, method, *args):
        assert method == "flowpilot_snapshot"
        return {"admission": {"queue_owner": "engine_core"}}


class Serving:
    def __init__(self, engine):
        self.engine = engine
        self.requests = []
        self.fail = False
        self.block = False
        self.tool_mode = False
        self.started = asyncio.Event()

    async def create_chat_completion(self, parsed, raw):
        self.requests.append((parsed, raw))
        raw.state.flowpilot_engine_request_ids.append("native-chat-1")
        self.started.set()
        if self.fail:
            raise RuntimeError("engine failed")
        if self.block:
            await asyncio.Event().wait()
        if parsed.stream:

            async def chunks():
                yield (
                    'data: {"id":"native-chat-1","choices":'
                    '[{"delta":{"content":"hello"},"finish_reason":null}]}\n\n'
                )
                await asyncio.Event().wait()

            return chunks()
        if self.tool_mode and not any(
            msg.get("role") == "tool" for msg in getattr(parsed, "messages", [])
        ):
            return NativeResult(
                id=f"native-chat-{len(self.requests)}",
                choices=[
                    {
                        "finish_reason": "tool_calls",
                        "message": {
                            "role": "assistant",
                            "tool_calls": [
                                {
                                    "id": f"tool-{len(self.requests)}",
                                    "type": "function",
                                    "function": {
                                        "name": "web_search",
                                        "arguments": '{"q":"private"}',
                                    },
                                }
                            ],
                        },
                    }
                ],
            )
        return NativeResult(
            id="native-chat-1",
            choices=[
                {
                    "message": {"role": "assistant", "content": "hello"},
                    "finish_reason": "stop",
                }
            ],
        )

    async def create_responses(self, parsed, raw):
        self.requests.append((parsed, raw))
        raw.state.flowpilot_engine_request_ids.append("native-response-1_0")
        return NativeResult(id="native-response-1", status="completed", output=[])


@pytest.fixture
async def runtime(tmp_path, monkeypatch):
    monkeypatch.setattr(
        NativeServingBackend,
        "request_models",
        staticmethod(lambda: (NativeRequest, NativeRequest)),
    )
    native = FastAPI()
    engine = Engine()
    serving = Serving(engine)
    native.state.engine_client = engine
    native.state.openai_serving_chat = serving
    native.state.openai_serving_responses = serving
    settings = Settings(
        instances=(InferenceInstance("embedded-vllm", "http://embedded.invalid/v1"),),
        trace_path=tmp_path / "trace.jsonl",
        ingress_api_key="test-key",
        reuse_enabled=True,
        reuse_cache_path=tmp_path / "reuse.sqlite",
        web_tool_registry=(
            ToolRegistryEntry(
                tool_name="web_search",
                canonical_tool_family="web_search",
                tool_version="1",
                result_schema_version="1",
            ),
        ),
        dcs_enabled=True,
        dcs_wal_path=tmp_path / "dcs.sqlite",
        dcs_encryption_key=Fernet.generate_key().decode(),
    )
    sink = InMemoryTraceSink()
    workflow = WorkflowRuntime(native, settings, trace_sink=sink)
    native.state.flowpilot = workflow
    native.mount("/flowpilot", workflow.app)

    @native.post("/v1/chat/completions")
    async def chat(request: Request):
        return await workflow.generate(request, "chat")

    @native.post("/v1/responses")
    async def responses(request: Request):
        return await workflow.generate(request, "responses")

    await workflow.start()
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=native), base_url="http://native"
    ) as client:
        auth = {"x-flowpilot-api-key": "test-key"}
        response = await client.post(
            "/flowpilot/v1/jobs", headers=auth, json={"job_id": "job-1"}
        )
        assert response.status_code == 201
        response = await client.post(
            "/flowpilot/v1/lines",
            headers=auth,
            json={
                "job_id": "job-1",
                "line_id": "line-1",
                "conversation_id": "conversation-line-1",
                "context_epoch": 1,
                "base_context_cursor": "cursor-0",
                "context_digest": "a" * 64,
            },
        )
        assert response.status_code == 201
        yield SimpleNamespace(
            workflow=workflow,
            client=client,
            native=native,
            engine=engine,
            serving=serving,
            sink=sink,
        )
    await workflow.close()


@pytest.mark.parametrize("path", ["chat/completions", "responses"])
async def test_native_generation_uses_workflow_without_external_queue(runtime, path):
    response = await runtime.client.post(
        "/v1/" + path, headers=_headers(), json={"model": "model", "messages": []}
    )
    assert response.status_code == 200, response.text
    assert response.json()["id"].startswith("native-")
    assert runtime.workflow.app.state.scheduling.queue is None
    assert len(runtime.serving.requests) == 1
    assert runtime.serving.requests[0][1].app is runtime.native
    calls = await runtime.workflow.app.state.llm_gateway.gateway_calls()
    assert calls[0]["phase"] == "completed"
    assert response.headers["x-flowpilot-llm-call-id"] == "call-1"
    # A forbidden-network transport is installed, so any proxy or heartbeat
    # request would have raised during this test.
    health = await runtime.client.get("/flowpilot/health")
    assert health.status_code == 200
    assert runtime.engine.health_checks == 1
    state = await runtime.client.get(
        "/flowpilot/v1/scheduling/state", headers=_headers()
    )
    assert state.json()["external_admission_queue"] is False


async def test_native_lifecycle_without_optional_predictor(tmp_path, monkeypatch):
    from flowpilot.embedded.frontend import init, shutdown, start

    original_import = builtins.__import__

    def without_predictor(name, *args, **kwargs):
        if name.split(".", 1)[0] in {"predictor", "flowpilot_predictor_bridge"}:
            raise AssertionError("disabled predictor must not be imported")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", without_predictor)
    native = FastAPI()
    engine = Engine()
    engine.vllm_config = SimpleNamespace(
        additional_config={
            "flowpilot": {
                "enabled": True,
                "workflow": {
                    "trace_path": str(tmp_path / "trace.jsonl"),
                    "ingress_api_key": "test-key",
                    "forecast_enabled": False,
                    "synthetic_tool_duration_enabled": False,
                },
            }
        },
        parallel_config=SimpleNamespace(data_parallel_size=1),
        scheduler_config=SimpleNamespace(policy="fcfs"),
    )
    native.state.engine_client = engine
    native.state.flowpilot_parent_app = native
    await init(engine, native.state, SimpleNamespace(api_server_count=1))
    try:
        await start(native.state)
        state = native.state.flowpilot.app.state
        assert state.tool_duration_adapter is None
        assert state.llm_gateway._forecast_manager is None
        assert state.llm_gateway._duration_tasks == set()
        assert state.tool_resolutions._duration_prior is None
        assert state.forecast_manager._sweeper is None
    finally:
        await shutdown(native.state)
    assert native.state.flowpilot.client.is_closed


async def test_tool_readiness_uses_facts_when_prediction_is_disabled(runtime):
    runtime.serving.tool_mode = True
    response = await runtime.client.post(
        "/v1/chat/completions", headers=_headers(), json={"model": "model"}
    )
    assert response.status_code == 200, response.text
    state = runtime.workflow.app.state
    assert state.tool_duration_adapter is None
    assert state.llm_gateway._forecast_manager is None
    projection = await state.projection_calculator.for_line("job-1", "line-1")
    assert not projection.ready
    assert projection.unresolved_tool_count == 1
    assert projection.t_need is None
    records = await state.tool_resolutions.get_for_line("job-1", "line-1", "tail-1")
    assert records[0].duration_estimate_ms is None

    for sequence, kind in enumerate(("start", "finish"), 1):
        accepted = await runtime.client.post(
            "/flowpilot/v1/events/tools",
            headers={"x-flowpilot-api-key": "test-key"},
            json={
                "event_id": f"tool-1-{kind}",
                "event_kind": kind,
                "sequence": sequence,
                "execution_attempt": 1,
                "job_id": "job-1",
                "line_id": "line-1",
                "context_epoch": 1,
                "tail_request_id": "tail-1",
                "llm_call_id": "call-1",
                "action_id": "action-1",
                "tool_call_id": "tool-1",
                "tool_name": "web_search",
                "tool_class": "web",
                "observed_at": datetime.now(UTC).isoformat(),
                "request_id": "request-1",
                "attempt": 1,
                "conversation_id": "conversation-line-1",
                **(
                    {"result_size_bytes": 2, "measured_latency_ms": 1.0}
                    if kind == "finish"
                    else {}
                ),
            },
        )
        assert accepted.status_code == 202, accepted.text
        projection = await state.projection_calculator.for_line("job-1", "line-1")
        if kind == "start":
            assert not projection.ready
            assert projection.t_need is None
        else:
            assert projection.ready
            assert projection.unresolved_tool_count == 0
            assert projection.t_need is not None
            assert projection.t_need <= projection.computed_at
    assert state.llm_gateway._duration_tasks == set()
    assert await state.forecast_manager.snapshot() == {
        "active_requests": [],
        "results": [],
    }
    assert state.forecast_manager._sweeper is None


async def test_mounted_controls_keep_authentication(runtime):
    response = await runtime.client.get("/flowpilot/v1/gateway-calls")
    assert response.status_code == 401
    response = await runtime.client.get(
        "/flowpilot/v1/gateway-calls", headers={"x-flowpilot-api-key": "bad"}
    )
    assert response.status_code == 401


async def test_native_error_rolls_back_tail_and_aborts_actual_request(runtime):
    runtime.serving.fail = True
    response = await runtime.client.post(
        "/v1/chat/completions", headers=_headers(), json={"model": "model"}
    )
    assert response.status_code == 502
    assert runtime.engine.aborted == ["native-chat-1"]
    calls = await runtime.workflow.app.state.llm_gateway.gateway_calls()
    assert calls[0]["phase"] == "upstream_failed"
    tail = await runtime.workflow.app.state.frontier.line_snapshot("job-1", "line-1")
    assert tail["phase"] != "ACTIVE"


async def test_closing_partial_native_stream_aborts_and_cleans_workflow(runtime):
    body = json.dumps({"model": "model", "stream": True}).encode()
    request = Request(
        {
            "type": "http",
            "method": "POST",
            "path": "/v1/chat/completions",
            "headers": [(k.encode(), v.encode()) for k, v in _headers().items()],
            "query_string": b"",
            "app": runtime.native,
        }
    )
    request._body = body
    response = await runtime.workflow.generate(request, "chat")
    iterator = response.body_iterator
    chunk = await anext(iterator)
    assert b"hello" in chunk
    await iterator.aclose()
    assert runtime.engine.aborted == ["native-chat-1"]
    calls = await runtime.workflow.app.state.llm_gateway.gateway_calls()
    assert calls[0]["phase"] == "cancelled"
    tail = await runtime.workflow.app.state.frontier.line_snapshot("job-1", "line-1")
    assert tail["phase"] != "ACTIVE"


async def test_cancel_during_native_generation_cleans_up(runtime):
    runtime.serving.block = True
    pending = asyncio.create_task(
        runtime.client.post(
            "/v1/chat/completions", headers=_headers(), json={"model": "model"}
        )
    )
    await asyncio.wait_for(runtime.serving.started.wait(), timeout=2)
    assert runtime.serving.requests
    pending.cancel()
    with pytest.raises(asyncio.CancelledError):
        await pending
    assert runtime.engine.aborted == ["native-chat-1"]
    calls = await runtime.workflow.app.state.llm_gateway.gateway_calls()
    assert calls[0]["phase"] == "cancelled"


def test_partial_metadata_uses_identity_validation():
    request = Request({"type": "http", "headers": [(b"x-flowpilot-api-key", b"key")]})
    assert wants_workflow(request)
    assert not wants_workflow(Request({"type": "http", "headers": []}))


async def test_responses_events_keep_native_sse_and_cancel_all_child_ids():
    class Event(BaseModel):
        type: str
        sequence_number: int

    async def source():
        yield Event(type="response.created", sequence_number=0)
        await asyncio.Event().wait()

    engine = Engine()
    stream = NativeByteStream(
        source(),
        responses_api=True,
        engine_client=engine,
        request_ids=["resp_0", "resp_1"],
    )
    iterator = stream.__aiter__()
    event = await anext(iterator)
    assert event.startswith(b"event: response.created\ndata: ")
    await stream.aclose()
    await stream.aclose()
    assert engine.aborted == ["resp_0", "resp_1"]
    await iterator.aclose()


async def test_native_done_does_not_abort_completed_generation():
    async def source():
        yield "data: [DONE]\n\n"

    engine = Engine()
    stream = NativeByteStream(
        source(), responses_api=False, engine_client=engine, request_ids=["chat-1"]
    )
    iterator = stream.__aiter__()
    assert await anext(iterator) == b"data: [DONE]\n\n"
    # SDK closes on the terminal frame rather than reading transport EOF.
    await stream.aclose()
    assert engine.aborted == []
    await iterator.aclose()


async def test_incomplete_native_stream_aborts_at_eof():
    async def source():
        yield 'data: {"choices":[]}\n\n'

    engine = Engine()
    stream = NativeByteStream(
        source(), responses_api=False, engine_client=engine, request_ids=["chat-1"]
    )
    assert len([chunk async for chunk in stream]) == 1
    await stream.aclose()
    assert engine.aborted == ["chat-1"]


async def test_real_reuse_store_drives_native_dcs_continuation_and_ack(
    runtime, tmp_path
):
    from reuse_support import api_execution

    runtime.serving.tool_mode = True
    client = runtime.client
    auth = {"x-flowpilot-api-key": "test-key"}
    first = await client.post(
        "/v1/chat/completions",
        headers=_headers(),
        json={"model": "model", "messages": []},
    )
    assert first.status_code == 200
    identity = {
        "job_id": "job-1",
        "line_id": "line-1",
        "tail_request_id": "tail-1",
        "llm_call_id": "call-1",
        "action_id": "action-1",
        "tool_call_id": "tool-1",
    }
    resolved = await client.post(
        "/flowpilot/v1/reuse/resolve",
        headers=auth,
        json={
            "identity": identity,
            "tool_name": "web_search",
            "arguments": {"q": "private"},
            "scope": {},
        },
    )
    assert resolved.status_code == 200, resolved.text
    assert resolved.json()["decision"] == "sync_and_execute_as_leader"
    publication = await api_execution(
        client,
        auth,
        identity,
        resolved.json(),
        {"items": [{"title": "cached-private-result"}]},
        tool_name="web_search",
        conversation_id="conversation-line-1",
    )
    published = await client.post(
        f"/flowpilot/v1/reuse/bindings/{resolved.json()['binding_id']}/result",
        headers=auth,
        json=publication,
    )
    assert published.status_code == 200, published.text
    registered = await client.post(
        "/flowpilot/v1/lines",
        headers=auth,
        json={
            "job_id": "job-1",
            "line_id": "line-2",
            "conversation_id": "conversation-line-2",
            "context_epoch": 1,
            "base_context_cursor": "cursor-0",
            "context_digest": "a" * 64,
        },
    )
    assert registered.status_code == 201
    headers = _headers(
        request_id="request-2", call_id="call-2", tail_request_id="tail-2"
    )
    headers.update(
        {
            "x-flowpilot-line-id": "line-2",
            "x-flowpilot-conversation-id": "conversation-line-2",
        }
    )
    headers["x-flowpilot-reuse-policy"] = json.dumps(
        {
            "allowed_tool_names": ["web_search"],
            "deferred": True,
            "policy_version": 1,
            "expected_policy_version": 0,
            "lease_id": "lease-native",
            "lease_seconds": 60,
            "max_messages": 20,
            "max_bytes": 10000,
            "max_internal_continuations": 3,
            "delta_ttl_seconds": 60,
        }
    )
    response = await client.post(
        "/v1/chat/completions",
        headers=headers,
        json={
            "model": "model",
            "messages": [{"role": "user", "content": "question-private"}],
        },
    )
    assert response.status_code == 200, response.text
    payload = response.json()
    assert payload["choices"][0]["message"]["content"] == "hello"
    metadata = payload["flowpilot"]
    assert len(metadata["batches"]) == 1
    decision = metadata["batches"][0]["decisions"][0]
    assert decision["decision"] == "defer_with_cached_result"
    assert decision["reuse_kind"] == "exact_historical"
    assert len(runtime.serving.requests) == 3
    continuation, native_request = runtime.serving.requests[-1]
    assert continuation.messages[-1]["role"] == "tool"
    assert continuation.messages[-1]["tool_call_id"] == "tool-2"
    assert "cached-private-result" in json.dumps(continuation.messages[-1]["content"])
    assert native_request.app is runtime.native
    assert native_request.headers["x-flowpilot-request-origin"] == "scheduler_delegated"
    assert metadata["final_identity"]["llm_call_id"] != "call-2"
    reference = metadata["dcs_reference"]
    sync = await client.post(
        "/flowpilot/v1/dcs/sync",
        headers=auth,
        json={
            "reference": reference,
            "barrier_reason": "terminal_response",
            "parent_llm_call_id": metadata["final_identity"]["llm_call_id"],
            "barrier_messages": [{"role": "assistant", "content": "hello"}],
        },
    )
    assert sync.status_code == 200, sync.text
    ack = await client.post(
        "/flowpilot/v1/dcs/sync/ack",
        headers=auth,
        json={
            "reference": reference,
            "first_seq": sync.json()["first_seq"],
            "last_seq": sync.json()["last_seq"],
            "delta_digest": sync.json()["delta_digest"],
            "new_context_cursor": "cursor-2",
            "new_context_digest": "b" * 64,
        },
    )
    assert ack.status_code == 200, ack.text
    assert ack.json()["state"] == "acked"
    assert runtime.workflow.app.state.scheduling.queue is None
    trace = json.dumps(runtime.sink.records)
    assert "context_delta_append" in trace
    assert "context_sync_ack" in trace
    assert "cached-private-result" not in trace
    assert b"cached-private-result" not in (tmp_path / "dcs.sqlite").read_bytes()
