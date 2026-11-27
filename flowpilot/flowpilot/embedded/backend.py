"""Native Serving adapter: no HTTP connection, ASGI dispatch, or tokenization copy.

httpx.Response is only the response envelope consumed by the existing workflow
state machine. Native Serving performs the one actual rendering/generation pass.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Mapping
from typing import Any

import httpx
from pydantic import ValidationError
from starlette.requests import Request

from flowpilot.config import InferenceInstance


class NativeByteStream(httpx.AsyncByteStream):
    def __init__(
        self,
        iterator: AsyncIterator[Any],
        *,
        responses_api: bool,
        engine_client: Any,
        request_ids: list[str],
    ) -> None:
        self.iterator = iterator
        self.responses_api = responses_api
        self.engine_client = engine_client
        self.request_ids = request_ids
        self.completed = False
        self.closed = False

    async def __aiter__(self):
        async for event in self.iterator:
            if self.responses_api:
                event_type = getattr(event, "type", "unknown")
                if event_type in {"response.completed", "response.incomplete"}:
                    self.completed = True
                yield (
                    f"event: {event_type}\ndata: "
                    f"{event.model_dump_json(indent=None, by_alias=True)}\n\n"
                ).encode()
            else:
                chunk = event.encode() if isinstance(event, str) else event
                if chunk.strip() == b"data: [DONE]":
                    self.completed = True
                yield chunk

    async def aclose(self) -> None:
        if self.closed:
            return
        self.closed = True
        try:
            close = getattr(self.iterator, "aclose", None)
            if close is not None:
                await close()
        finally:
            if not self.completed and self.request_ids:
                # Explicit IDs registered at native generate() sites cover all
                # choices and Responses internal tool turns, even if a stream
                # is closed while its generator is suspended at a yield.
                await self.engine_client.abort(list(self.request_ids))


class NativeServingBackend:
    def __init__(self, app: Any) -> None:
        self.app = app
        self.instance = InferenceInstance("embedded-vllm", "http://embedded.invalid/v1")

    async def health(self) -> dict[str, bool]:
        await self.app.state.engine_client.check_health()
        return {self.instance.instance_id: True}

    @staticmethod
    def request_models():
        # Lazy imports keep workflow/control tests independent of GPU libraries.
        from vllm.entrypoints.openai.chat_completion.protocol import (
            ChatCompletionRequest,
        )
        from vllm.entrypoints.openai.responses.protocol import ResponsesRequest

        return ChatCompletionRequest, ResponsesRequest

    async def send(
        self,
        *,
        path: str,
        body: bytes,
        headers: Mapping[str, list[str]],
        raw_query: bytes,
    ) -> tuple[InferenceInstance, httpx.Response]:
        chat_model, responses_model = self.request_models()
        if path == "/v1/chat/completions":
            model = chat_model
            handler = self.app.state.openai_serving_chat
            method = "create_chat_completion"
        elif path == "/v1/responses":
            model = responses_model
            handler = self.app.state.openai_serving_responses
            method = "create_responses"
        else:
            raise ValueError(f"Unsupported embedded inference endpoint: {path}")
        envelope = httpx.Request(
            "POST", self.instance.base_url.removesuffix("/v1") + path
        )
        try:
            parsed = model.model_validate_json(body)
        except ValidationError:
            return self.instance, httpx.Response(
                422,
                json={
                    "error": {
                        "message": "Invalid inference request",
                        "type": "invalid_request_error",
                    }
                },
                request=envelope,
            )
        if handler is None:
            return self.instance, httpx.Response(
                501,
                json={
                    "error": {
                        "message": "Inference API unsupported",
                        "type": "invalid_request_error",
                    }
                },
                request=envelope,
            )
        request_ids: list[str] = []
        scope = {
            "type": "http",
            "http_version": "1.1",
            "method": "POST",
            "scheme": "http",
            "path": path,
            "raw_path": path.encode(),
            "root_path": "",
            "query_string": raw_query,
            "headers": [
                (key.encode("latin-1"), value.encode("latin-1"))
                for key, values in headers.items()
                for value in values
            ],
            "app": self.app,
            "state": {"flowpilot_engine_request_ids": request_ids},
        }
        received = False

        async def receive():
            nonlocal received
            if not received:
                received = True
                return {"type": "http.request", "body": body, "more_body": False}
            # The public endpoint owns disconnect monitoring and cancellation.
            return await asyncio.Future()

        request = Request(scope, receive=receive)
        request._body = body
        try:
            result = await getattr(handler, method)(parsed, request)
        except BaseException:
            if request_ids:
                await self.app.state.engine_client.abort(list(request_ids))
            raise
        if hasattr(result, "model_dump"):
            content = result.model_dump(mode="json", by_alias=True)
            error = getattr(result, "error", None)
            status = error.code if error is not None else 200
            return self.instance, httpx.Response(status, json=content, request=envelope)
        args = getattr(self.app.state, "args", None)
        keep_alive = getattr(args, "sse_keep_alive_interval", 0)
        if path == "/v1/chat/completions" and keep_alive:
            from vllm.entrypoints.openai.sse_keep_alive import with_sse_keep_alive

            result = with_sse_keep_alive(result, float(keep_alive))
        stream = NativeByteStream(
            result,
            responses_api=path == "/v1/responses",
            engine_client=self.app.state.engine_client,
            request_ids=request_ids,
        )
        return self.instance, httpx.Response(
            200,
            stream=stream,
            headers={"content-type": "text/event-stream"},
            request=envelope,
        )
