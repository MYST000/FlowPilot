# FlowPilot

FlowPilot connects OpenHands agent workflows to a single vLLM instance. OpenHands runs tools and owns the conversation history. The vLLM API process handles workflow events and tool-result reuse. Its EngineCore ranks waiting requests and selects GPU retention, CPU offload, or release for each eligible KV prefix.

The [design document](design.md) describes request ordering, prefill and decode, tool readiness, and KV placement. Runtime components and regression tests are included alongside their source.

| Directory | Contents |
|---|---|
| [flowpilot](flowpilot/) | Workflow state, tool-result reuse, deferred context synchronization, admission and retention policies |
| [vllm](vllm/) | Modified vLLM source, native build inputs, scheduler, KV control and CPU offload connector |
| [openhands](openhands/) | OpenHands SDK integration, tools, workspace and agent-server packages |
| [predictor](predictor/) | Optional tool duration predictor and its runtime bridge |
| [configs](configs/) | Portable configurations for embedded serving |

## Check the serving configuration

Use Python 3.12. Run the following from the repository root in a fresh virtual environment.

```bash
python -m pip install -e './flowpilot[dev]'
python scripts/embedded_vllm.py --config configs/embedded-flowpilot.example.json --check
python scripts/embedded_vllm.py --config configs/embedded-retention.example.json --check
python -m pytest -q flowpilot/tests/test_embedded_frontend.py flowpilot/tests/test_native_admission.py flowpilot/tests/test_embedded_retention.py
```

The first example enables native waiting-queue ordering. Until a compatible cost model is supplied, a selection round uses FIFO if any eligible request lacks a startup cost. The second example enables pressure-based KV retention with predictor and tool-result reuse disabled.

## Start an inference server

Install the [included vLLM source](vllm/) on the inference host with the toolchain for the selected accelerator. For a Linux CUDA source build, the native project requires a compatible C++/CUDA and Rust toolchain and its declared build dependencies. The version override identifies the packaged source when building outside the upstream vLLM Git history.

```bash
VLLM_VERSION_OVERRIDE=0.29.0 python -m pip install ./vllm
```

Set `FLOWPILOT_INGRESS_API_KEY` to a private control credential, and `MODEL_PATH` to a model supported by this vLLM build. The following example serves a single data-parallel instance with prefix caching and the CPU KV connector. Set tensor parallelism, CPU capacity and model-specific tool parsing options for your hardware and model.

```bash
python scripts/embedded_vllm.py --config configs/embedded-retention.example.json -- \
  "$MODEL_PATH" --host 127.0.0.1 --port 8000 \
  --scheduling-policy fcfs --enable-prefix-caching --enable-chunked-prefill \
  --mamba-cache-mode align --max-num-seqs 16 \
  --kv-transfer-config '{"kv_connector":"OffloadingConnector","kv_role":"kv_both","kv_connector_extra_config":{"spec_name":"CPUOffloadingSpec","cpu_bytes_to_use":4294967296,"store_threshold":0,"offload_prompt_only":false}}'
```

On the agent host, install the local SDK with `python -m pip install ./openhands/openhands-sdk`. Point the SDK's `FlowPilotConfig.gateway_url` at the inference server and provide the corresponding control credential. The same server exposes the OpenAI-compatible API and `/flowpilot/v1/scheduling/state`. SDK configuration and tool registration are documented in the [agent integration](openhands/openhands-sdk/openhands/sdk/flowpilot.py).

Tool reuse is opt-in. Supply a tool registry in `flowpilot.workflow.web_tool_registry` and enable reuse in the SDK and server. For the optional duration predictor, make the `predictor/` directory importable on the serving host, install its [dependencies](predictor/scripts/requirements-predictor.txt), and supply your own compatible artifact, prepared-data manifest and runtime configuration. The paths in the [predictor configuration](predictor/configs/predictor/runtime.json) are relative to the predictor project directory unless absolute paths are supplied.

## Upstream components

The [OpenHands license](openhands/LICENSE) and [vLLM license](vllm/LICENSE) accompany the respective sources. The integration uses the OpenHands SDK 1.31.1 source line and the vLLM 0.29.0 native interface. The two packages are maintained in separate directories so client and inference environments can be installed independently.
