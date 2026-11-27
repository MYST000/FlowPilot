FlowPilot inside vLLM
====================

The native vLLM API server hosts workflow control routes, Tool reuse, predictor
callbacks and DCS. The EngineCore owns the only inference admission queue,
W-K ordering, queue-wait samples and retention decisions. Real Tools and the
authoritative conversation history remain in OpenHands.

For the integrated architecture, see `the design document <../design.md>`_.

Installation and startup
------------------------

Use the patched vLLM source in this repository with a compatible native build.
Install the FlowPilot package in the same Python environment (including spawned
engine processes). Install the predictor package/dependencies in that environment
when enabling the optional local predictor. No FlowPilot gateway process runs.

From the repository root, the configuration can be checked without loading
vLLM, opening a network connection or starting services::

    PYTHONPATH=flowpilot python scripts/embedded_vllm.py \
      --config configs/embedded-flowpilot.example.json --check

The example enables engine W-K ordering. It has no calibration, so it explicitly
uses whole-sweep FIFO until a compatible ``admission.cost_model`` is supplied.
Reuse, DCS and retention are disabled in this minimal configuration.

Set ``FLOWPILOT_INGRESS_API_KEY`` to the existing workflow control credential.
Then launch using the same Python environment and your normal native model flags::

    python scripts/embedded_vllm.py --config /path/to/embedded.json -- \
      /path/to/model --host 127.0.0.1 --port 18861 \
      --scheduling-policy fcfs --enable-prefix-caching

The launcher forwards arguments to ``vllm serve`` and merges no hidden settings.
Its JSON file is the full native ``additional_config`` object: retain existing
``kv_control`` and any other native entries in that file. ``--check`` validates
policy structure only; it does not prove that models, credentials, libraries or
GPU resources are available.

Point OpenHands ``FlowPilotConfig.gateway_url`` at this vLLM address. Both
``/v1/chat/completions`` and ``/v1/responses`` accept the existing FlowPilot
headers. Requests without FlowPilot headers follow the original native serving
path. The same address serves ``/flowpilot/v1/...`` controls. When native vLLM
API authentication is configured, its normal API credential is required as well.

Migrating configuration
-----------------------

``additional_config.flowpilot`` accepts:

* ``enabled``: opt in to embedded operation.
* ``admission``: current AdmissionConfig fields and cost model. Native capacity
  uses vLLM sequence/token/KV budgets; legacy limit/heartbeat settings are not
  external credits in this mode. Legacy adaptive credits are explicitly rejected.
* ``retention``: existing RetentionConfig. Enabling it requires native
  ``kv_control.enabled`` and its supported CPU offload connector/layout.
* ``workflow``: Settings fields for reuse, DCS, forecast, identity, storage and
  tracing. Server/transport/routing/admission/retention fields are rejected here.
  Registry JSON must be supplied as ``web_tool_registry`` objects.
* ``predictor_config_path``: optional local FrameworkPredictor configuration.

Move existing reuse policy/model paths and Tool registry entries into
``workflow``. To enable DCS, keep reuse enabled and provide the existing durable
WAL and ``FLOWPILOT_DCS_ENCRYPTION_KEY``. No new key is generated at startup.
All paths and predictor artifacts must be available on the vLLM host.

The first implementation requires one API server and one data-parallel engine.
The existing KV control layout restrictions still apply, including no speculative
decoding, PP/DCP/PCP=1 and aligned Mamba state. TP is supported by the existing KV
control implementation. Multiple API workers must not duplicate workflow state.

Runtime ownership
-----------------

``flowpilot.embedded.frontend.WorkflowRuntime`` owns the original frontier,
resolution, reuse and DCS state machines. Its mounted app contains control
routes only. Native inference is a direct call to the existing Chat/Responses
Serving methods; the httpx response object is only an internal compatibility
envelope. A transport that rejects network calls detects accidental proxying.

``vllm.v1.flowpilot.scheduling.NativeAdmissionPolicy`` orders never-admitted
requests in native waiting containers. It leaves running priorities, resumed
requests and native resource constraints intact. Q_hat is sampled once at the
first successful resource allocation, including allocation before asynchronous
KV loading. Cancellation is reported separately.

``EngineRetentionController`` collects workflow facts and sends them through
EngineCore utility IPC. ``EngineRetentionRuntime`` selects the initial placement
using local Q_hat and actual KV observations, then may revise KEEP under GPU
pressure. If Tool matching or a required prediction is pending when the
descriptor resolves, the collector sends one early notification. The engine
applies a native KEEP preference (``awaiting_tool_inputs``) and excludes the
prefix from pressure sweeps during collection. When the Tool facts arrive,
the engine samples current residency, pressure and queue wait. Under pressure,
a resident GPU prefix with an evaluable eviction loss competes with the other
eligible KEEPs in the same sweep (``gpu_pressure_ranked``). Lower recovery loss
per block per remaining second is reclaimed first. Each sweep stops when the
selected prefixes cover the deficit to the pressure exit threshold or eligible
candidates run out. The sweep may run immediately
or at the next rebalance deadline, including while the engine is idle. A READY
line with calibrated loss is ranked by its remaining queue wait. Without a
usable cost estimate the existing pressure fallback applies. Legacy GPU and CPU
residency prices are accepted in old profiles but do not enter any score.
KVControlManager owns references, copies and receipts. EngineCore
tracks unfinished operations after each step and while idle, using the existing
refresh interval for status checks and OFFLOAD retries. SOURCE_LOST stops retries;
expired operations stop tracking with an explicit maintenance error. Completed
operations add no periodic wakeup. Terminal DROP supersedes the old action.
Maintenance reads receipts after the native control poll, without polling all
native operations again per receipt. Unchanged ACCEPTED receipts are not
serialized again; steady-state receipt tracking is linear in pending operations.
Actual restore/recompute remains native inference behavior.

The engine's KV identity excludes only the new ``flowpilot`` policy subtree.
This prevents the calibration's expected identity from hashing itself; native
model/layout settings remain part of the identity. Existing calibration still
requires an exact compatible identity and representative load measurements.

Verification
------------

CPU contract and regression tests include::

    python -m pytest -q flowpilot/tests/test_embedded_config.py \
      flowpilot/tests/test_embedded_frontend.py \
      flowpilot/tests/test_native_admission.py \
      flowpilot/tests/test_embedded_retention.py

Run these with the repository FlowPilot package installed or ``PYTHONPATH=flowpilot``.
The native scheduler integration suite is
``vllm/tests/v1/core/test_flowpilot_scheduler.py`` and requires the full matching
vLLM test environment. Tests using finite Serving/KV doubles verify contracts,
not GPU execution, throughput or actual CPU-to-GPU restoration.

Inspect ``/flowpilot/v1/scheduling/state`` for engine ordering, queue wait,
retention ownership and unknown-cost reasons. Before production use, verify
real OpenHands Tool execution, streamed cancellation, DCS restart recovery and
CPU-only prefix restoration with the deployed model and connector.
