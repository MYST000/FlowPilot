# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Native Scheduler integration, including asynchronous KV resource admission."""

import pytest
from flowpilot.scheduling.admission import AdmissionConfig
from flowpilot.scheduling.cost import RequestWork

from tests.v1.kv_connector.unit.utils import create_model_runner_output
from vllm.v1.flowpilot.scheduling import NativeAdmissionPolicy
from vllm.v1.request import RequestStatus

from .utils import create_requests, create_scheduler, mock_kv

pytestmark = pytest.mark.cpu_test


def attach_policy(scheduler):
    clock = [100.0]
    scheduler.flowpilot_admission = NativeAdmissionPolicy(
        scheduler, AdmissionConfig(enabled=True), clock=lambda: clock[0]
    )
    return scheduler.flowpilot_admission, clock


@pytest.mark.parametrize("async_scheduling", [False, True])
def test_native_waiting_chooses_low_cost_without_mutating_priority(async_scheduling):
    scheduler = create_scheduler(max_num_seqs=1, async_scheduling=async_scheduling)
    policy, clock = attach_policy(scheduler)
    a, b = create_requests(2, req_ids=["expensive", "cheap"])
    costs = {"expensive": 10, "cheap": 0}
    policy._observe_work = lambda req, *_: RequestWork(
        cost_seconds=costs[req.request_id]
    )
    scheduler.add_request(a)
    clock[0] += 1
    scheduler.add_request(b)
    output = scheduler.schedule()
    assert [r.req_id for r in output.scheduled_new_reqs] == ["cheap"]
    assert [r.request_id for r in scheduler.waiting] == ["expensive"]
    assert a.priority == b.priority == 0
    assert policy.snapshot()["admitted_count"] == 1
    scheduler.finish_requests(
        [a.request_id, b.request_id], RequestStatus.FINISHED_ABORTED
    )
    assert policy.snapshot()["waiting"] == 0
    assert policy.snapshot()["admitted_active"] == 0
    assert policy.snapshot()["cancelled_wait_count"] == 1


def test_no_cost_sweep_when_native_running_slots_are_full(monkeypatch):
    scheduler = create_scheduler(max_num_seqs=1)
    policy, _ = attach_policy(scheduler)
    a, b = create_requests(2)
    scheduler.add_request(a)
    output = scheduler.schedule()
    scheduler.update_from_output(output, create_model_runner_output([a], token_id=1000))
    scheduler.add_request(b)
    monkeypatch.setattr(
        policy, "reorder_waiting", lambda: pytest.fail("no admission capacity")
    )
    output = scheduler.schedule()
    assert [r.request_id for r in scheduler.running] == [a.request_id]
    assert not output.scheduled_new_reqs


def test_async_kv_resource_acquisition_records_wait_before_load_completion():
    scheduler = create_scheduler(
        enable_prefix_caching=True,
        use_kv_connector=mock_kv(matched_tokens=32, is_async=True),
        block_size=16,
    )
    policy, clock = attach_policy(scheduler)
    (request,) = create_requests(1, num_tokens=64, block_size=16)
    scheduler.add_request(request)
    clock[0] += 0.25
    output = scheduler.schedule()
    assert request.status == RequestStatus.WAITING_FOR_REMOTE_KVS
    assert not output.scheduled_new_reqs
    assert policy.snapshot()["admitted_active"] == 1
    assert policy.snapshot()["running"] == 0
    assert policy.queue_wait_estimate().estimate_ms == pytest.approx(250)
    assert policy.queue_wait_estimate().sample_count == 1
    scheduler.update_from_output(
        output, create_model_runner_output([], finished_recving={request.request_id})
    )
    clock[0] += 5
    output = scheduler.schedule()
    assert request.status == RequestStatus.RUNNING
    assert len(output.scheduled_new_reqs) == 1
    assert policy.snapshot()["running"] == 1
    assert policy.queue_wait_estimate().estimate_ms == pytest.approx(250)
    assert policy.queue_wait_estimate().sample_count == 1
