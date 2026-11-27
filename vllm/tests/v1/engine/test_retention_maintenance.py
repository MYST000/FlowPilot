# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Retention maintenance in the real EngineCore hooks, without a GPU."""

import queue
from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest

from vllm.v1.engine.core import EngineCore, EngineCoreProc

pytestmark = pytest.mark.cpu_test


def idle_core(control=None, retention=None):
    return SimpleNamespace(
        scheduler=SimpleNamespace(kv_control=control, flowpilot_retention=retention),
        has_work=Mock(return_value=False),
        is_running=Mock(side_effect=[True, False]),
        process_input_queue_block=True,
        input_queue=Mock(
            empty=Mock(return_value=True), get=Mock(side_effect=queue.Empty)
        ),
        aborts_queue=queue.Queue(),
        _notify_idle_state_callbacks=Mock(),
        _handle_client_request=Mock(),
        step_fn=Mock(),
    )


def test_post_step_observes_native_completion_before_retention_maintenance():
    operation = {"native": "ACCEPTED", "retention": "ACCEPTED"}
    events = []

    def complete():
        events.append("native")
        operation["native"] = "APPLIED"

    def maintain():
        events.append("retention")
        operation["retention"] = operation["native"]

    core = idle_core(
        SimpleNamespace(poll=complete), SimpleNamespace(maintenance=maintain)
    )
    core.check_for_draft_tokens = False
    EngineCore.post_step(core, model_executed=True)
    assert events == ["native", "retention"]
    assert operation["retention"] == "APPLIED"


@pytest.mark.parametrize(
    "native_timeout,retention_timeout,expected",
    [
        (3600.0, 0.25, 0.25),
        (0.1, 0.25, 0.1),
        (None, 0.25, 0.25),
        (0.25, None, 0.25),
        (None, None, None),
    ],
)
def test_idle_core_uses_earliest_deadline_and_maintains_after_timeout(
    native_timeout, retention_timeout, expected
):
    events = []
    control = SimpleNamespace(
        poll=lambda: events.append("native"),
        next_timeout=lambda: native_timeout,
    )
    retention = SimpleNamespace(
        maintenance=lambda: events.append("retention"),
        next_timeout=lambda: retention_timeout,
    )
    core = idle_core(control, retention)

    def get(**kwargs):
        events.append("wait")
        raise queue.Empty

    core.input_queue.get.side_effect = get
    EngineCoreProc._process_input_queue(core)
    core.input_queue.get.assert_called_once_with(block=True, timeout=expected)
    assert events == ["native", "retention", "wait", "native", "retention"]
    core._handle_client_request.assert_not_called()
    core.step_fn.assert_not_called()


def test_idle_retry_runs_without_new_input_and_stops_periodic_wakeups():
    clock = [0.0]
    pending = [True]
    retries = []

    def maintain():
        if pending[0] and clock[0] >= 0.25:
            retries.append(clock[0])
            pending[0] = False

    retention = SimpleNamespace(
        maintenance=maintain,
        next_timeout=lambda: max(0.0, 0.25 - clock[0]) if pending[0] else None,
    )
    control = SimpleNamespace(poll=Mock(), next_timeout=lambda: 30.0)
    core = idle_core(control, retention)
    core.is_running.side_effect = [True, True, False]

    def get(*, block, timeout):
        clock[0] += timeout
        raise queue.Empty

    core.input_queue.get.side_effect = get
    EngineCoreProc._process_input_queue(core)
    assert retries == [0.25]
    assert core.input_queue.get.call_args_list == [
        call(block=True, timeout=0.25),
        call(block=True, timeout=30.0),
    ]
    core._handle_client_request.assert_not_called()
    core.step_fn.assert_not_called()


def test_idle_core_detects_runtime_created_by_utility_request():
    control = SimpleNamespace(poll=Mock(), next_timeout=lambda: 30.0)
    retention = SimpleNamespace(maintenance=Mock(), next_timeout=lambda: 0.25)
    core = idle_core(control)
    core.is_running.side_effect = [True, True, False]
    core.input_queue.get.side_effect = [("utility", {}), queue.Empty]

    def attach(*args):
        core.scheduler.flowpilot_retention = retention

    core._handle_client_request.side_effect = attach
    EngineCoreProc._process_input_queue(core)
    assert core.input_queue.get.call_args_list == [
        call(block=True, timeout=30.0),
        call(block=True, timeout=0.25),
    ]
    assert retention.maintenance.call_count == 2


def test_idle_retention_can_run_without_native_control():
    retention = SimpleNamespace(maintenance=Mock(), next_timeout=lambda: 0.25)
    core = idle_core(retention=retention)
    EngineCoreProc._process_input_queue(core)
    core.input_queue.get.assert_called_once_with(block=True, timeout=0.25)
    assert retention.maintenance.call_count == 2


def test_disabled_retention_preserves_native_deadline():
    control = SimpleNamespace(poll=Mock(), next_timeout=lambda: 0.5)
    core = idle_core(control)
    EngineCoreProc._process_input_queue(core)
    core.input_queue.get.assert_called_once_with(block=True, timeout=0.5)
    assert control.poll.call_count == 2


def test_without_kv_control_idle_wait_has_no_deadline():
    core = idle_core()
    EngineCoreProc._process_input_queue(core)
    core.input_queue.get.assert_called_once_with(block=True, timeout=None)


def test_nonblocking_input_does_not_read_maintenance_deadlines():
    control = SimpleNamespace(poll=Mock(), next_timeout=Mock())
    retention = SimpleNamespace(maintenance=Mock(), next_timeout=Mock())
    core = idle_core(control, retention)
    core.process_input_queue_block = False
    EngineCoreProc._process_input_queue(core)
    core.input_queue.get.assert_called_once_with(block=False, timeout=None)
    control.next_timeout.assert_not_called()
    retention.next_timeout.assert_not_called()
