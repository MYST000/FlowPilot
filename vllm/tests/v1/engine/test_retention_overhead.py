# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Avoid repeated native maintenance and unchanged-receipt serialization."""

from unittest.mock import Mock

import pytest

from tests.v1.engine.test_kv_control_manager import (
    _blocked,
    _finish_store_jobs,
    _pending_pressure_offload,
    _pressure_runtime,
    complete_jobs,
    finish,
)
from tests.v1.engine.test_kv_control_manager import control as control
from vllm.v1.core.kv_cache_utils import BlockHash
from vllm.v1.kv_control.errors import KVControlError
from vllm.v1.kv_control.protocol import ActionReceipt, ActionStatus, OperationQuery

pytestmark = pytest.mark.cpu_test


def operation_query(manager, record):
    return OperationQuery(
        owner_scope=record.binding.owner_scope,
        expected_engine_epoch=manager.identity.engine_epoch,
        operation_id=record.receipt["operation_id"],
    )


def test_pending_receipts_do_not_repeat_global_native_maintenance(control, monkeypatch):
    manager, clock = control
    runtime = _pressure_runtime(control, headroom_keep=False)
    for index in range(2):
        name = f"call-{index}"
        hashes = [BlockHash(f"{name}-{i}".encode()) for i in range(8)]
        descriptor, _ = finish(control, name, name, hashes=hashes)
        response = runtime.update(_blocked(descriptor, clock, 100.0))
        assert response["receipt"]["status"] == "ACCEPTED"
    assert len(manager.active_operations) == 2
    native_poll = Mock(wraps=manager.poll)
    monkeypatch.setattr(manager, "poll", native_poll)

    for _ in range(3):
        runtime.maintenance()

    native_poll.assert_not_called()
    assert all(r.receipt["status"] == "ACCEPTED" for r in runtime.records.values())


@pytest.mark.parametrize("run_maintenance", [True, False])
def test_operation_status_controls_native_maintenance(
    control, monkeypatch, run_maintenance
):
    manager, _ = control
    _, _, record = _pending_pressure_offload(control)
    native_poll = Mock(wraps=manager.poll)
    monkeypatch.setattr(manager, "poll", native_poll)
    query = operation_query(manager, record)

    if run_maintenance:
        receipt = manager.status(query)  # Public status keeps the refreshing default.
    else:
        receipt = manager.status(query, run_maintenance=False)

    assert native_poll.call_count == int(run_maintenance)
    assert receipt is manager.operations[query.operation_id].receipt


@pytest.mark.parametrize(
    "field,value,code",
    [
        ("expected_engine_epoch", "old-engine", "STALE_ENGINE_EPOCH"),
        ("owner_scope", "another-owner", "OWNER_MISMATCH"),
        ("operation_id", "expired-operation", "OPERATION_EXPIRED"),
    ],
)
def test_status_without_maintenance_still_validates_query(control, field, value, code):
    manager, _ = control
    _, _, record = _pending_pressure_offload(control)
    query = operation_query(manager, record).model_copy(update={field: value})

    with pytest.raises(KVControlError, match=code):
        manager.status(query, run_maintenance=False)


def test_unchanged_accepted_receipt_is_not_serialized_again(control, monkeypatch):
    _, clock = control
    runtime, _, record = _pending_pressure_offload(control)
    receipt = record.receipt

    def unexpected_dump(*args, **kwargs):
        pytest.fail("Unchanged ACCEPTED receipt must not be serialized each step")

    monkeypatch.setattr(ActionReceipt, "model_dump", unexpected_dump)
    for _ in range(3):
        clock[0] += 0.01
        runtime.maintenance()
        assert record.receipt is receipt


def test_native_completion_is_visible_without_another_native_poll(control, monkeypatch):
    manager, _ = control
    runtime, _, record = _pending_pressure_offload(control)
    complete_jobs(manager)
    manager.poll()
    native_poll = Mock(wraps=manager.poll)
    monkeypatch.setattr(manager, "poll", native_poll)

    runtime.maintenance()

    native_poll.assert_not_called()
    assert record.receipt["status"] == "APPLIED"
    native_receipt = manager.operations[record.receipt["operation_id"]].receipt
    assert (
        record.receipt["cpu_committed_bytes"] == native_receipt.cpu_committed_bytes > 0
    )
    assert runtime.next_timeout() is None


@pytest.mark.parametrize("partial", [False, True], ids=["failed", "partial"])
def test_repeated_maintenance_does_not_postpone_failed_retry(control, partial):
    manager, clock = control
    runtime, descriptor, record = _pending_pressure_offload(control)
    retry_at = record.retry_at
    version = descriptor.policy_version
    _finish_store_jobs(manager, partial=partial)
    runtime.maintenance()
    assert record.receipt["status"] == ("PARTIAL" if partial else "FAILED")
    native_receipt = manager.operations[record.receipt["operation_id"]].receipt
    assert record.receipt["error"] == native_receipt.error
    assert "worker copy failed" in record.receipt["error"]
    assert record.receipt["cpu_committed_bytes"] == native_receipt.cpu_committed_bytes
    assert (record.receipt["cpu_committed_bytes"] > 0) == partial

    for offset in (0.03, 0.02, 0.01):
        clock[0] = retry_at - offset
        runtime.maintenance()
        assert record.retry_at == retry_at
        assert descriptor.policy_version == version
        assert runtime.next_timeout() == pytest.approx(offset)

    clock[0] = retry_at + 0.01
    runtime.maintenance()
    assert descriptor.policy_version == version + 1
    assert record.receipt["status"] == "ACCEPTED"


def test_workflow_update_still_refreshes_native_completion(control, monkeypatch):
    manager, clock = control
    runtime, descriptor, record = _pending_pressure_offload(control)
    complete_jobs(manager)
    operation = manager.operations[record.receipt["operation_id"]]
    assert operation.receipt.status is ActionStatus.ACCEPTED
    native_poll = Mock(wraps=manager.poll)
    monkeypatch.setattr(manager, "poll", native_poll)

    response = runtime.update(_blocked(descriptor, clock, 100.0))

    assert native_poll.call_count > 0
    assert response["receipt"]["status"] == "APPLIED"
