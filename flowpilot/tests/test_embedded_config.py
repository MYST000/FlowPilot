from types import SimpleNamespace

import pytest

from flowpilot.embedded_config import (
    EmbeddedFlowPilotConfig,
    settings_from_vllm,
    validate_embedded_server,
)


def config(**kwargs):
    return SimpleNamespace(
        additional_config={"flowpilot": {"enabled": True, **kwargs}},
        parallel_config=SimpleNamespace(data_parallel_size=1),
        scheduler_config=SimpleNamespace(policy="fcfs"),
    )


def test_workflow_settings_never_enable_external_queue(monkeypatch):
    monkeypatch.setenv("FLOWPILOT_INGRESS_API_KEY", "test-key")
    value = config(admission={"enabled": True, "policy": "wait_cost"})
    settings = settings_from_vllm(value)
    assert settings.admission.enabled is False
    assert value.additional_config["flowpilot"]["admission"]["enabled"] is True
    assert settings.ingress_api_key == "test-key"
    assert settings.instances[0].instance_id == "embedded-vllm"


def test_disabled_prediction_is_not_enabled_by_legacy_environment(monkeypatch):
    monkeypatch.setenv("FLOWPILOT_INGRESS_API_KEY", "test-key")
    monkeypatch.setenv("FLOWPILOT_FORECAST_ENABLED", "true")
    monkeypatch.setenv("FLOWPILOT_SYNTHETIC_TOOL_DURATION_ENABLED", "true")
    value = config(
        workflow={
            "forecast_enabled": False,
            "synthetic_tool_duration_enabled": False,
        }
    )
    settings = settings_from_vllm(value)
    assert EmbeddedFlowPilotConfig.model_validate(
        value.additional_config["flowpilot"]
    ).predictor_config_path is None
    assert settings.forecast_enabled is False
    assert settings.synthetic_tool_duration_enabled is False


@pytest.mark.parametrize("field", ["instances", "workers", "admission", "port", "typo"])
def test_reject_legacy_transport_and_unknown_workflow_fields(field):
    with pytest.raises(ValueError, match="Unsupported embedded"):
        EmbeddedFlowPilotConfig(workflow={field: 1})


def test_multi_api_or_engine_cannot_fork_authoritative_state():
    value = config()
    with pytest.raises(ValueError, match="one API server"):
        validate_embedded_server(value, SimpleNamespace(api_server_count=2))
    value.parallel_config.data_parallel_size = 2
    with pytest.raises(ValueError, match="one data parallel"):
        validate_embedded_server(value, SimpleNamespace())


def test_retention_requires_real_kv_backend():
    value = config(retention={"enabled": True})
    with pytest.raises(ValueError, match="kv_control.enabled"):
        validate_embedded_server(value, SimpleNamespace())
    value.additional_config["kv_control"] = {"enabled": True}
    validate_embedded_server(value, SimpleNamespace())


def test_priority_preemption_cannot_be_changed_by_wait_cost():
    value = config(admission={"enabled": True})
    value.scheduler_config.policy = "priority"
    with pytest.raises(ValueError, match="fcfs"):
        validate_embedded_server(value, SimpleNamespace())


def test_disabled_mode_has_no_new_server_constraint():
    value = config()
    value.additional_config["flowpilot"]["enabled"] = False
    validate_embedded_server(value, SimpleNamespace(api_server_count=4))
