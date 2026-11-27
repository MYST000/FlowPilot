"""Configuration for FlowPilot hosted by one native vLLM server."""

from __future__ import annotations

import os
from dataclasses import fields
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, model_validator

from flowpilot.config import InferenceInstance, Settings
from flowpilot.protocol import ToolRegistryEntry
from flowpilot.scheduling.admission import AdmissionConfig
from flowpilot.scheduling.retention_policy import RetentionConfig


class EmbeddedFlowPilotConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    enabled: bool = False
    admission: AdmissionConfig = AdmissionConfig()
    retention: RetentionConfig = RetentionConfig()
    workflow: dict[str, Any] = Field(default_factory=dict)
    predictor_config_path: str | None = None

    @model_validator(mode="after")
    def validate_workflow(self) -> EmbeddedFlowPilotConfig:
        # Transport belongs to vLLM; accepting these legacy settings would
        # misleadingly suggest a second server or external admission limit.
        transport = {
            "instances",
            "host",
            "port",
            "workers",
            "routing_policy",
            "http_max_connections",
            "upstream_control_api_key",
            "admission",
            "retention",
        }
        unknown = self.workflow.keys() - {f.name for f in fields(Settings)}
        invalid = self.workflow.keys() & transport
        if unknown or invalid:
            raise ValueError(
                "Unsupported embedded workflow settings: "
                + ", ".join(sorted(unknown | invalid))
            )
        if self.enabled and self.admission.adaptive.enabled:
            raise ValueError(
                "Embedded FlowPilot uses native engine capacity; disable legacy "
                "admission.adaptive credits"
            )
        return self


def embedded_config_from_vllm(vllm_config: Any) -> EmbeddedFlowPilotConfig:
    extra = vllm_config.additional_config or {}
    return EmbeddedFlowPilotConfig.model_validate(extra.get("flowpilot", {}))


def settings_from_vllm(vllm_config: Any) -> Settings:
    config = embedded_config_from_vllm(vllm_config)
    values = dict(config.workflow)
    values.setdefault("trace_path", "data/flowpilot/trace.jsonl")
    values.setdefault("ingress_api_key", os.getenv("FLOWPILOT_INGRESS_API_KEY"))
    values.setdefault("dcs_encryption_key", os.getenv("FLOWPILOT_DCS_ENCRYPTION_KEY"))
    for name in ("trace_path", "reuse_cache_path", "dcs_wal_path", "shared_state_path"):
        if values.get(name) is not None:
            values[name] = Path(values[name])
    if "web_tool_registry" in values:
        values["web_tool_registry"] = tuple(
            ToolRegistryEntry.model_validate(row) for row in values["web_tool_registry"]
        )
    return Settings(
        **values,
        # Used only for existing correlation/envelope code, never for I/O.
        instances=(InferenceInstance("embedded-vllm", "http://embedded.invalid/v1"),),
        admission=config.admission.model_copy(update={"enabled": False}),
        retention=config.retention,
    )


def validate_embedded_server(vllm_config: Any, args: Any) -> None:
    config = embedded_config_from_vllm(vllm_config)
    if not config.enabled:
        return
    if getattr(args, "api_server_count", 1) not in (None, 1):
        raise ValueError("Embedded FlowPilot requires one API server state owner")
    parallel = vllm_config.parallel_config
    if parallel.data_parallel_size != 1:
        raise ValueError("Embedded FlowPilot requires one data parallel engine")
    if config.retention.enabled:
        kv = (vllm_config.additional_config or {}).get("kv_control", {})
        if not kv.get("enabled", False):
            raise ValueError("Embedded retention requires kv_control.enabled")
    if config.admission.enabled and vllm_config.scheduler_config.policy != "fcfs":
        raise ValueError("Embedded W-K requires native scheduling_policy=fcfs")
