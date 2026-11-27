"""Launch native vLLM with an additional-config JSON; no gateway process."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        required=True,
        help="JSON containing additional_config (flowpilot and optional kv_control)",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Validate policy configuration without loading vLLM or starting services",
    )
    parser.add_argument(
        "vllm_args",
        nargs=argparse.REMAINDER,
        help="After --, supply the model and native vllm serve arguments",
    )
    args = parser.parse_args()
    from flowpilot.embedded_config import EmbeddedFlowPilotConfig

    extra = json.loads(args.config.read_text())
    config = EmbeddedFlowPilotConfig.model_validate(extra.get("flowpilot", {}))
    if not config.enabled:
        parser.error("flowpilot.enabled must be true for this launcher")
    if config.retention.enabled and not extra.get("kv_control", {}).get("enabled"):
        parser.error("retention requires kv_control.enabled")
    if args.check:
        print(
            json.dumps(
                {
                    "configuration_valid": True,
                    "services_started": False,
                    "queue_owner": "engine_core",
                    "policy": config.admission.policy
                    if config.admission.enabled
                    else "native",
                    "cost_calibration_present": config.admission.cost_model is not None,
                    "retention": config.retention.enabled,
                    "reuse": config.workflow.get("reuse_enabled", False),
                    "dcs": config.workflow.get("dcs_enabled", False),
                    "predictor_configured": config.predictor_config_path is not None,
                    "forecast": config.workflow.get("forecast_enabled", False),
                    "synthetic_tool_duration": config.workflow.get(
                        "synthetic_tool_duration_enabled", False
                    ),
                },
                indent=2,
            )
        )
        return
    native_args = args.vllm_args
    if native_args and native_args[0] == "--":
        native_args = native_args[1:]
    if not native_args:
        parser.error("supply model and vLLM arguments after --")
    if any(arg.split("=", 1)[0] == "--additional-config" for arg in native_args):
        parser.error("merge all additional_config entries in --config")
    from vllm.entrypoints.cli.main import main as serve

    sys.argv = ["vllm", "serve", *native_args, "--additional-config", json.dumps(extra)]
    serve()


if __name__ == "__main__":
    main()
