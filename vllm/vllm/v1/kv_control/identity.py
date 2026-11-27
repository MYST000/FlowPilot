"""Inference configuration identity, excluding FlowPilot's policy metadata."""

import copy
from typing import Any


def inference_config_hash(config: Any) -> str:
    # Including a calibration's expected identity in the identity itself creates
    # a circular hash. Workflow configuration cannot change tensor/KV semantics.
    extra = config.additional_config
    if not isinstance(extra, dict) or "flowpilot" not in extra:
        return config.compute_hash()
    inference = copy.copy(config)
    inference.additional_config = {
        key: value for key, value in extra.items() if key != "flowpilot"
    }
    return inference.compute_hash()
