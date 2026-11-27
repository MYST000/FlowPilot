"""Exact screening reuse with a self-contained, checksummed NPZ attachment."""

from __future__ import annotations

import base64
import hashlib
import io
import json
import math
import re
import zipfile
from typing import Any

from flowpilot.reuse.contracts import canonical_json

MAX_ARTIFACT_BYTES = 32 * 1024 * 1024


class RDKitScreenAdapter:
    adapter_id = "rdkit_screen_v1"
    adapter_version = "1"
    executor_kind = "openhands_local"

    def parse_tool_call(self, tool_name: str, arguments: dict[str, Any]):
        if tool_name != "screen_target":
            return None
        values = {
            k: v for k, v in arguments.items() if k not in {"summary", "security_risk"}
        }
        if set(values) - {"target", "fingerprint", "num_queries", "num_splits"}:
            return None
        values = {"num_queries": 5, "num_splits": 50, **values}
        if (
            not isinstance(values.get("target"), str)
            or not re.fullmatch(r"[A-Za-z0-9_-]+", values["target"])
            or values.get("fingerprint") not in {"rdk7", "ecfp4"}
            or type(values["num_queries"]) is not int
            or type(values["num_splits"]) is not int
            or values["num_queries"] != 5
            or values["num_splits"] != 50
        ):
            return None
        return values

    def canonicalize_arguments(self, parsed):
        return dict(parsed)

    def build_semantic_text(self, canonical):
        return None

    def validate_result(self, observation: Any, execution_receipt: Any = None) -> bool:
        try:
            if (
                not isinstance(observation, dict)
                or observation.get("kind") != "RDKitScreenObservation"
                or observation.get("is_error") is not False
                or set(observation) != {"kind", "content", "is_error", "artifact"}
            ):
                return False
            blocks = observation["content"]
            if len(blocks) != 1 or blocks[0]["type"] != "text":
                return False
            data = json.loads(blocks[0]["text"])
            artifact = observation["artifact"]
            if set(artifact) != {"sha256", "size_bytes", "base64"}:
                return False
            size = artifact["size_bytes"]
            if type(size) is not int or not 0 < size <= MAX_ARTIFACT_BYTES:
                return False
            if len(artifact["base64"]) > 4 * ((MAX_ARTIFACT_BYTES + 2) // 3):
                return False
            raw = base64.b64decode(artifact["base64"], validate=True)
            sha = hashlib.sha256(raw).hexdigest()
            if len(raw) != size or artifact["sha256"] != sha:
                return False
            with zipfile.ZipFile(io.BytesIO(raw)) as archive:
                members = archive.infolist()
                if len(members) != 4 or {m.filename for m in members} != {
                    "scores.npy",
                    "indices.npy",
                    "labels.npy",
                    "ids.npy",
                }:
                    return False
                if (
                    sum(m.file_size for m in members) > 512 * 1024 * 1024
                    or archive.testzip() is not None
                ):
                    return False
            if (
                data["artifact_scores"] != f"artifacts/{sha}.npz"
                or data["artifact_sha256"] != sha
                or data["similarity"] != "Dice"
                or data["num_queries"] != 5
                or data["num_splits"] != 50
                or data["original_algorithm_sample_matches"] != 50
                or type(data["sampled_comparisons"]) is not int
                or not 0 < data["sampled_comparisons"] <= 2000
                or data["protocol"] != "rdkit-screen-counts-v2"
                or data["test_candidate_occurrences_all_splits"]
                != 50 * data["test_candidates_per_split"]
            ):
                return False
            return (
                all(isinstance(data[k], str) and data[k] for k in ("target", "dataset"))
                and data["fingerprint"] in {"rdk7", "ecfp4"}
                and all(
                    type(data[k]) is int and data[k] > 0
                    for k in ("actives", "decoys", "test_candidates_per_split")
                )
                and len(data["first_split_top5"]) == 5
                and all(
                    isinstance(row["id"], str)
                    and type(row["similarity"]) in (float, int)
                    and math.isfinite(row["similarity"])
                    and 0 <= row["similarity"] <= 1
                    for row in data["first_split_top5"]
                )
            )
        except (
            KeyError,
            TypeError,
            ValueError,
            AttributeError,
            IndexError,
            zipfile.BadZipFile,
        ):
            return False

    def adapt_result(self, observation, output_budget=None):
        if (
            output_budget is not None
            and len(canonical_json(observation).encode()) > output_budget
        ):
            raise ValueError("budget_exceeded")
        return observation
