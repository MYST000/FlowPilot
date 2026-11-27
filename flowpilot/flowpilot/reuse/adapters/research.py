"""Exact reuse adapters for versioned SQL, paper, and BFCL tool observations."""

from __future__ import annotations

import json
from typing import Any

from flowpilot.reuse.contracts import canonical_json

SPECS = {
    "read_paper": ({"paper_id": str}, {}),
    "get_schema": ({"db_id": str}, {}),
    "execute_sql": ({"db_id": str, "sql": str}, {"max_rows": 50}),
    "search_paper": ({"paper_id": str, "query": str}, {"top_k": 5}),
    "read_paragraph": ({"paper_id": str, "paragraph_id": int}, {}),
    "search_engine_query": ({"keywords": str}, {"max_results": 10, "region": "wt-wt"}),
    "fetch_url_content": ({"url": str}, {"mode": "raw"}),
}


class ResearchAdapter:
    adapter_version = "1"
    executor_kind = "openhands_local"

    def __init__(self, name: str):
        self.tool_name = name
        self.adapter_id = f"research_{name}_v1"

    def parse_tool_call(self, tool_name: str, arguments: dict[str, Any]):
        if tool_name != self.tool_name:
            return None
        required, defaults = SPECS[tool_name]
        values = {
            key: value
            for key, value in arguments.items()
            if key not in {"summary", "security_risk"}
        }
        if set(values) - (required.keys() | defaults.keys()):
            return None
        values = {**defaults, **values}
        types = {**required, **{key: type(value) for key, value in defaults.items()}}
        if any(
            type(values.get(key)) is not expected for key, expected in types.items()
        ):
            return None
        if any(not value for key, value in values.items() if types[key] is str):
            return None
        for key, maximum in (("max_rows", 200), ("top_k", 20), ("max_results", 20)):
            if key in values and not 1 <= values[key] <= maximum:
                return None
        if "paragraph_id" in values and values["paragraph_id"] < 0:
            return None
        if "mode" in values and values["mode"] not in {"raw", "markdown", "truncate"}:
            return None
        return values

    def canonicalize_arguments(self, parsed):
        # Preserve SQL and URL bytes: normalization could change semantics.
        return dict(parsed)

    def build_semantic_text(self, canonical):
        return None

    def validate_result(self, observation: Any, execution_receipt: Any = None):
        if (
            not isinstance(observation, dict)
            or observation.get("kind") != "ResearchObservation"
            or observation.get("is_error") is not False
            or set(observation) - {"kind", "content", "is_error"}
        ):
            return False
        blocks = observation.get("content")
        if not isinstance(blocks, list) or len(blocks) != 1:
            return False
        if not isinstance(blocks[0], dict) or blocks[0].get("type") != "text":
            return False
        try:
            data = json.loads(blocks[0]["text"])
        except (ValueError, TypeError, KeyError):
            return False
        name = self.tool_name
        if name == "read_paper":
            return (
                self._strings(data, "paper_id", "title", "abstract")
                and isinstance(data.get("paragraphs"), list)
                and type(data.get("truncated")) is bool
                and all(
                    self._strings(row, "text", "section_name")
                    and type(row.get("paragraph_id")) is int
                    for row in data["paragraphs"]
                )
            )
        if name == "get_schema":
            return self._strings(data, "db_id", "schema")
        if name == "execute_sql":
            return (
                self._strings(data, "db_id")
                and isinstance(data.get("columns"), list)
                and isinstance(data.get("rows"), list)
                and type(data.get("truncated")) is bool
            )
        if name in {"search_paper", "search_engine_query"}:
            if not isinstance(data, list):
                return False
            return all(
                self._paragraph(row)
                if name == "search_paper"
                else self._strings(row, "title", "url", "snippet")
                for row in data
            )
        if name == "read_paragraph":
            return self._paragraph(data)
        return (
            self._strings(data, "url", "content")
            and type(data.get("truncated")) is bool
        )

    @staticmethod
    def _strings(data, *fields):
        return isinstance(data, dict) and all(
            isinstance(data.get(key), str) for key in fields
        )

    def _paragraph(self, data):
        return (
            self._strings(data, "paper_id", "text", "section_name")
            and type(data.get("paragraph_id")) is int
            and data["paragraph_id"] >= 0
        )

    def adapt_result(self, observation, output_budget=None):
        if (
            output_budget is not None
            and len(canonical_json(observation).encode()) > output_budget
        ):
            raise ValueError("budget_exceeded")
        return observation


RESEARCH_ADAPTERS = {
    adapter.adapter_id: adapter for adapter in (ResearchAdapter(name) for name in SPECS)
}
