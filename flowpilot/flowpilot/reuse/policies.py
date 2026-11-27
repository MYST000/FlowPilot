"""Per-family benchmark policy; identity and backend scope remain hard keys."""

from flowpilot.protocol import ToolRegistryEntry


def benchmark_policy(entry: ToolRegistryEntry) -> ToolRegistryEntry:
    if entry.canonical_tool_family == "twowiki_read_document":
        return ToolRegistryEntry.model_validate(
            {
                **entry.model_dump(),
                "default_ttl_seconds": 300,
                "max_ttl_seconds": 300,
                "scope_max_ttl_seconds": 300,
                "max_observation_age_seconds": 300,
                "semantic_reuse_enabled": False,
            }
        )
    if entry.canonical_tool_family not in {"hotpot_search", "twowiki_search"}:
        return entry
    twowiki = entry.canonical_tool_family == "twowiki_search"
    values = entry.model_dump()
    values.update(
        semantic_history_method="hybrid",
        semantic_inflight_method="nli",
        semantic_recall_threshold=0.85,
        semantic_history_threshold=0.99,
        semantic_inflight_threshold=0.95,
        semantic_verify_top_k=3,
        semantic_timeout_ms=250 if twowiki else 400,
        semantic_history_timeout_ms=250 if twowiki else 400,
        semantic_inflight_timeout_ms=200 if twowiki else 250,
        semantic_benefit_gate=twowiki,
        semantic_local_ms_prior=550 if twowiki else 4860,
        semantic_hit_prior=0.12 if twowiki else 0.48,
        semantic_history_cost_ms=120 if twowiki else 165,
        semantic_inflight_cost_ms=153 if twowiki else 134,
        default_ttl_seconds=300,
        max_ttl_seconds=300,
        scope_max_ttl_seconds=300,
        max_observation_age_seconds=300 if twowiki else None,
    )
    if entry.adapter_id == "twowiki_search_fetch_v1":
        values["semantic_local_ms_prior"] = 2289.580212
    return ToolRegistryEntry.model_validate(values)
