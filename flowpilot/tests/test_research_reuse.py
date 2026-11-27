import json

import pytest
from reuse_support import execution, request, service

from flowpilot.protocol import ReuseScope, ToolRegistryEntry
from flowpilot.reuse.contracts import ReuseConflict, digest
from flowpilot.reuse.controller import WebReuseController

CASES = [
    (
        "get_schema",
        {"db_id": "a"},
        {"db_id": "a", "schema": "CREATE TABLE t(x)"},
        {"db_id": "b"},
    ),
    (
        "execute_sql",
        {"db_id": "a", "sql": "SELECT 1"},
        {"db_id": "a", "columns": ["1"], "rows": [[1]], "truncated": False},
        {"db_id": "b", "sql": "SELECT 1"},
    ),
    (
        "search_paper",
        {"paper_id": "a", "query": "knowledge"},
        [
            {
                "paper_id": "a",
                "paragraph_id": 0,
                "section_name": "Intro",
                "text": "Evidence",
            }
        ],
        {"paper_id": "b", "query": "knowledge"},
    ),
    (
        "read_paragraph",
        {"paper_id": "a", "paragraph_id": 0},
        {
            "paper_id": "a",
            "paragraph_id": 0,
            "section_name": "Intro",
            "text": "Evidence",
        },
        {"paper_id": "b", "paragraph_id": 0},
    ),
    (
        "search_engine_query",
        {"keywords": "tea"},
        [
            {
                "title": "Tea",
                "url": "https://en.wikipedia.org/wiki/Tea",
                "snippet": "Tea.",
            }
        ],
        {"keywords": "coffee"},
    ),
    (
        "fetch_url_content",
        {"url": "https://example.com/a"},
        {"url": "https://example.com/a", "content": "Evidence", "truncated": False},
        {"url": "https://example.com/b"},
    ),
]


CASES.append(
    (
        "read_paper",
        {"paper_id": "a"},
        {
            "paper_id": "a",
            "title": "Paper",
            "abstract": "Abstract",
            "truncated": False,
            "paragraphs": [
                {"paragraph_id": 0, "section_name": "Intro", "text": "Evidence"}
            ],
        },
        {"paper_id": "b"},
    )
)


def entry(name, revision):
    return ToolRegistryEntry(
        tool_name=name,
        canonical_tool_family="research_" + name,
        tool_version="1",
        adapter_id=f"research_{name}_v1",
        input_schema_digest=digest(name),
        result_schema_version="research-observation-v1",
        policy_digest=digest(revision),
        required_data_source_constraints=("corpus:" + revision,),
    )


async def call(svc, line, registry, arguments):
    req = await request(svc, line, tool_name=registry.tool_name, arguments=arguments)
    return req.model_copy(
        update={
            "input_schema_digest": registry.input_schema_digest,
            "scope": ReuseScope(
                data_source_constraints=registry.required_data_source_constraints
            ),
        }
    )


@pytest.mark.parametrize("name,arguments,value,changed", CASES)
async def test_actual_cache_hits_and_resource_and_revision_isolation(
    tmp_path, name, arguments, value, changed
):
    registries = (entry(name, "v1"), entry(name, "v2"))
    svc = service(tmp_path / "unused.sqlite")
    svc.controller = WebReuseController(
        registries, tmp_path / "research.sqlite", frontier=svc.frontier
    )
    try:
        leader = await call(svc, "leader", registries[0], arguments)
        first = await svc.resolve(leader)
        observation = {
            "kind": "ResearchObservation",
            "is_error": False,
            "content": [{"type": "text", "text": json.dumps(value)}],
        }
        await svc.publish(await execution(svc, leader, first, result=observation))
        hit = await svc.resolve(await call(svc, "follower", registries[0], arguments))
        assert hit.match_kind == "exact"
        assert hit.result == observation
        assert (
            await svc.resolve(await call(svc, "other-resource", registries[0], changed))
        ).result is None
        assert (
            await svc.resolve(
                await call(svc, "other-revision", registries[1], arguments)
            )
        ).result is None
    finally:
        await svc.close()


async def test_failed_observations_are_not_cached(tmp_path):
    registry = entry("execute_sql", "v1")
    svc = service(tmp_path / "reuse.sqlite", entry=registry)
    try:
        leader = await call(svc, "leader", registry, {"db_id": "a", "sql": "invalid"})
        first = await svc.resolve(leader)
        observation = {
            "kind": "ResearchObservation",
            "is_error": True,
            "content": [{"type": "text", "text": "syntax error"}],
        }
        report = await execution(svc, leader, first, result=observation)
        with pytest.raises(ReuseConflict, match="adapter rejected"):
            await svc.publish(report)
        follower = await call(
            svc, "follower", registry, {"db_id": "a", "sql": "invalid"}
        )
        assert (await svc.resolve(follower)).result is None
    finally:
        await svc.close()
