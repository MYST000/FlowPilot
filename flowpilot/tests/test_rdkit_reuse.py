import base64
import hashlib
import io
import json
import zipfile

import pytest
from reuse_support import execution, request, service

from flowpilot.protocol import ReuseScope, ToolRegistryEntry
from flowpilot.reuse.adapters.rdkit import RDKitScreenAdapter
from flowpilot.reuse.contracts import digest


def observation():
    stream = io.BytesIO()
    with zipfile.ZipFile(stream, "w") as archive:
        for name in ("scores", "indices", "labels", "ids"):
            archive.writestr(name + ".npy", b"fixture")
    raw = stream.getvalue()
    sha = hashlib.sha256(raw).hexdigest()
    payload = dict(
        target="100",
        dataset="ChEMBL",
        fingerprint="rdk7",
        similarity="Dice",
        num_queries=5,
        num_splits=50,
        actives=100,
        decoys=10000,
        test_candidates_per_split=8095,
        test_candidate_occurrences_all_splits=404750,
        protocol="rdkit-screen-counts-v2",
        original_algorithm_sample_matches=50,
        sampled_comparisons=2000,
        first_split_top5=[dict(id=str(i), similarity=0.9) for i in range(5)],
        artifact_scores=f"artifacts/{sha}.npz",
        artifact_sha256=sha,
    )
    return dict(
        kind="RDKitScreenObservation",
        is_error=False,
        content=[dict(type="text", text=json.dumps(payload), cache_prompt=False)],
        artifact=dict(
            sha256=sha, size_bytes=len(raw), base64=base64.b64encode(raw).decode()
        ),
    )


def registry(**kw):
    return ToolRegistryEntry.model_validate(
        dict(
            tool_name="screen_target",
            canonical_tool_family="rdkit_screen_target",
            tool_version="1",
            adapter_id="rdkit_screen_v1",
            input_schema_digest=digest("screen-schema"),
            result_schema_version="rdkit-screen-observation-v1",
            policy_digest=digest("data+algorithm+runtime"),
            required_data_source_constraints=(
                "benchmark:rdkit",
                "rdkit-screen:" + digest("data+algorithm+runtime"),
            ),
            **kw,
        )
    )


async def call(svc, name, entry, **args):
    req = await request(
        svc,
        name,
        tool_name="screen_target",
        arguments={"target": "100", "fingerprint": "rdk7", **args},
    )
    return req.model_copy(
        update=dict(
            input_schema_digest=entry.input_schema_digest,
            scope=ReuseScope(
                data_source_constraints=entry.required_data_source_constraints
            ),
        )
    )


@pytest.mark.parametrize("history", [True, False])
async def test_rdkit_exact_history_and_inflight_with_complete_attachment(
    tmp_path, history
):
    entry = registry()
    svc = service(tmp_path / "cache.sqlite", entry=entry)
    leader = await call(svc, "leader", entry)
    first = await svc.resolve(leader)
    assert first.input_digest == digest(
        dict(target="100", fingerprint="rdk7", num_queries=5, num_splits=50)
    )
    report = await execution(svc, leader, first, result=observation())
    if history:
        await svc.publish(report)
    follower = await call(svc, "follower", entry, num_queries=5, num_splits=50)
    result = await svc.resolve(follower)
    if not history:
        assert result.decision == "wait_and_sync_reused_result"
        await svc.publish(report)
        result = await svc.poll(result.binding_id, follower.identity)
    assert result.result == report.result
    assert result.match_kind == "exact"
    other = await call(svc, "other", entry, fingerprint="ecfp4")
    assert (await svc.resolve(other)).decision == "sync_and_execute_as_leader"
    assert (
        await svc.resolve(
            (await call(svc, "scope", entry)).model_copy(
                update={
                    "scope": ReuseScope(
                        data_source_constraints=(
                            "benchmark:rdkit",
                            "rdkit-screen:" + digest("changed data"),
                        )
                    )
                }
            )
        )
    ).decision == "execute_locally"
    assert (
        await svc.resolve(
            (await call(svc, "budget", entry)).model_copy(
                update={"output_budget_bytes": 8}
            )
        )
    ).result is None


def test_rdkit_rejects_unpinned_semantic_and_corrupt_results():
    with pytest.raises(ValueError):
        registry(
            semantic_reuse_enabled=True, protocol_version="flowpilot-phase3-reuse-v3"
        )
    adapter = RDKitScreenAdapter()
    good = observation()
    assert adapter.validate_result(good)
    for key, value in [("base64", "!"), ("sha256", "0" * 64), ("size_bytes", 0)]:
        bad = json.loads(json.dumps(good))
        bad["artifact"][key] = value
        assert not adapter.validate_result(bad)
    bad = json.loads(json.dumps(good))
    bad["content"][0]["text"] = bad["content"][0]["text"].replace(
        "artifacts/", "../../"
    )
    assert not adapter.validate_result(bad)
    for args in [
        dict(target="100", fingerprint="rdk7", num_queries=True),
        dict(target="../100", fingerprint="rdk7"),
        dict(target="100", fingerprint="rdk7", seed=41),
    ]:
        assert adapter.parse_tool_call("screen_target", args) is None
