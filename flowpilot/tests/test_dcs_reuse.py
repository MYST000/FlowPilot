"""Tool Reuse owns matching; DCS consumes only its validated deliveries."""

from datetime import UTC, datetime, timedelta

import pytest
from reuse_support import execution, observation, registry, request, service

from flowpilot.protocol import BindingFailureReport, ReuseScope, ToolReuseResolveRequest
from flowpilot.reuse.contracts import ReuseConflict


class SameEmbedding:
    """Deterministic candidate recall; the fixture verifier authorizes the match."""

    dimension = 2
    index_id = "dcs-fixture"

    async def embed(self, texts):
        return [(1.0, 0.0) for _ in texts]


@pytest.fixture
async def reuse(tmp_path):
    svc = service(
        tmp_path / "reuse.sqlite",
        entry=registry(semantic_reuse_enabled=True, semantic_mode="active"),
        embedder=SameEmbedding(),
    )
    yield svc
    await svc.close()


@pytest.mark.parametrize("semantic", [False, True])
@pytest.mark.parametrize("inflight", [False, True])
async def test_validated_delivery_preserves_match_and_origin(reuse, semantic, inflight):
    leader = await request(reuse, "leader", query="alpha", semantic=True)
    lead = await reuse.resolve(leader)
    publication = await execution(reuse, leader, lead)
    if not inflight:
        await reuse.publish(publication)
        await reuse.controller.rebuild_vectors()
    follower = await request(
        reuse, "follower", query="beta" if semantic else "alpha", semantic=True
    )
    decision = await reuse.resolve(follower, defer_allowed=True)
    if inflight:
        assert decision.decision == "defer_wait_for_inflight"
        waiting = await reuse.poll_deferred(decision.binding_id, follower)
        assert waiting.decision == "defer_wait_for_inflight"
        await reuse.publish(publication)
        decision = await reuse.poll_deferred(decision.binding_id, follower)
    assert decision.decision == "defer_with_cached_result"
    delivered = await reuse.validate_delivery(follower, decision)
    assert delivered.decision == "defer_with_cached_result"
    assert delivered.result == decision.result
    assert delivered.provenance.origin_id == decision.provenance.origin_id
    assert delivered.match_kind == ("semantic" if semantic else "exact")
    assert delivered.provenance.reuse_type == ("inflight" if inflight else "historical")
    assert delivered.semantic_match_id == decision.semantic_match_id


async def semantic_hit(reuse):
    leader = await request(reuse, "leader", query="alpha")
    await reuse.publish(await execution(reuse, leader, await reuse.resolve(leader)))
    await reuse.controller.rebuild_vectors()
    follower = await request(reuse, "follower", query="beta", semantic=True)
    return follower, await reuse.resolve(follower, defer_allowed=True)


async def test_consumption_does_not_switch_to_a_new_exact_origin(reuse):
    follower, chosen = await semantic_hit(reuse)
    exact_leader = await request(reuse, "new-exact", query="beta")
    await reuse.publish(
        await execution(
            reuse,
            exact_leader,
            await reuse.resolve(exact_leader),
            result=observation(text="new exact result must not replace chosen result"),
        )
    )
    delivered = await reuse.validate_delivery(follower, chosen)
    assert delivered.result == chosen.result
    assert delivered.match_kind == "semantic"
    assert delivered.provenance.origin_id == chosen.provenance.origin_id


@pytest.mark.parametrize("failure", ["expired", "revoked", "disabled"])
async def test_unavailable_delivery_hands_back_without_rematching(reuse, failure):
    follower, chosen = await semantic_hit(reuse)
    if failure == "expired":
        chosen = chosen.model_copy(
            update={
                "provenance": chosen.provenance.model_copy(
                    update={"expires_at": datetime.now(UTC) - timedelta(seconds=1)}
                )
            }
        )
    elif failure == "revoked":
        await reuse.controller._cache.revoke(chosen.provenance.origin_id)
    else:
        reuse.controller.disable_semantics()
    delivered = await reuse.validate_delivery(follower, chosen)
    assert delivered.decision == "execute_locally"
    assert delivered.result is None
    assert delivered.binding_id is None


@pytest.mark.parametrize("mutation", ["result", "scope", "namespace"])
async def test_corrupt_or_misbound_delivery_is_rejected(reuse, mutation):
    follower, chosen = await semantic_hit(reuse)
    if mutation == "result":
        chosen = chosen.model_copy(update={"result": observation(text="tampered")})
    elif mutation == "scope":
        follower = follower.model_copy(update={"scope": ReuseScope(region="elsewhere")})
    else:
        foreign = await request(
            reuse,
            "foreign",
            job="foreign-job",
            query="beta",
            namespace="foreign",
            semantic=True,
        )
        follower = foreign
    with pytest.raises(ReuseConflict, match="authorized resolution"):
        await reuse.validate_delivery(follower, chosen)


@pytest.mark.parametrize("semantic", [False, True])
async def test_failed_inflight_releases_follower_for_local_execution(reuse, semantic):
    leader = await request(reuse, "leader", query="alpha", semantic=True)
    lead = await reuse.resolve(leader)
    follower = await request(
        reuse, "follower", query="beta" if semantic else "alpha", semantic=True
    )
    waiting = await reuse.resolve(follower, defer_allowed=True)
    await reuse.fail(
        BindingFailureReport(
            identity=leader.identity,
            binding_id=lead.binding_id,
            error_class="fixture_failure",
        )
    )
    fallback = await reuse.poll_deferred(waiting.binding_id, follower)
    assert fallback.decision == "execute_locally"
    assert not reuse.controller._bindings[lead.binding_id].followers


@pytest.mark.parametrize("mode", ["shadow", "candidate"])
async def test_unapproved_semantic_candidate_never_becomes_dcs_result(tmp_path, mode):
    svc = service(
        tmp_path / "reuse.sqlite",
        embedder=SameEmbedding(),
        entry=registry(
            semantic_reuse_enabled=True,
            semantic_mode=mode,
        ),
    )
    try:
        follower, decision = await semantic_hit(svc)
        assert decision.decision == "sync_and_execute_as_leader"
        assert decision.result is None
    finally:
        await svc.close()


@pytest.mark.parametrize(
    "legacy,enabled",
    [
        ("flowpilot-phase1-reuse-v3", False),
        ("flowpilot-phase3-reuse-v3", True),
        ("flowpilot-reuse-v4", False),
    ],
)
async def test_wire_normalization_keeps_capability_explicit(reuse, legacy, enabled):
    sample = await request(reuse, "sample")
    payload = sample.model_dump(exclude={"semantic_reuse_enabled"})
    converted = ToolReuseResolveRequest.model_validate(
        {**payload, "protocol_version": legacy}
    )
    assert converted.protocol_version == "flowpilot-reuse-v4"
    assert converted.semantic_reuse_enabled is enabled
    disabled = ToolReuseResolveRequest.model_validate(
        {
            **payload,
            "protocol_version": legacy,
            "semantic_reuse_enabled": False,
        }
    )
    assert not disabled.semantic_reuse_enabled


async def test_forgotten_inflight_binding_can_handoff(reuse):
    leader = await request(reuse, "leader", semantic=True)
    lead = await reuse.resolve(leader)
    follower = await request(reuse, "follower", semantic=True)
    waiting = await reuse.resolve(follower, defer_allowed=True)
    reuse.controller._bindings.pop(lead.binding_id)
    fallback = await reuse.poll_deferred(waiting.binding_id, follower)
    assert fallback.decision == "execute_locally"
    assert fallback.reason == "binding_unavailable"
