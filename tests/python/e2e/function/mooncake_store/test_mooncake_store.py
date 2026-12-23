"""Functional scenarios for #670, grouped by the behavior under acceptance."""

from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import time
from uuid import uuid4

import pytest

from tests.python.e2e.acc.runtime import ResponseGate, wait_for
from tests.python.e2e.function.mooncake_store.runtime import BLOCK, pool

pytestmark = [pytest.mark.ready, pytest.mark.cpu]


def _hybrid_case(store_case, *, partial=False, block=16, chunk=16):
    access = pool()
    access["groups"][0]["chunk_tokens"] = chunk
    access["groups"].append(
        {"group_idx": 1, "chunk_tokens": BLOCK, "object_prefixes": ["acc-model@state@"]}
    )
    groups = [
        {
            "group_idx": 0,
            "kind": "full_attention",
            "spec_type": "FullAttentionSpec",
            "block_size": block,
            "prefix_cacheable": True,
            "prefix_replay_tokens": 0,
        },
        {
            "group_idx": 1,
            "kind": "mamba",
            "spec_type": "MambaSpec",
            "block_size": BLOCK,
            "mamba_cache_mode": "align",
            "prefix_cacheable": True,
            "prefix_replay_tokens": 0,
        },
    ]
    return store_case(access=access, groups=groups, partial=partial)


class TestDiscovery:
    def test_reported_access_routes_a_cold_worker(self, store_case):
        case = store_case()
        prompt = case.new_prompt(65)
        case.barrier(case.objects(prompt))
        case.expect(prompt, 38, worker=0)

    def test_disabled_subscription_preserves_local_hits(self, store_case):
        case = store_case(enabled=False)
        prompt = case.new_prompt(65)
        case.local(0, prompt, 16)
        case.master.assert_unsubscribed()
        case.master.publish(case.objects(prompt))
        case.master.assert_unsubscribed()
        case.expect(prompt, 16, worker=0)

    @pytest.mark.parametrize("fault", ["missing", "chunk_size", "prefix", "backend"])
    def test_unverified_store_layout_keeps_local_hits(self, store_case, fault):
        access = pool()
        if fault == "missing":
            access = None
        elif fault == "chunk_size":
            access["groups"][0]["chunk_tokens"] = 8
        elif fault == "prefix":
            access["groups"][0]["object_prefixes"] = ["missing-delimiter"]
        else:
            access["backend_id"] = "unverified-alias"
        case = store_case(access=access)
        prompt = case.new_prompt(65)
        case.local(0, prompt, 16)
        case.barrier(case.objects(prompt, access=pool()))
        case.expect(prompt, 16, worker=0)

    def test_operator_binding_wins_over_discovery(self, store_case):
        configured = pool(backend="operator-master:50051")
        case = store_case(operator=[{"access": configured}])
        prompt = case.new_prompt(65)
        case.barrier(case.objects(prompt))
        case.expect(prompt, 0)
        case.barrier(case.objects(prompt, access=configured))
        case.expect(prompt, 38, worker=0)

    def test_store_report_removal_and_return_preserve_gpu_hits(self, store_case):
        case = store_case()
        prompt = case.new_prompt(65)
        case.local(0, prompt, 16)
        case.barrier(case.objects(prompt))
        case.expect(prompt, 44, worker=0)
        report = case.workers[0].capabilities["ranks"][0]
        saved = report.pop("mooncake_store")

        def local_only():
            result, credit = case.observe(prompt)
            return result["worker"] == 0 and credit == 16

        wait_for(local_only, "Store grant removed while local hit survives")
        report["mooncake_store"] = saved
        # The idle pool is retained; a refreshed grant can reuse its observed pages.
        wait_for(
            lambda: case.observe(prompt)[1] == 44,
            "Store report restored without dropping GPU pages",
        )

    def test_operator_binding_without_an_automatic_store_report(self, store_case):
        configured = pool(backend="operator-master:50051")
        case = store_case(access=None, operator=[{"access": configured}])
        prompt = case.new_prompt(65)
        case.barrier(case.objects(prompt, access=configured))
        case.expect(prompt, 38, worker=0)

    @pytest.mark.parametrize("field", ["tenant", "prefix", "backend"])
    def test_store_report_switches_pool_without_losing_gpu_hits(
        self, store_case, field
    ):
        case = store_case()
        prompt = case.new_prompt(65)
        case.local(0, prompt, 16)
        case.barrier(case.objects(prompt))
        case.expect(prompt, 44, worker=0)
        changed = pool(**{field: "other:50051" if field == "backend" else "other"})
        report = case.workers[0].capabilities["ranks"][0]
        report["mooncake_store"] = changed
        case.wait_credit(prompt, 16, worker=0)
        case.barrier(case.objects(prompt, access=changed))
        case.expect(prompt, 44, worker=0)
        report["mooncake_store"] = case.access
        case.wait_credit(prompt, 44, worker=0)

    def test_first_store_grant_does_not_replay_earlier_objects(self, store_case):
        case = store_case(access=None)
        access = pool()
        old = case.new_prompt(65)
        case.barrier(case.objects(old, access=access))
        case.expect(old, 0)
        case.workers[0].capabilities["ranks"][0]["mooncake_store"] = access
        fresh = case.new_prompt(65)

        def grant_ready():
            # A separate fresh prefix proves that the new grant is active;
            # publishing it cannot replay the old prompt's objects.
            case.barrier(case.objects(fresh, access=access))
            return case.observe(fresh)[1] == 38

        wait_for(grant_ready, "first Store grant accepts fresh events")
        case.expect(old, 0)
        case.barrier(case.objects(old, access=access))
        case.expect(old, 38, worker=0)


class TestPlacement:
    def test_store_credit_competes_with_gpu_credit(self, store_case):
        case = store_case()
        prompt = case.new_prompt(65)
        case.local(1, prompt, 32)
        case.barrier(case.objects(prompt, medium="cpu"))
        case.expect(prompt, 38, worker=0)
        # Downgrade the same objects: disk's 19 cannot beat B's 32 GPU tokens.
        case.barrier(
            [
                *case.objects(prompt, medium="disk"),
                *case.objects(prompt, medium="cpu", operation="removed"),
            ]
        )
        case.expect(prompt, 32, worker=1)

    def test_overlapping_gpu_and_store_pages_count_once(self, store_case):
        case = store_case()
        prompt = case.new_prompt(65)
        case.local(0, prompt, 32)
        case.barrier(case.objects(prompt))
        case.expect(prompt, 51, worker=0)

    def test_load_can_outweigh_store_credit(self, store_case):
        case = store_case()
        short = case.new_prompt(65)
        long = case.new_prompt(1025)
        case.barrier([*case.objects(short), *case.objects(long)])
        tag = uuid4().hex
        gate = ResponseGate()
        case.gateways[0].gates[tag] = gate
        with ThreadPoolExecutor(max_workers=1) as executor:
            pending = executor.submit(case.completion, long, tag=tag)
            try:
                assert gate.entered.wait(15)
                case.expect(short, 0, worker=1)
            finally:
                gate.release.set()
            assert pending.result(timeout=15)["worker"] == 0


class TestCompleteness:
    @pytest.mark.parametrize(
        "request_tokens", [23, 32], ids=["incomplete-block", "full-block"]
    )
    def test_request_length_respects_store_block_boundary(
        self, store_case, request_tokens
    ):
        case = store_case()
        seed = case.new_prompt(33)
        # Publish both complete chunks explicitly, including the chunk that
        # must not be credited when the shorter request ends inside it or
        # exactly at its boundary and needs its final token recomputed.
        events = case.objects(seed, count=32)
        assert len(events) == 2
        case.barrier(events)
        case.expect(seed, 19, worker=0)
        case.expect(seed[:request_tokens], 9, worker=0)

    def test_all_required_shards_must_arrive(self, store_case):
        case = store_case(access=pool(shards=2))
        prompt = case.new_prompt(65)
        case.barrier(case.objects(prompt, shards=[0]))
        case.expect(prompt, 0)
        case.barrier(case.objects(prompt, shards=[1]))
        case.expect(prompt, 38, worker=0)
        case.barrier(case.objects(prompt, shards=[0], operation="removed"))
        case.expect(prompt, 0)
        case.barrier(case.objects(prompt, shards=[0]))
        case.expect(prompt, 38, worker=0)
        last = case.objects(prompt, shards=[0])[-1]
        case.barrier([{**last, "event_type": "removed"}])
        case.expect(prompt, 28, worker=0)
        case.barrier([last])
        case.expect(prompt, 38, worker=0)

    @pytest.mark.parametrize("missing,credit", [(0, 0), (1, 9), (3, 28)])
    def test_prefix_stops_at_missing_chunk(self, store_case, missing, credit):
        case = store_case()
        prompt = case.new_prompt(65)
        objects = case.objects(prompt)
        case.barrier(objects)
        case.expect(prompt, 38, worker=0)
        removed = {**objects[missing], "event_type": "removed"}
        case.barrier([removed])
        case.expect(prompt, credit, worker=0 if credit else None)
        case.barrier([objects[missing]])
        case.expect(prompt, 38, worker=0)

    @pytest.mark.parametrize(
        "partial", [False, True], ids=["whole-block", "block-interior"]
    )
    def test_hybrid_needs_an_exact_restore_checkpoint(self, store_case, partial):
        case = _hybrid_case(store_case, partial=partial, block=64 if partial else 16)
        prompt = case.new_prompt(65)
        covered = 48 if partial else 64
        case.barrier(case.objects(prompt, count=covered))
        case.expect(prompt, 0)
        checkpoint = case.objects(prompt, count=covered, group=1)[-1]
        case.barrier([checkpoint])
        case.expect(prompt, 28 if partial else 38, worker=0)
        case.barrier([{**checkpoint, "event_type": "removed"}])
        case.expect(prompt, 0)

    @pytest.mark.parametrize("ahead", ["checkpoint", "attention"])
    def test_hybrid_groups_share_the_same_restore_boundary(self, store_case, ahead):
        case = _hybrid_case(store_case, partial=True, block=64)
        prompt = case.new_prompt(65)
        attention = case.objects(prompt, count=48)
        checkpoint = case.objects(prompt, count=48, group=1)
        if ahead == "checkpoint":
            case.barrier([*attention[:2], checkpoint[-1]])
            case.expect(prompt, 0)
            case.barrier([attention[-1]])
        else:
            case.barrier([*attention, checkpoint[1]])
            case.expect(prompt, 19, worker=0)
            case.barrier([checkpoint[-1]])
        case.expect(prompt, 28, worker=0)

    def test_hybrid_coarse_store_chunks_disable_partial_restore(self, store_case):
        case = _hybrid_case(store_case, partial=True, block=64, chunk=32)
        prompt = case.new_prompt(97)
        case.barrier(
            [*case.objects(prompt, count=96), *case.objects(prompt, count=96, group=1)]
        )
        # Chunk 32 is coarser than hash unit 16: use the whole attention block,
        # even though both groups have object coverage through token 96.
        case.expect(prompt, 38, worker=0)

    def test_sliding_window_ignores_old_chunks_but_requires_its_tail(self, store_case):
        groups = [
            {
                "group_idx": 0,
                "kind": "sliding_window",
                "spec_type": "SlidingWindowSpec",
                "block_size": BLOCK,
                "sliding_window": 32,
                "prefix_cacheable": True,
                "prefix_replay_tokens": 0,
            }
        ]
        case = store_case(groups=groups)
        prompt = case.new_prompt(65)
        objects = case.objects(prompt)
        case.barrier(objects)
        case.expect(prompt, 38, worker=0)
        case.barrier([{**objects[0], "event_type": "removed"}])
        case.expect(prompt, 38, worker=0)
        case.barrier([{**objects[-1], "event_type": "removed"}])
        case.expect(prompt, 28, worker=0)
        case.barrier([objects[-1]])
        case.expect(prompt, 38, worker=0)


class TestMedia:
    @pytest.mark.parametrize("medium,credit", [("cpu", 38), ("disk", 19)])
    def test_ram_and_disk_have_distinct_credit(self, store_case, medium, credit):
        case = store_case()
        prompt = case.new_prompt(65)
        case.barrier(case.objects(prompt, medium=medium))
        case.expect(prompt, credit, worker=0)

    @pytest.mark.parametrize("supported,credit", [(False, 0), (True, 19)])
    def test_cross_media_shards_require_connector_support(
        self, store_case, supported, credit
    ):
        case = store_case(access=pool(shards=2, mixed=supported))
        prompt = case.new_prompt(65)
        case.barrier(
            [
                *case.objects(prompt, medium="cpu", shards=[0]),
                *case.objects(prompt, medium="disk", shards=[1]),
            ]
        )
        case.expect(prompt, credit, worker=0 if credit else None)

    @pytest.mark.parametrize(
        "media,credit",
        [(["disk", "cpu", "cpu", "cpu"], 33), (["cpu", "disk", "disk", "disk"], 24)],
        ids=["ram-after-disk", "disk-after-ram"],
    )
    def test_dense_attention_prices_each_tier_run(self, store_case, media, credit):
        case = store_case()
        prompt = case.new_prompt(65)
        events = case.objects(prompt)
        for event, medium in zip(events, media, strict=True):
            event["medium"] = medium
        case.barrier(events)
        case.expect(prompt, credit, worker=0)

    def test_removing_one_medium_preserves_the_other_copy(self, store_case):
        case = store_case()
        prompt = case.new_prompt(65)
        case.barrier(case.objects(prompt, medium="cpu"))
        case.expect(prompt, 38, worker=0)
        case.barrier(case.objects(prompt, medium="disk"))
        case.expect(prompt, 38, worker=0)
        case.barrier(case.objects(prompt, medium="disk", operation="removed"))
        case.expect(prompt, 38, worker=0)
        # Restore disk before removing CPU, so a disk copy really exists.
        case.barrier(case.objects(prompt, medium="disk"))
        case.barrier(case.objects(prompt, medium="cpu", operation="removed"))
        case.expect(prompt, 19, worker=0)
        case.barrier(case.objects(prompt, medium="cpu"))
        case.expect(prompt, 38, worker=0)


class TestIsolation:
    @pytest.mark.parametrize("field", ["tenant_id", "backend_id"])
    def test_other_tenant_or_backend_does_not_match(self, store_case, field):
        case = store_case()
        prompt = case.new_prompt(65)
        events = case.objects(prompt)
        for event in events:
            event[field] = "unrelated"
        case.barrier(events)
        case.expect(prompt, 0)
        case.barrier(case.objects(prompt))
        case.expect(prompt, 38, worker=0)

    def test_dp_rank_without_matching_access_gets_no_store_credit(self, store_case):
        case = store_case(dp=True)
        prompt = case.new_prompt(65)
        case.local(1, prompt, 32)
        case.barrier(case.objects(prompt))
        case.expect(prompt, 38, worker=0, rank=0)
        long = case.new_prompt(1025)
        case.barrier(case.objects(long))
        tag = uuid4().hex
        gate = ResponseGate()
        case.gateways[0].gates[tag] = gate
        try:
            with ThreadPoolExecutor(max_workers=1) as executor:
                pending = executor.submit(case.completion, long, tag=tag)
                try:
                    assert gate.entered.wait(15)
                    assert case.gateways[0].received_ranks[tag] == 0
                    # Rank 1 must retain only its local 32 tokens while rank 0
                    # is busy. A leaked Store grant would instead credit 51.
                    case.expect(prompt, 32, worker=0, rank=1)
                finally:
                    gate.release.set()
                assert pending.result(timeout=15)["rank"] == 0
        finally:
            case.gateways[0].gates.pop(tag, None)
        case.barrier(case.objects(prompt, operation="removed"))
        case.expect(prompt, 32, worker=0, rank=1)

    @pytest.mark.parametrize("hybrid", [False, True], ids=["full", "hybrid"])
    def test_model_object_prefix_is_part_of_store_identity(self, store_case, hybrid):
        case = _hybrid_case(store_case) if hybrid else store_case()
        prompt = case.new_prompt(65)
        foreign = deepcopy(case.access)
        for group in foreign["groups"]:
            group["object_prefixes"] = [
                "another-model@" + prefix for prefix in group["object_prefixes"]
            ]
        events = case.objects(prompt, access=foreign)
        if hybrid:
            events += case.objects(prompt, access=foreign, group=1)
        case.barrier(events)
        case.expect(prompt, 0)
        if hybrid:
            checkpoint = case.objects(prompt, group=1)[-1]
            # Own state cannot combine with another model's attention KV.
            case.barrier([checkpoint])
            case.expect(prompt, 0)
        case.barrier(case.objects(prompt))
        case.expect(prompt, 38, worker=0)
        if hybrid:
            # Own attention cannot combine with another model's state.
            case.barrier([{**checkpoint, "event_type": "removed"}])
            case.expect(prompt, 0)
            case.barrier([checkpoint])
            case.expect(prompt, 38, worker=0)

    def test_lora_store_objects_do_not_leak_into_base_requests(self, store_case):
        adapter = ("adapter-a", "test/adapter-a")
        access = pool(prefix="adapter-a")
        case = store_case(
            adapters=[{"name": adapter[0], "path": adapter[1]}],
            operator=[{"namespace": adapter[0], "access": access}],
        )
        prompt = case.new_prompt(65)
        # Deliberately use the base hash chain under the adapter-only prefix.
        # Namespace isolation must hold even when the hash matches the base.
        case.barrier(case.objects(prompt, access=access, adapter=None))
        case.expect(prompt, 0)
        case.expect(prompt, 0, model=adapter[0])
        case.barrier(case.objects(prompt, access=access, adapter=adapter))
        case.expect(prompt, 0)
        case.expect(prompt, 38, worker=0, model=adapter[0])


class TestInvalidation:
    @pytest.mark.parametrize("operation", ["removed", "cleared"])
    def test_store_withdrawal_preserves_local_gpu_prefix(self, store_case, operation):
        case = store_case()
        prompt = case.new_prompt(65)
        case.local(0, prompt, 16)
        case.barrier(case.objects(prompt))
        case.expect(prompt, 44, worker=0)
        events = (
            case.objects(prompt, operation="removed")
            if operation == "removed"
            else [case.clear(case.access)]
        )
        case.barrier(events)
        case.expect(prompt, 16, worker=0)

    @pytest.mark.parametrize("field", ["tenant_id", "backend_id"])
    def test_clear_is_scoped_to_its_pool(self, store_case, field):
        case = store_case()
        prompt = case.new_prompt(65)
        case.barrier(case.objects(prompt))
        unrelated = deepcopy(case.access)
        unrelated[field] = "unrelated"
        case.barrier([case.clear(unrelated)])
        case.expect(prompt, 38, worker=0)
        case.barrier([case.clear(case.access)])
        case.expect(prompt, 0)
        case.barrier(case.objects(prompt))
        case.expect(prompt, 38, worker=0)

    def test_same_batch_store_clear_store_preserves_event_order(self, store_case):
        case = store_case()
        before = case.new_prompt(65)
        after = case.new_prompt(65)
        case.barrier(case.objects(before))
        case.expect(before, 38, worker=0)
        case.barrier(
            [*case.objects(before), case.clear(case.access), *case.objects(after)]
        )
        case.expect(before, 0)
        case.expect(after, 38, worker=0)


class TestRecovery:
    @pytest.mark.parametrize(
        "fault",
        [
            "gap",
            "malformed",
            "trailing-bytes",
            "repeated",
            "backward",
            "topic",
            "frames",
        ],
    )
    def test_bad_stream_discards_old_pages_and_fresh_writes_rebuild(
        self, store_case, fault
    ):
        case = store_case()
        prompt = case.new_prompt(65)
        case.local(0, prompt, 16)
        case.barrier(case.objects(prompt))
        case.expect(prompt, 44, worker=0)
        if fault == "gap":
            case.barrier(sequence=case.master.sequence + 1)
        elif fault in ("malformed", "trailing-bytes"):
            payload = (
                b"not-a-batch" if fault == "malformed" else b"\x93\x00\x90\x00\x00"
            )
            case.master.publish(payload=payload)
            case.barrier()
        else:
            resets = case.metric(
                "vllm_router_mooncake_events_total", result="stream_reset"
            )
            if fault in ("repeated", "backward"):
                case.master.publish(
                    sequence=case.master.sequence - (1 if fault == "repeated" else 2)
                )
            elif fault == "topic":
                case.master.publish(topic=b"wrong-topic")
            else:
                case.master.publish(frames=[b"", b"missing-payload"])
            wait_for(
                lambda: (
                    case.metric(
                        "vllm_router_mooncake_events_total", result="stream_reset"
                    )
                    > resets
                ),
                "invalid wire batch resets the subscription",
            )
            case.master.wait_subscribed()
            case.barrier()
        case.expect(prompt, 16, worker=0)
        case.barrier(case.objects(prompt))
        case.expect(prompt, 44, worker=0)

    def test_disconnect_invalidates_and_reconnect_accepts_new_writes(self, store_case):
        case = store_case()
        prompt = case.new_prompt(65)
        case.local(0, prompt, 16)
        case.barrier(case.objects(prompt))
        case.expect(prompt, 44, worker=0)
        resets = case.metric("vllm_router_mooncake_events_total", result="stream_reset")
        case.master.disconnect()
        wait_for(
            lambda: (
                case.metric("vllm_router_mooncake_events_total", result="stream_reset")
                > resets
            ),
            "Store disconnect observed",
        )
        case.wait_credit(prompt, 16, worker=0)
        case.expect(prompt, 16, worker=0)
        case.master.reconnect()
        case.barrier(case.objects(prompt))
        case.expect(prompt, 44, worker=0)

    @pytest.mark.parametrize("unknown", ["event_type", "medium"])
    def test_unknown_store_events_are_ignored_without_revoking_pages(
        self, store_case, unknown
    ):
        case = store_case()
        known = case.new_prompt(65)
        ignored = case.new_prompt(65)
        case.barrier(case.objects(known))
        case.expect(known, 38, worker=0)
        result = "unknown_type" if unknown == "event_type" else "unknown_medium"
        before = case.metric("vllm_router_mooncake_events_total", result=result)
        events = case.objects(ignored)
        for event in events:
            event[unknown] = "unknown"
        case.barrier(events)
        case.expect(known, 38, worker=0)
        case.expect(ignored, 0)
        assert case.metric("vllm_router_mooncake_events_total", result=result) > before

    def test_first_gap_batch_keeps_its_fresh_store_objects(self, store_case):
        case = store_case()
        old = case.new_prompt(65)
        fresh = case.new_prompt(65)
        case.local(0, old, 16)
        case.barrier(case.objects(old))
        case.expect(old, 44, worker=0)
        case.barrier(case.objects(fresh), sequence=case.master.sequence + 1)
        case.expect(old, 16, worker=0)
        case.expect(fresh, 38, worker=0)

    def test_router_serves_before_the_store_master_binds(self, store_case):
        case = store_case(master_late=True)
        prompt = case.new_prompt(65)
        case.local(0, prompt, 16)
        case.expect(prompt, 16, worker=0)
        case.master.reconnect()
        case.barrier(case.objects(prompt))
        case.expect(prompt, 44, worker=0)

    def test_public_store_coverage_and_gap_metrics_follow_events(self, store_case):
        case = store_case()
        prompt = case.new_prompt(65)

        def coverage(pools, chunks):
            wait_for(
                lambda: (
                    case.metric("vllm_router_mooncake_pools", state="visible") == pools
                    and case.metric("vllm_router_mooncake_chunks") == chunks
                ),
                f"public Store coverage {pools} pools / {chunks} chunks",
            )

        # Include the control-prefix pool and each separately published marker.
        coverage(1, 1)
        case.barrier(case.objects(prompt))
        case.expect(prompt, 38, worker=0)
        coverage(2, 6)
        case.barrier([case.clear(case.access)])
        case.expect(prompt, 0)
        # Tenant clear also removes the older markers in the control pool.
        coverage(1, 1)
        case.barrier(case.objects(prompt))
        case.expect(prompt, 38, worker=0)
        coverage(2, 6)
        gaps = case.metric("vllm_router_mooncake_events_total", result="sequence_gap")
        timestamp = case.metric("vllm_router_mooncake_last_gap_timestamp_seconds")
        case.barrier(sequence=case.master.sequence + 1)
        case.expect(prompt, 0)
        coverage(1, 1)
        assert (
            case.metric("vllm_router_mooncake_events_total", result="sequence_gap")
            == gaps + 1
        )
        assert (
            case.metric("vllm_router_mooncake_last_gap_timestamp_seconds") > timestamp
        )
        case.barrier(case.objects(prompt))
        case.expect(prompt, 38, worker=0)
        coverage(2, 6)

    def test_router_restart_has_no_store_inventory_replay(self, store_case):
        case = store_case()
        prompt = case.new_prompt(65)
        case.barrier(case.objects(prompt))
        case.expect(prompt, 38, worker=0)
        case.restart_router()
        case.expect(prompt, 0)
        case.barrier(case.objects(prompt))
        case.expect(prompt, 38, worker=0)

    @pytest.mark.timing_sensitive
    @pytest.mark.parametrize(
        "expired", [False, True], ids=["brief-detach", "expired-detach"]
    )
    def test_last_worker_detach_retains_only_within_idle_ttl(self, store_case, expired):
        case = store_case(shared_pool=True, test_idle_ttl=5)
        prompt = case.new_prompt(65)
        case.barrier(case.objects(prompt))
        case.expect(prompt, 38)
        case.register_worker(0, add=False)
        if expired:
            # Longer than test TTL + the one-second maintenance cadence.
            time.sleep(7)
            case.expect(prompt, 38, worker=1)
        # Prepare the cold replacement while a binding still protects the pool.
        case.replace_worker(0)
        case.register_worker(1, add=False)
        if expired:

            def pool_expired():
                if case.metric("vllm_router_mooncake_pools", state="visible") == 1:
                    return True
                time.sleep(0.1)
                return False

            wait_for(
                pool_expired,
                "idle pool expiry (requires a debug Router with test TTL support)",
                timeout=10,
            )
        else:
            time.sleep(0.5)
        case.register_worker(0)
        assert case.proxies[0].subscribed.wait(15), "Replacement worker not subscribed"
        case.barrier()
        case.expect(prompt, 0 if expired else 38, worker=None if expired else 0)
        case.barrier(case.objects(prompt))
        case.expect(prompt, 38, worker=0)


class TestPrefillDecode:
    def test_store_changes_prefill_choice_and_decode_completes(self, store_case):
        case = store_case(pd=True)
        prompt = case.new_prompt(65)
        case.local(1, prompt, 32)
        case.barrier(case.objects(prompt))
        first = case.expect(prompt, 38, worker=0)
        assert first["decode_worker"] in (2, 3)
        case.barrier(case.objects(prompt, operation="removed"))
        second = case.expect(prompt, 32, worker=1)
        assert second["decode_worker"] in (2, 3)

    def test_store_restored_decode_kv_still_reserves_gpu_capacity(self, store_case):
        decode = pool(prefix="decode")
        # NIXL pull gives the Prefill handoff precedence over Decode Store
        # reads. Use Mooncake mode so Store evidence participates in Decode.
        case = store_case(pd=True, decode_access=decode, pd_connector="mooncake")
        prompt = case.new_prompt(65)
        case.barrier(case.objects(prompt))

        # With no matching Decode Store objects, equal-load Decode choices
        # rotate. Drain every request so each comparison starts at zero load.
        cold_choices = []
        for _ in range(2):
            case.wait_pd_idle()
            result = case.expect(prompt, 38, worker=0)
            cold_choices.append(result["decode_worker"])
        assert set(cold_choices) == {2, 3}, cold_choices

        case.wait_pd_idle()
        case.barrier(case.objects(prompt, access=decode))
        # Two consecutive choices must both prefer D0. Ordinary tie rotation
        # cannot satisfy this, regardless of how many barrier probes ran.
        for _ in range(2):
            case.wait_pd_idle()
            tag = uuid4().hex
            gate = ResponseGate()
            case.gateways[2].gates[tag] = gate
            try:
                with ThreadPoolExecutor(max_workers=1) as executor:
                    pending = executor.submit(case.completion, prompt, tag=tag)
                    try:
                        wait_for(
                            lambda: gate.entered.is_set() or pending.done(),
                            "Decode selection reached a worker",
                        )
                        assert gate.entered.is_set(), pending.result(timeout=15)
                        assert (
                            case.metric(
                                "vllm_router_pd_active_decode_tokens",
                                worker=case.gateways[2].url,
                            )
                            == 65
                        )
                        assert (
                            case.metric(
                                "vllm_router_pd_active_decode_tokens",
                                worker=case.gateways[3].url,
                            )
                            == 0
                        )
                    finally:
                        gate.release.set()
                    assert pending.result(timeout=15)["decode_worker"] == 2
            finally:
                case.gateways[2].gates.pop(tag, None)
            case.wait_pd_idle()

    def test_nixl_pull_keeps_decode_rotation_with_matching_store_objects(
        self, store_case
    ):
        decode = pool(prefix="decode")
        case = store_case(pd=True, decode_access=decode, pd_connector="nixl")
        prompt = case.new_prompt(65)
        case.barrier(case.objects(prompt))

        def choices():
            selected = []
            for _ in range(2):
                case.wait_pd_idle()
                selected.append(case.expect(prompt, 38, worker=0)["decode_worker"])
            case.wait_pd_idle()
            return set(selected)

        assert choices() == {2, 3}
        case.barrier(case.objects(prompt, access=decode))
        assert choices() == {2, 3}
