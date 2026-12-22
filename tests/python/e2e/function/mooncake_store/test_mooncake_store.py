"""Functional scenarios for #670, grouped by the behavior under acceptance."""

from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import time
from uuid import uuid4

import pytest

from tests.python.e2e.acc.runtime import ResponseGate, wait_for
from tests.python.e2e.function.mooncake_store.runtime import BLOCK, pool

pytestmark = [pytest.mark.cpu]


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
        case.master.publish(case.objects(prompt))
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
        access = pool()
        access["groups"].append(
            {
                "group_idx": 1,
                "chunk_tokens": BLOCK,
                "object_prefixes": ["acc-model@state@"],
            }
        )
        groups = [
            {
                "group_idx": 0,
                "kind": "full_attention",
                "spec_type": "FullAttentionSpec",
                "block_size": 64 if partial else 16,
                "prefix_cacheable": True,
                "prefix_replay_tokens": 0,
            },
            {
                "group_idx": 1,
                "kind": "mamba",
                "spec_type": "MambaSpec",
                "block_size": 16,
                "mamba_cache_mode": "align",
                "prefix_cacheable": True,
                "prefix_replay_tokens": 0,
            },
        ]
        case = store_case(access=access, groups=groups, partial=partial)
        prompt = case.new_prompt(65)
        covered = 48 if partial else 64
        case.barrier(case.objects(prompt, count=covered))
        case.expect(prompt, 0)
        checkpoint = case.objects(prompt, count=covered, group=1)[-1]
        case.barrier([checkpoint])
        case.expect(prompt, 28 if partial else 38, worker=0)
        case.barrier([{**checkpoint, "event_type": "removed"}])
        case.expect(prompt, 0)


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
        case.barrier(case.objects(prompt, operation="removed"))
        case.expect(prompt, 32, worker=0, rank=1)

    def test_model_object_prefix_is_part_of_store_identity(self, store_case):
        case = store_case()
        prompt = case.new_prompt(65)
        case.barrier(case.objects(prompt, access=pool(prefix="another-model")))
        case.expect(prompt, 0)
        case.barrier(case.objects(prompt))
        case.expect(prompt, 38, worker=0)

    def test_lora_store_objects_do_not_leak_into_base_requests(self, store_case):
        adapter = ("adapter-a", "test/adapter-a")
        access = pool(prefix="adapter-a")
        case = store_case(
            adapters=[{"name": adapter[0], "path": adapter[1]}],
            operator=[{"namespace": adapter[0], "access": access}],
        )
        prompt = case.new_prompt(65)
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

    def test_clear_is_scoped_to_its_tenant(self, store_case):
        case = store_case()
        prompt = case.new_prompt(65)
        case.barrier(case.objects(prompt))
        unrelated = deepcopy(case.access)
        unrelated["tenant_id"] = "another-tenant"
        case.barrier([case.clear(unrelated)])
        case.expect(prompt, 38, worker=0)
        case.barrier([case.clear(case.access)])
        case.expect(prompt, 0)


class TestRecovery:
    @pytest.mark.parametrize("fault", ["gap", "malformed", "trailing-bytes"])
    def test_bad_stream_discards_old_pages_and_fresh_writes_rebuild(
        self, store_case, fault
    ):
        case = store_case()
        prompt = case.new_prompt(65)
        case.barrier(case.objects(prompt))
        case.expect(prompt, 38, worker=0)
        if fault == "gap":
            case.barrier(sequence=case.master.sequence + 1)
        else:
            payload = (
                b"not-a-batch" if fault == "malformed" else b"\x93\x00\x90\x00\x00"
            )
            case.master.publish(payload=payload)
            case.barrier()
        case.expect(prompt, 0)
        case.barrier(case.objects(prompt))
        case.expect(prompt, 38, worker=0)

    def test_disconnect_invalidates_and_reconnect_accepts_new_writes(self, store_case):
        case = store_case()
        prompt = case.new_prompt(65)
        case.barrier(case.objects(prompt))
        case.expect(prompt, 38, worker=0)
        resets = case.metric("vllm_router_mooncake_events_total", result="stream_reset")
        before_log = len(case.lines())
        case.master.disconnect()
        wait_for(
            lambda: (
                case.metric("vllm_router_mooncake_events_total", result="stream_reset")
                > resets
            ),
            "Store disconnect observed",
        )
        wait_for(
            lambda: any(
                "reset Mooncake subscription and discarded Store coverage" in line
                for line in case.lines()[before_log:]
            ),
            "Store coverage invalidated after disconnect",
        )
        case.expect(prompt, 0)
        case.master.reconnect()
        case.barrier(case.objects(prompt))
        case.expect(prompt, 38, worker=0)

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
    @pytest.mark.parametrize("idle", [4, 65], ids=["brief-detach", "expired-detach"])
    def test_last_worker_detach_retains_only_within_idle_ttl(self, store_case, idle):
        case = store_case()
        prompt = case.new_prompt(65)
        case.barrier(case.objects(prompt))
        case.expect(prompt, 38, worker=0)
        case.register_worker(0, add=False)
        # This is the behavior under test, not event-application synchronization.
        time.sleep(idle)
        case.register_worker(0)
        case.barrier()
        case.expect(prompt, 38 if idle == 4 else 0, worker=0 if idle == 4 else None)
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

        def wait_idle():
            wait_for(
                lambda: all(
                    case.metric(metric) == 0
                    for metric in (
                        "vllm_router_pd_active_prefill_tokens",
                        "vllm_router_pd_active_decode_tokens",
                        "vllm_router_pd_pending_decode_tokens",
                    )
                ),
                "all P/D token reservations released",
            )

        # With no matching Decode Store objects, equal-load Decode choices
        # rotate. Drain every request so each comparison starts at zero load.
        cold_choices = []
        for _ in range(2):
            wait_idle()
            result = case.expect(prompt, 38, worker=0)
            cold_choices.append(result["decode_worker"])
        assert set(cold_choices) == {2, 3}, cold_choices

        wait_idle()
        case.barrier(case.objects(prompt, access=decode))
        # Two consecutive choices must both prefer D0. Ordinary tie rotation
        # cannot satisfy this, regardless of how many barrier probes ran.
        for _ in range(2):
            wait_idle()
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
            wait_idle()
