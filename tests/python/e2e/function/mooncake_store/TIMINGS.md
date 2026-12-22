# Recorded CPU scenario durations

One serial run on 2026-12-22. Tested code commit:
`e131f439bbba6b28ac3420066a74ae34ba516020`, based on Router
`18f6a9701a39322cff12322c21d08ca4c5620545`.
Later documentation/real-test changes leave these mock sources unchanged.
Tested source hashes are verified against Git after CRLF/LF normalization.

- Result: **64 passed**.
- Pytest session: **281.34 s**; complete Python process: **281.97 s**.
- Intel(R) Xeon(R) Gold 6133 CPU @ 2.50GHz, shared host; Docker quota 4 CPUs / 4 GiB RAM.
- Python 3.11.2; pytest 9.2.0; Router debug profile, default build features.
- No GPU, model download, real inference engine or real Mooncake service in this suite.
- Each case includes setup, scenario and teardown. Building/installing is excluded.
  These durations do not measure inference performance.

The 62 non-TTL cases sum to **255.12 s**, median **3.72 s**,
of testcase time. This is not separately measured filtered pytest wall time.

The debug-only test override sets idle TTL to **5 seconds**. The brief case
waits 0.5 seconds. The expired case first waits 7 seconds with one binding
still active, then polls public pool retirement after final detach. Both
remain `timing_sensitive`. Release builds always retain the production
60-second TTL; no production-timeout reduction is claimed.

| Run | Whole pytest session | Brief detach | Expired detach |
| --- | ---: | ---: | ---: |
| Previous default-TTL run (code `eebd253`) | 399.10 s | 8.887 s | 134.605 s |
| Current test-TTL run | 281.34 s | 5.197 s | 20.213 s |

These are single shared-host runs, not a controlled performance benchmark.
CI placement remains deferred.

## By large scenario

| Group | Cases | Total testcase seconds | Slowest case seconds |
| --- | ---: | ---: | ---: |
| Discovery | 13 | 54.52 | 6.19 |
| Placement | 3 | 12.09 | 4.20 |
| Completeness | 12 | 45.45 | 4.20 |
| Media | 7 | 26.02 | 3.86 |
| Isolation | 5 | 18.56 | 3.75 |
| Invalidation | 5 | 18.93 | 4.06 |
| Recovery | 16 | 90.80 | 20.21 |
| PrefillDecode | 3 | 14.16 | 4.77 |

## Each small scenario

| Case | Seconds including setup and teardown |
| --- | ---: |
| `TestDiscovery::test_reported_access_routes_a_cold_worker` | 3.672 |
| `TestDiscovery::test_disabled_subscription_preserves_local_hits` | 5.682 |
| `TestDiscovery::test_unverified_store_layout_keeps_local_hits[missing]` | 3.709 |
| `TestDiscovery::test_unverified_store_layout_keeps_local_hits[chunk_size]` | 3.703 |
| `TestDiscovery::test_unverified_store_layout_keeps_local_hits[prefix]` | 3.693 |
| `TestDiscovery::test_unverified_store_layout_keeps_local_hits[backend]` | 3.698 |
| `TestDiscovery::test_operator_binding_wins_over_discovery` | 3.690 |
| `TestDiscovery::test_store_report_removal_and_return_preserve_gpu_hits` | 6.194 |
| `TestDiscovery::test_operator_binding_without_an_automatic_store_report` | 3.682 |
| `TestDiscovery::test_store_report_switches_pool_without_losing_gpu_hits[tenant]` | 4.184 |
| `TestDiscovery::test_store_report_switches_pool_without_losing_gpu_hits[prefix]` | 4.186 |
| `TestDiscovery::test_store_report_switches_pool_without_losing_gpu_hits[backend]` | 4.165 |
| `TestDiscovery::test_first_store_grant_does_not_replay_earlier_objects` | 4.261 |
| `TestPlacement::test_store_credit_competes_with_gpu_credit` | 4.198 |
| `TestPlacement::test_overlapping_gpu_and_store_pages_count_once` | 3.694 |
| `TestPlacement::test_load_can_outweigh_store_credit` | 4.196 |
| `TestCompleteness::test_request_length_respects_store_block_boundary[incomplete-block]` | 3.693 |
| `TestCompleteness::test_request_length_respects_store_block_boundary[full-block]` | 3.685 |
| `TestCompleteness::test_all_required_shards_must_arrive` | 3.756 |
| `TestCompleteness::test_prefix_stops_at_missing_chunk[0-0]` | 3.719 |
| `TestCompleteness::test_prefix_stops_at_missing_chunk[1-9]` | 3.708 |
| `TestCompleteness::test_prefix_stops_at_missing_chunk[3-28]` | 3.704 |
| `TestCompleteness::test_hybrid_needs_an_exact_restore_checkpoint[whole-block]` | 4.195 |
| `TestCompleteness::test_hybrid_needs_an_exact_restore_checkpoint[block-interior]` | 4.193 |
| `TestCompleteness::test_hybrid_groups_share_the_same_restore_boundary[checkpoint]` | 3.695 |
| `TestCompleteness::test_hybrid_groups_share_the_same_restore_boundary[attention]` | 3.691 |
| `TestCompleteness::test_hybrid_coarse_store_chunks_disable_partial_restore` | 3.677 |
| `TestCompleteness::test_sliding_window_ignores_old_chunks_but_requires_its_tail` | 3.731 |
| `TestMedia::test_ram_and_disk_have_distinct_credit[cpu-38]` | 3.690 |
| `TestMedia::test_ram_and_disk_have_distinct_credit[disk-19]` | 3.682 |
| `TestMedia::test_cross_media_shards_require_connector_support[False-0]` | 3.863 |
| `TestMedia::test_cross_media_shards_require_connector_support[True-19]` | 3.673 |
| `TestMedia::test_dense_attention_prices_each_tier_run[ram-after-disk]` | 3.684 |
| `TestMedia::test_dense_attention_prices_each_tier_run[disk-after-ram]` | 3.682 |
| `TestMedia::test_removing_one_medium_preserves_the_other_copy` | 3.746 |
| `TestIsolation::test_other_tenant_or_backend_does_not_match[tenant_id]` | 3.693 |
| `TestIsolation::test_other_tenant_or_backend_does_not_match[backend_id]` | 3.703 |
| `TestIsolation::test_dp_rank_without_matching_access_gets_no_store_credit` | 3.749 |
| `TestIsolation::test_model_object_prefix_is_part_of_store_identity` | 3.708 |
| `TestIsolation::test_lora_store_objects_do_not_leak_into_base_requests` | 3.707 |
| `TestInvalidation::test_store_withdrawal_preserves_local_gpu_prefix[removed]` | 3.710 |
| `TestInvalidation::test_store_withdrawal_preserves_local_gpu_prefix[cleared]` | 3.750 |
| `TestInvalidation::test_clear_is_scoped_to_its_pool[tenant_id]` | 4.057 |
| `TestInvalidation::test_clear_is_scoped_to_its_pool[backend_id]` | 3.719 |
| `TestInvalidation::test_same_batch_store_clear_store_preserves_event_order` | 3.699 |
| `TestRecovery::test_bad_stream_discards_old_pages_and_fresh_writes_rebuild[gap]` | 3.724 |
| `TestRecovery::test_bad_stream_discards_old_pages_and_fresh_writes_rebuild[malformed]` | 3.731 |
| `TestRecovery::test_bad_stream_discards_old_pages_and_fresh_writes_rebuild[trailing-bytes]` | 3.722 |
| `TestRecovery::test_bad_stream_discards_old_pages_and_fresh_writes_rebuild[repeated]` | 4.754 |
| `TestRecovery::test_bad_stream_discards_old_pages_and_fresh_writes_rebuild[backward]` | 4.751 |
| `TestRecovery::test_bad_stream_discards_old_pages_and_fresh_writes_rebuild[topic]` | 4.749 |
| `TestRecovery::test_bad_stream_discards_old_pages_and_fresh_writes_rebuild[frames]` | 4.748 |
| `TestRecovery::test_disconnect_invalidates_and_reconnect_accepts_new_writes` | 4.729 |
| `TestRecovery::test_unknown_store_events_are_ignored_without_revoking_pages[event_type]` | 3.793 |
| `TestRecovery::test_unknown_store_events_are_ignored_without_revoking_pages[medium]` | 3.719 |
| `TestRecovery::test_first_gap_batch_keeps_its_fresh_store_objects` | 3.711 |
| `TestRecovery::test_router_serves_before_the_store_master_binds` | 3.697 |
| `TestRecovery::test_public_store_coverage_and_gap_metrics_follow_events` | 8.692 |
| `TestRecovery::test_router_restart_has_no_store_inventory_replay` | 6.868 |
| `TestRecovery::test_last_worker_detach_retains_only_within_idle_ttl[brief-detach]` | 5.197 |
| `TestRecovery::test_last_worker_detach_retains_only_within_idle_ttl[expired-detach]` | 20.213 |
| `TestPrefillDecode::test_store_changes_prefill_choice_and_decode_completes` | 4.770 |
| `TestPrefillDecode::test_store_restored_decode_kv_still_reserves_gpu_capacity` | 4.735 |
| `TestPrefillDecode::test_nixl_pull_keeps_decode_rotation_with_matching_store_objects` | 4.655 |

## LoRA namespace regression control

A private harness mutation granted the adapter Store pool to the base namespace
as well. Replaying the previous LoRA scenario logic still passed (3.72 s);
the revised same-base-hash negative failed (3.71 s) at base credit 38 versus
expected 0. Normal execution passes above. This checks assertion sensitivity,
not a production defect or physical restore; mutation runs are separate from
the suite timings.

The prior Decode control also showed the old single-choice false positive:
suppressed Decode events passed the old scenario and failed the strengthened
one. This full run includes Mooncake selection and paired NIXL-pull exclusion.

Reproduce with [README.md](README.md#run-and-measure). JUnit and phase-duration
output are the raw timing inputs. [REAL_SCENARIOS.md](REAL_SCENARIOS.md) remains
an unimplemented five-group plan; no L4 memory, restore or timing result is
claimed for those real-worker groups.
