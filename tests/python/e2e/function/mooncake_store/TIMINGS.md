# Recorded CPU scenario durations

One serial run on 2026-12-22. Tested code commit:
`eebd253439c4385216773293dea4a99653dedda9`, based on Router
`18f6a9701a39322cff12322c21d08ca4c5620545`. The final timing-documentation commit
keeps those Python sources unchanged. Raw hashes were verified; tested files
match Git blobs after CRLF/LF normalization.

- Result: **64 passed**.
- Pytest session: **399.10 s**; complete Python process: **399.74 s**.
- Intel(R) Xeon(R) Gold 6133 CPU @ 2.50GHz, shared host; Docker quota 4 CPUs / 4 GiB RAM.
- Python 3.11.2; pytest 9.2.0; Router debug profile, default build features.
- No GPU, model download, real inference engine or real Mooncake service.
- Each case includes setup, scenario and teardown. Building/installing is excluded.
  These durations do not measure inference performance.

The 62 non-TTL cases sum to **254.94 s**, median **3.72 s**,
of testcase time. This is not separately measured filtered pytest wall time.

Both idle cases remain `timing_sensitive`. Brief detach waits 4 seconds.
Expired detach waits 65 seconds with one shared binding active and another
65 seconds after final detach. These are product-boundary checks; README
links fast supplied-clock Rust coverage. CI placement is not selected.

Incomplete-block request: **3.698 s**. Full-block request: **3.695 s**.

## By large scenario

| Group | Cases | Total testcase seconds | Slowest case seconds |
| --- | ---: | ---: | ---: |
| Discovery | 13 | 54.48 | 6.18 |
| Placement | 3 | 12.10 | 4.21 |
| Completeness | 12 | 44.97 | 4.20 |
| Media | 7 | 25.89 | 3.74 |
| Isolation | 5 | 18.54 | 3.75 |
| Invalidation | 5 | 18.55 | 3.72 |
| Recovery | 16 | 209.81 | 134.60 |
| PrefillDecode | 3 | 14.09 | 4.78 |

## Each small scenario

| Case | Seconds including setup and teardown |
| --- | ---: |
| `TestDiscovery::test_reported_access_routes_a_cold_worker` | 3.670 |
| `TestDiscovery::test_disabled_subscription_preserves_local_hits` | 5.679 |
| `TestDiscovery::test_unverified_store_layout_keeps_local_hits[missing]` | 3.696 |
| `TestDiscovery::test_unverified_store_layout_keeps_local_hits[chunk_size]` | 3.694 |
| `TestDiscovery::test_unverified_store_layout_keeps_local_hits[prefix]` | 3.702 |
| `TestDiscovery::test_unverified_store_layout_keeps_local_hits[backend]` | 3.696 |
| `TestDiscovery::test_operator_binding_wins_over_discovery` | 3.692 |
| `TestDiscovery::test_store_report_removal_and_return_preserve_gpu_hits` | 6.177 |
| `TestDiscovery::test_operator_binding_without_an_automatic_store_report` | 3.678 |
| `TestDiscovery::test_store_report_switches_pool_without_losing_gpu_hits[tenant]` | 4.183 |
| `TestDiscovery::test_store_report_switches_pool_without_losing_gpu_hits[prefix]` | 4.180 |
| `TestDiscovery::test_store_report_switches_pool_without_losing_gpu_hits[backend]` | 4.204 |
| `TestDiscovery::test_first_store_grant_does_not_replay_earlier_objects` | 4.232 |
| `TestPlacement::test_store_credit_competes_with_gpu_credit` | 4.208 |
| `TestPlacement::test_overlapping_gpu_and_store_pages_count_once` | 3.695 |
| `TestPlacement::test_load_can_outweigh_store_credit` | 4.199 |
| `TestCompleteness::test_request_length_respects_store_block_boundary[incomplete-block]` | 3.698 |
| `TestCompleteness::test_request_length_respects_store_block_boundary[full-block]` | 3.695 |
| `TestCompleteness::test_all_required_shards_must_arrive` | 3.744 |
| `TestCompleteness::test_prefix_stops_at_missing_chunk[0-0]` | 3.706 |
| `TestCompleteness::test_prefix_stops_at_missing_chunk[1-9]` | 3.707 |
| `TestCompleteness::test_prefix_stops_at_missing_chunk[3-28]` | 3.712 |
| `TestCompleteness::test_hybrid_needs_an_exact_restore_checkpoint[whole-block]` | 4.196 |
| `TestCompleteness::test_hybrid_needs_an_exact_restore_checkpoint[block-interior]` | 3.713 |
| `TestCompleteness::test_hybrid_groups_share_the_same_restore_boundary[checkpoint]` | 3.698 |
| `TestCompleteness::test_hybrid_groups_share_the_same_restore_boundary[attention]` | 3.703 |
| `TestCompleteness::test_hybrid_coarse_store_chunks_disable_partial_restore` | 3.682 |
| `TestCompleteness::test_sliding_window_ignores_old_chunks_but_requires_its_tail` | 3.719 |
| `TestMedia::test_ram_and_disk_have_distinct_credit[cpu-38]` | 3.684 |
| `TestMedia::test_ram_and_disk_have_distinct_credit[disk-19]` | 3.678 |
| `TestMedia::test_cross_media_shards_require_connector_support[False-0]` | 3.682 |
| `TestMedia::test_cross_media_shards_require_connector_support[True-19]` | 3.682 |
| `TestMedia::test_dense_attention_prices_each_tier_run[ram-after-disk]` | 3.732 |
| `TestMedia::test_dense_attention_prices_each_tier_run[disk-after-ram]` | 3.688 |
| `TestMedia::test_removing_one_medium_preserves_the_other_copy` | 3.743 |
| `TestIsolation::test_other_tenant_or_backend_does_not_match[tenant_id]` | 3.693 |
| `TestIsolation::test_other_tenant_or_backend_does_not_match[backend_id]` | 3.694 |
| `TestIsolation::test_dp_rank_without_matching_access_gets_no_store_credit` | 3.748 |
| `TestIsolation::test_model_object_prefix_is_part_of_store_identity` | 3.694 |
| `TestIsolation::test_lora_store_objects_do_not_leak_into_base_requests` | 3.707 |
| `TestInvalidation::test_store_withdrawal_preserves_local_gpu_prefix[removed]` | 3.713 |
| `TestInvalidation::test_store_withdrawal_preserves_local_gpu_prefix[cleared]` | 3.706 |
| `TestInvalidation::test_clear_is_scoped_to_its_pool[tenant_id]` | 3.718 |
| `TestInvalidation::test_clear_is_scoped_to_its_pool[backend_id]` | 3.715 |
| `TestInvalidation::test_same_batch_store_clear_store_preserves_event_order` | 3.701 |
| `TestRecovery::test_bad_stream_discards_old_pages_and_fresh_writes_rebuild[gap]` | 3.726 |
| `TestRecovery::test_bad_stream_discards_old_pages_and_fresh_writes_rebuild[malformed]` | 3.723 |
| `TestRecovery::test_bad_stream_discards_old_pages_and_fresh_writes_rebuild[trailing-bytes]` | 3.718 |
| `TestRecovery::test_bad_stream_discards_old_pages_and_fresh_writes_rebuild[repeated]` | 4.747 |
| `TestRecovery::test_bad_stream_discards_old_pages_and_fresh_writes_rebuild[backward]` | 4.752 |
| `TestRecovery::test_bad_stream_discards_old_pages_and_fresh_writes_rebuild[topic]` | 4.748 |
| `TestRecovery::test_bad_stream_discards_old_pages_and_fresh_writes_rebuild[frames]` | 4.737 |
| `TestRecovery::test_disconnect_invalidates_and_reconnect_accepts_new_writes` | 4.735 |
| `TestRecovery::test_unknown_store_events_are_ignored_without_revoking_pages[event_type]` | 4.214 |
| `TestRecovery::test_unknown_store_events_are_ignored_without_revoking_pages[medium]` | 4.212 |
| `TestRecovery::test_first_gap_batch_keeps_its_fresh_store_objects` | 3.720 |
| `TestRecovery::test_router_serves_before_the_store_master_binds` | 3.702 |
| `TestRecovery::test_public_store_coverage_and_gap_metrics_follow_events` | 8.715 |
| `TestRecovery::test_router_restart_has_no_store_inventory_replay` | 6.873 |
| `TestRecovery::test_last_worker_detach_retains_only_within_idle_ttl[brief-detach]` | 8.887 |
| `TestRecovery::test_last_worker_detach_retains_only_within_idle_ttl[expired-detach]` | 134.605 |
| `TestPrefillDecode::test_store_changes_prefill_choice_and_decode_completes` | 4.775 |
| `TestPrefillDecode::test_store_restored_decode_kv_still_reserves_gpu_capacity` | 4.728 |
| `TestPrefillDecode::test_nixl_pull_keeps_decode_rotation_with_matching_store_objects` | 4.584 |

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
