# Recorded CPU scenario durations

Latest serial run on 2026-12-23. Tested code `53da801c6bc7b9173299b73dbc409164a1c8a7d2`,
based on Router `18f6a9701a39322cff12322c21d08ca4c5620545`.
Subsequent documentation changes leave these Python sources unchanged.
Normalized source fingerprints were verified against Git.

- **65 passed in 283.72 s**; complete Python process **284.36 s**.
- Shared CI host; Docker quota 4 CPUs / 4 GiB RAM; Python 3.11.2, pytest 9.2.0.
- Native debug Router, no GPU, model download, vLLM engine or real Store service.
- The independent two-GPU smoke job ran concurrently with its own 8-CPU quota.
- Each testcase includes setup/call/teardown. Build/install is excluded.
- The **63 non-TTL** testcase times sum to **258.501 s**, median **3.721 s**;
  this is not a separately measured filtered session.

The additional hybrid model-prefix case uses matching token hashes. Foreign
attention plus own state, and own attention plus foreign state, both yield zero
credit. Complete own-model objects give 38; removing/restoring own state gives
0/38. The full-attention namespace control remains separately parametrized.

Idle tests keep the debug-only 5-second TTL: brief detach waits 0.5 seconds;
expired detach waits 7 seconds with another binding active, then polls final
retirement. Both remain timing_sensitive. Release TTL remains 60 seconds.

Historical 64-case observations: default-TTL session 399.10 s, then test-TTL
session 281.34 s; expired-detach 134.605 -> 20.213 s and brief 8.887 -> 5.197 s.
The current session has one additional hybrid namespace case, so its whole-suite
time is not a same-case-count TTL comparison.

| Case | Seconds |
| --- | ---: |
| `TestDiscovery::test_reported_access_routes_a_cold_worker` | 3.673 |
| `TestDiscovery::test_disabled_subscription_preserves_local_hits` | 5.688 |
| `TestDiscovery::test_unverified_store_layout_keeps_local_hits[missing]` | 3.695 |
| `TestDiscovery::test_unverified_store_layout_keeps_local_hits[chunk_size]` | 3.693 |
| `TestDiscovery::test_unverified_store_layout_keeps_local_hits[prefix]` | 3.698 |
| `TestDiscovery::test_unverified_store_layout_keeps_local_hits[backend]` | 3.695 |
| `TestDiscovery::test_operator_binding_wins_over_discovery` | 3.696 |
| `TestDiscovery::test_store_report_removal_and_return_preserve_gpu_hits` | 6.168 |
| `TestDiscovery::test_operator_binding_without_an_automatic_store_report` | 3.678 |
| `TestDiscovery::test_store_report_switches_pool_without_losing_gpu_hits[tenant]` | 4.167 |
| `TestDiscovery::test_store_report_switches_pool_without_losing_gpu_hits[prefix]` | 4.166 |
| `TestDiscovery::test_store_report_switches_pool_without_losing_gpu_hits[backend]` | 4.170 |
| `TestDiscovery::test_first_store_grant_does_not_replay_earlier_objects` | 4.184 |
| `TestPlacement::test_store_credit_competes_with_gpu_credit` | 4.202 |
| `TestPlacement::test_overlapping_gpu_and_store_pages_count_once` | 3.706 |
| `TestPlacement::test_load_can_outweigh_store_credit` | 4.215 |
| `TestCompleteness::test_request_length_respects_store_block_boundary[incomplete-block]` | 3.692 |
| `TestCompleteness::test_request_length_respects_store_block_boundary[full-block]` | 3.688 |
| `TestCompleteness::test_all_required_shards_must_arrive` | 3.752 |
| `TestCompleteness::test_prefix_stops_at_missing_chunk[0-0]` | 3.713 |
| `TestCompleteness::test_prefix_stops_at_missing_chunk[1-9]` | 3.723 |
| `TestCompleteness::test_prefix_stops_at_missing_chunk[3-28]` | 3.722 |
| `TestCompleteness::test_hybrid_needs_an_exact_restore_checkpoint[whole-block]` | 4.212 |
| `TestCompleteness::test_hybrid_needs_an_exact_restore_checkpoint[block-interior]` | 3.713 |
| `TestCompleteness::test_hybrid_groups_share_the_same_restore_boundary[checkpoint]` | 3.691 |
| `TestCompleteness::test_hybrid_groups_share_the_same_restore_boundary[attention]` | 3.715 |
| `TestCompleteness::test_hybrid_coarse_store_chunks_disable_partial_restore` | 3.679 |
| `TestCompleteness::test_sliding_window_ignores_old_chunks_but_requires_its_tail` | 3.721 |
| `TestMedia::test_ram_and_disk_have_distinct_credit[cpu-38]` | 3.693 |
| `TestMedia::test_ram_and_disk_have_distinct_credit[disk-19]` | 3.682 |
| `TestMedia::test_cross_media_shards_require_connector_support[False-0]` | 3.864 |
| `TestMedia::test_cross_media_shards_require_connector_support[True-19]` | 3.687 |
| `TestMedia::test_dense_attention_prices_each_tier_run[ram-after-disk]` | 3.689 |
| `TestMedia::test_dense_attention_prices_each_tier_run[disk-after-ram]` | 3.691 |
| `TestMedia::test_removing_one_medium_preserves_the_other_copy` | 3.745 |
| `TestIsolation::test_other_tenant_or_backend_does_not_match[tenant_id]` | 3.706 |
| `TestIsolation::test_other_tenant_or_backend_does_not_match[backend_id]` | 3.699 |
| `TestIsolation::test_dp_rank_without_matching_access_gets_no_store_credit` | 3.742 |
| `TestIsolation::test_model_object_prefix_is_part_of_store_identity[full]` | 3.710 |
| `TestIsolation::test_model_object_prefix_is_part_of_store_identity[hybrid]` | 3.756 |
| `TestIsolation::test_lora_store_objects_do_not_leak_into_base_requests` | 3.712 |
| `TestInvalidation::test_store_withdrawal_preserves_local_gpu_prefix[removed]` | 3.737 |
| `TestInvalidation::test_store_withdrawal_preserves_local_gpu_prefix[cleared]` | 3.711 |
| `TestInvalidation::test_clear_is_scoped_to_its_pool[tenant_id]` | 3.719 |
| `TestInvalidation::test_clear_is_scoped_to_its_pool[backend_id]` | 3.717 |
| `TestInvalidation::test_same_batch_store_clear_store_preserves_event_order` | 3.701 |
| `TestRecovery::test_bad_stream_discards_old_pages_and_fresh_writes_rebuild[gap]` | 3.735 |
| `TestRecovery::test_bad_stream_discards_old_pages_and_fresh_writes_rebuild[malformed]` | 3.734 |
| `TestRecovery::test_bad_stream_discards_old_pages_and_fresh_writes_rebuild[trailing-bytes]` | 3.723 |
| `TestRecovery::test_bad_stream_discards_old_pages_and_fresh_writes_rebuild[repeated]` | 4.745 |
| `TestRecovery::test_bad_stream_discards_old_pages_and_fresh_writes_rebuild[backward]` | 4.748 |
| `TestRecovery::test_bad_stream_discards_old_pages_and_fresh_writes_rebuild[topic]` | 4.746 |
| `TestRecovery::test_bad_stream_discards_old_pages_and_fresh_writes_rebuild[frames]` | 4.748 |
| `TestRecovery::test_disconnect_invalidates_and_reconnect_accepts_new_writes` | 4.752 |
| `TestRecovery::test_unknown_store_events_are_ignored_without_revoking_pages[event_type]` | 3.721 |
| `TestRecovery::test_unknown_store_events_are_ignored_without_revoking_pages[medium]` | 4.210 |
| `TestRecovery::test_first_gap_batch_keeps_its_fresh_store_objects` | 3.721 |
| `TestRecovery::test_router_serves_before_the_store_master_binds` | 3.696 |
| `TestRecovery::test_public_store_coverage_and_gap_metrics_follow_events` | 8.702 |
| `TestRecovery::test_router_restart_has_no_store_inventory_replay` | 6.874 |
| `TestRecovery::test_last_worker_detach_retains_only_within_idle_ttl[brief-detach]` | 5.199 |
| `TestRecovery::test_last_worker_detach_retains_only_within_idle_ttl[expired-detach]` | 19.214 |
| `TestPrefillDecode::test_store_changes_prefill_choice_and_decode_completes` | 4.775 |
| `TestPrefillDecode::test_store_restored_decode_kv_still_reserves_gpu_capacity` | 4.738 |
| `TestPrefillDecode::test_nixl_pull_keeps_decode_rotation_with_matching_store_objects` | 4.657 |

## Historical assertion-sensitivity controls

A private LoRA namespace leak passed the previous weaker scenario and failed
the strengthened same-base-hash negative at credit 38 versus expected 0.
A separate Decode event-suppression control passed the previous single-choice
scenario and failed the strengthened Decode selection assertion. These are
historical private mutations, not product defects or part of the timings above.

Reproduce with [README.md](README.md#run-and-measure). JUnit and phase logs retain
raw measurements. [REAL_SCENARIOS.md](REAL_SCENARIOS.md) describes the current
two physical smoke checks and mock coverage boundaries. L4 remains unverified.
