# Recorded CPU scenario durations

One updated serial run on 2026-12-21. The test code is commit
`98c6fa3a229ca3cd4a8d3e582fd31780c307912d`, based on Router
`18f6a9701a39322cff12322c21d08ca4c5620545`. The timing report adds documentation
only; the tested Python source fingerprints are unchanged.

- Result: **42 passed**.
- Pytest session: **238.57 s**; complete Python process: **239.13 s**.
- CPU: Intel(R) Xeon(R) Gold 6133 CPU @ 2.50GHz, shared host, Docker quota of 4 CPUs and 4 GiB RAM.
- Python 3.11.2; pytest 9.2.0; Router debug profile, default build features.
- No GPU, model engine, model download, or real Mooncake service.
- Build and dependency installation are excluded. Each testcase includes its
  Router/worker startup, scenario, and teardown. These are test-suite timings,
  not inference latency or throughput measurements.

The 40 non-TTL cases sum to **160.94 s** of testcase time (median **3.70 s**).
That sum is extracted from this full run, not a separately measured filtered
pytest wall time. The 4 s and 65 s idle waits are deliberate product-boundary
checks and are marked `timing_sensitive`. No CI placement is selected yet.

The added incomplete-block (23-token) and full-block (32-token) cases took
**3.691 s** and **3.687 s**, respectively, including startup and teardown.

## By large scenario

| Group | Cases | Total testcase seconds | Slowest case seconds |
| --- | ---: | ---: | ---: |
| Discovery | 8 | 32.81 | 6.18 |
| Placement | 3 | 13.08 | 5.20 |
| Completeness | 8 | 30.99 | 4.67 |
| Media | 6 | 22.26 | 3.86 |
| Isolation | 5 | 18.49 | 3.71 |
| Invalidation | 3 | 11.61 | 4.18 |
| Recovery | 7 | 99.56 | 68.96 |
| PrefillDecode | 2 | 9.05 | 4.78 |

## Each small scenario

| Case | Seconds including setup and teardown |
| --- | ---: |
| `TestDiscovery::test_reported_access_routes_a_cold_worker` | 3.671 |
| `TestDiscovery::test_disabled_subscription_preserves_local_hits` | 3.675 |
| `TestDiscovery::test_unverified_store_layout_keeps_local_hits[missing]` | 3.987 |
| `TestDiscovery::test_unverified_store_layout_keeps_local_hits[chunk_size]` | 3.699 |
| `TestDiscovery::test_unverified_store_layout_keeps_local_hits[prefix]` | 3.694 |
| `TestDiscovery::test_unverified_store_layout_keeps_local_hits[backend]` | 3.693 |
| `TestDiscovery::test_operator_binding_wins_over_discovery` | 4.208 |
| `TestDiscovery::test_store_report_removal_and_return_preserve_gpu_hits` | 6.184 |
| `TestPlacement::test_store_credit_competes_with_gpu_credit` | 5.195 |
| `TestPlacement::test_overlapping_gpu_and_store_pages_count_once` | 3.688 |
| `TestPlacement::test_load_can_outweigh_store_credit` | 4.196 |
| `TestCompleteness::test_request_length_respects_store_block_boundary[incomplete-block]` | 3.691 |
| `TestCompleteness::test_request_length_respects_store_block_boundary[full-block]` | 3.687 |
| `TestCompleteness::test_all_required_shards_must_arrive` | 4.131 |
| `TestCompleteness::test_prefix_stops_at_missing_chunk[0-0]` | 3.706 |
| `TestCompleteness::test_prefix_stops_at_missing_chunk[1-9]` | 3.703 |
| `TestCompleteness::test_prefix_stops_at_missing_chunk[3-28]` | 3.701 |
| `TestCompleteness::test_hybrid_needs_an_exact_restore_checkpoint[whole-block]` | 3.702 |
| `TestCompleteness::test_hybrid_needs_an_exact_restore_checkpoint[block-interior]` | 4.667 |
| `TestMedia::test_ram_and_disk_have_distinct_credit[cpu-38]` | 3.681 |
| `TestMedia::test_ram_and_disk_have_distinct_credit[disk-19]` | 3.685 |
| `TestMedia::test_cross_media_shards_require_connector_support[False-0]` | 3.858 |
| `TestMedia::test_cross_media_shards_require_connector_support[True-19]` | 3.684 |
| `TestMedia::test_dense_attention_prices_each_tier_run[ram-after-disk]` | 3.680 |
| `TestMedia::test_dense_attention_prices_each_tier_run[disk-after-ram]` | 3.676 |
| `TestIsolation::test_other_tenant_or_backend_does_not_match[tenant_id]` | 3.700 |
| `TestIsolation::test_other_tenant_or_backend_does_not_match[backend_id]` | 3.692 |
| `TestIsolation::test_dp_rank_without_matching_access_gets_no_store_credit` | 3.713 |
| `TestIsolation::test_model_object_prefix_is_part_of_store_identity` | 3.695 |
| `TestIsolation::test_lora_store_objects_do_not_leak_into_base_requests` | 3.687 |
| `TestInvalidation::test_store_withdrawal_preserves_local_gpu_prefix[removed]` | 3.722 |
| `TestInvalidation::test_store_withdrawal_preserves_local_gpu_prefix[cleared]` | 3.710 |
| `TestInvalidation::test_clear_is_scoped_to_its_tenant` | 4.182 |
| `TestRecovery::test_bad_stream_discards_old_pages_and_fresh_writes_rebuild[gap]` | 3.656 |
| `TestRecovery::test_bad_stream_discards_old_pages_and_fresh_writes_rebuild[malformed]` | 3.704 |
| `TestRecovery::test_bad_stream_discards_old_pages_and_fresh_writes_rebuild[trailing-bytes]` | 3.703 |
| `TestRecovery::test_disconnect_invalidates_and_reconnect_accepts_new_writes` | 4.723 |
| `TestRecovery::test_router_restart_has_no_store_inventory_replay` | 6.859 |
| `TestRecovery::test_last_worker_detach_retains_only_within_idle_ttl[brief-detach]` | 7.962 |
| `TestRecovery::test_last_worker_detach_retains_only_within_idle_ttl[expired-detach]` | 68.958 |
| `TestPrefillDecode::test_store_changes_prefill_choice_and_decode_completes` | 4.780 |
| `TestPrefillDecode::test_store_restored_decode_kv_still_reserves_gpu_capacity` | 4.267 |

Reproduce with the command in [README.md](README.md#run-and-measure).
JUnit and phase-duration output are the raw measurement inputs.
