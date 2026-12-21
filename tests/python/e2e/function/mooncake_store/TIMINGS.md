# Recorded CPU scenario durations

One serial run on 2026-12-21. The test code is commit
`efc032f773268784bf3dd4824989ab1c7c74dbf0`, based on Router
`18f6a9701a39322cff12322c21d08ca4c5620545`. The timing report adds documentation
only; the tested Python source fingerprints are unchanged.

- Result: **40 passed**.
- Pytest session: **229.79 s**; complete Python process: **230.33 s**.
- CPU: Intel(R) Xeon(R) Gold 6133 CPU @ 2.50GHz, shared host, Docker quota of 4 CPUs and 4 GiB RAM.
- Python 3.11.2; pytest 9.2.0; Router debug profile, default build features.
- No GPU, model engine, model download, or real Mooncake service.
- Build and dependency installation are excluded. Each testcase includes its
  Router/worker startup, scenario, and teardown. These are test-suite timings,
  not inference latency or throughput measurements.

The 38 non-TTL cases sum to **152.24 s** of testcase time (median **3.71 s**).
That sum is extracted from this full run, not a separately measured filtered
pytest wall time. The 4 s and 65 s idle waits are deliberate product-boundary
checks and are marked `timing_sensitive`. No CI placement is selected yet.

## By large scenario

| Group | Cases | Total testcase seconds | Slowest case seconds |
| --- | ---: | ---: | ---: |
| Discovery | 8 | 32.20 | 6.18 |
| Placement | 3 | 12.12 | 4.21 |
| Completeness | 6 | 23.23 | 4.21 |
| Media | 6 | 22.57 | 3.95 |
| Isolation | 5 | 18.54 | 3.72 |
| Invalidation | 3 | 11.62 | 4.19 |
| Recovery | 7 | 99.89 | 68.97 |
| PrefillDecode | 2 | 9.03 | 4.78 |

## Each small scenario

| Case | Seconds including setup and teardown |
| --- | ---: |
| `TestDiscovery::test_reported_access_routes_a_cold_worker` | 3.671 |
| `TestDiscovery::test_disabled_subscription_preserves_local_hits` | 3.676 |
| `TestDiscovery::test_unverified_store_layout_keeps_local_hits[missing]` | 3.706 |
| `TestDiscovery::test_unverified_store_layout_keeps_local_hits[chunk_size]` | 3.865 |
| `TestDiscovery::test_unverified_store_layout_keeps_local_hits[prefix]` | 3.697 |
| `TestDiscovery::test_unverified_store_layout_keeps_local_hits[backend]` | 3.696 |
| `TestDiscovery::test_operator_binding_wins_over_discovery` | 3.700 |
| `TestDiscovery::test_store_report_removal_and_return_preserve_gpu_hits` | 6.185 |
| `TestPlacement::test_store_credit_competes_with_gpu_credit` | 4.211 |
| `TestPlacement::test_overlapping_gpu_and_store_pages_count_once` | 3.694 |
| `TestPlacement::test_load_can_outweigh_store_credit` | 4.213 |
| `TestCompleteness::test_all_required_shards_must_arrive` | 3.693 |
| `TestCompleteness::test_prefix_stops_at_missing_chunk[0-0]` | 3.711 |
| `TestCompleteness::test_prefix_stops_at_missing_chunk[1-9]` | 3.709 |
| `TestCompleteness::test_prefix_stops_at_missing_chunk[3-28]` | 3.708 |
| `TestCompleteness::test_hybrid_needs_an_exact_restore_checkpoint[whole-block]` | 4.210 |
| `TestCompleteness::test_hybrid_needs_an_exact_restore_checkpoint[block-interior]` | 4.195 |
| `TestMedia::test_ram_and_disk_have_distinct_credit[cpu-38]` | 3.684 |
| `TestMedia::test_ram_and_disk_have_distinct_credit[disk-19]` | 3.688 |
| `TestMedia::test_cross_media_shards_require_connector_support[False-0]` | 3.866 |
| `TestMedia::test_cross_media_shards_require_connector_support[True-19]` | 3.949 |
| `TestMedia::test_dense_attention_prices_each_tier_run[ram-after-disk]` | 3.687 |
| `TestMedia::test_dense_attention_prices_each_tier_run[disk-after-ram]` | 3.693 |
| `TestIsolation::test_other_tenant_or_backend_does_not_match[tenant_id]` | 3.719 |
| `TestIsolation::test_other_tenant_or_backend_does_not_match[backend_id]` | 3.717 |
| `TestIsolation::test_dp_rank_without_matching_access_gets_no_store_credit` | 3.721 |
| `TestIsolation::test_model_object_prefix_is_part_of_store_identity` | 3.696 |
| `TestIsolation::test_lora_store_objects_do_not_leak_into_base_requests` | 3.682 |
| `TestInvalidation::test_store_withdrawal_preserves_local_gpu_prefix[removed]` | 3.711 |
| `TestInvalidation::test_store_withdrawal_preserves_local_gpu_prefix[cleared]` | 3.712 |
| `TestInvalidation::test_clear_is_scoped_to_its_tenant` | 4.192 |
| `TestRecovery::test_bad_stream_discards_old_pages_and_fresh_writes_rebuild[gap]` | 3.874 |
| `TestRecovery::test_bad_stream_discards_old_pages_and_fresh_writes_rebuild[malformed]` | 3.711 |
| `TestRecovery::test_bad_stream_discards_old_pages_and_fresh_writes_rebuild[trailing-bytes]` | 3.724 |
| `TestRecovery::test_disconnect_invalidates_and_reconnect_accepts_new_writes` | 4.780 |
| `TestRecovery::test_router_restart_has_no_store_inventory_replay` | 6.861 |
| `TestRecovery::test_last_worker_detach_retains_only_within_idle_ttl[brief-detach]` | 7.969 |
| `TestRecovery::test_last_worker_detach_retains_only_within_idle_ttl[expired-detach]` | 68.973 |
| `TestPrefillDecode::test_store_changes_prefill_choice_and_decode_completes` | 4.784 |
| `TestPrefillDecode::test_store_restored_decode_kv_still_reserves_gpu_capacity` | 4.245 |

Reproduce with the command in [README.md](README.md#run-and-measure).
JUnit and phase-duration output are the raw measurement inputs.
