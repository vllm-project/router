# Recorded CPU scenario durations

One updated serial run on 2026-12-22. The test code is commit
`aa8c73696022d486e91efb45e75d238104bbcafd`, based on Router
`18f6a9701a39322cff12322c21d08ca4c5620545`. The timing report adds documentation
only. Raw tested-source hashes were verified; the Python sources match the
committed blobs after CRLF/LF normalization.

- Result: **42 passed**.
- Pytest session: **238.55 s**; complete Python process: **239.10 s**.
- CPU: Intel(R) Xeon(R) Gold 6133 CPU @ 2.50GHz, shared host, Docker quota of 4 CPUs and 4 GiB RAM.
- Python 3.11.2; pytest 9.2.0; Router debug profile, default build features.
- No GPU, model engine, model download, or real Mooncake service.
- Build and dependency installation are excluded. Each testcase includes its
  Router/worker startup, scenario, and teardown. These are test-suite timings,
  not inference latency or throughput measurements.

The 40 non-TTL cases sum to **161.01 s** of testcase time (median **3.71 s**).
That sum is extracted from this full run, not a separately measured filtered
pytest wall time. The 4 s and 65 s idle waits are deliberate product-boundary
checks and are marked `timing_sensitive`. No CI placement is selected yet.

The added incomplete-block (23-token) and full-block (32-token) cases took
**3.687 s** and **3.920 s**, respectively, including startup and teardown.

## By large scenario

| Group | Cases | Total testcase seconds | Slowest case seconds |
| --- | ---: | ---: | ---: |
| Discovery | 8 | 32.47 | 6.16 |
| Placement | 3 | 12.08 | 4.20 |
| Completeness | 8 | 31.55 | 4.37 |
| Media | 6 | 22.10 | 3.69 |
| Isolation | 5 | 19.13 | 4.35 |
| Invalidation | 3 | 11.11 | 3.71 |
| Recovery | 7 | 99.95 | 68.96 |
| PrefillDecode | 2 | 9.52 | 4.78 |

## Each small scenario

| Case | Seconds including setup and teardown |
| --- | ---: |
| `TestDiscovery::test_reported_access_routes_a_cold_worker` | 3.665 |
| `TestDiscovery::test_disabled_subscription_preserves_local_hits` | 3.680 |
| `TestDiscovery::test_unverified_store_layout_keeps_local_hits[missing]` | 4.035 |
| `TestDiscovery::test_unverified_store_layout_keeps_local_hits[chunk_size]` | 3.830 |
| `TestDiscovery::test_unverified_store_layout_keeps_local_hits[prefix]` | 3.693 |
| `TestDiscovery::test_unverified_store_layout_keeps_local_hits[backend]` | 3.709 |
| `TestDiscovery::test_operator_binding_wins_over_discovery` | 3.699 |
| `TestDiscovery::test_store_report_removal_and_return_preserve_gpu_hits` | 6.158 |
| `TestPlacement::test_store_credit_competes_with_gpu_credit` | 4.196 |
| `TestPlacement::test_overlapping_gpu_and_store_pages_count_once` | 3.695 |
| `TestPlacement::test_load_can_outweigh_store_credit` | 4.194 |
| `TestCompleteness::test_request_length_respects_store_block_boundary[incomplete-block]` | 3.687 |
| `TestCompleteness::test_request_length_respects_store_block_boundary[full-block]` | 3.920 |
| `TestCompleteness::test_all_required_shards_must_arrive` | 3.697 |
| `TestCompleteness::test_prefix_stops_at_missing_chunk[0-0]` | 4.370 |
| `TestCompleteness::test_prefix_stops_at_missing_chunk[1-9]` | 4.273 |
| `TestCompleteness::test_prefix_stops_at_missing_chunk[3-28]` | 3.704 |
| `TestCompleteness::test_hybrid_needs_an_exact_restore_checkpoint[whole-block]` | 3.708 |
| `TestCompleteness::test_hybrid_needs_an_exact_restore_checkpoint[block-interior]` | 4.193 |
| `TestMedia::test_ram_and_disk_have_distinct_credit[cpu-38]` | 3.683 |
| `TestMedia::test_ram_and_disk_have_distinct_credit[disk-19]` | 3.686 |
| `TestMedia::test_cross_media_shards_require_connector_support[False-0]` | 3.682 |
| `TestMedia::test_cross_media_shards_require_connector_support[True-19]` | 3.680 |
| `TestMedia::test_dense_attention_prices_each_tier_run[ram-after-disk]` | 3.689 |
| `TestMedia::test_dense_attention_prices_each_tier_run[disk-after-ram]` | 3.679 |
| `TestIsolation::test_other_tenant_or_backend_does_not_match[tenant_id]` | 3.692 |
| `TestIsolation::test_other_tenant_or_backend_does_not_match[backend_id]` | 4.349 |
| `TestIsolation::test_dp_rank_without_matching_access_gets_no_store_credit` | 3.710 |
| `TestIsolation::test_model_object_prefix_is_part_of_store_identity` | 3.692 |
| `TestIsolation::test_lora_store_objects_do_not_leak_into_base_requests` | 3.687 |
| `TestInvalidation::test_store_withdrawal_preserves_local_gpu_prefix[removed]` | 3.706 |
| `TestInvalidation::test_store_withdrawal_preserves_local_gpu_prefix[cleared]` | 3.711 |
| `TestInvalidation::test_clear_is_scoped_to_its_tenant` | 3.695 |
| `TestRecovery::test_bad_stream_discards_old_pages_and_fresh_writes_rebuild[gap]` | 3.703 |
| `TestRecovery::test_bad_stream_discards_old_pages_and_fresh_writes_rebuild[malformed]` | 3.706 |
| `TestRecovery::test_bad_stream_discards_old_pages_and_fresh_writes_rebuild[trailing-bytes]` | 3.712 |
| `TestRecovery::test_disconnect_invalidates_and_reconnect_accepts_new_writes` | 5.058 |
| `TestRecovery::test_router_restart_has_no_store_inventory_replay` | 6.860 |
| `TestRecovery::test_last_worker_detach_retains_only_within_idle_ttl[brief-detach]` | 7.947 |
| `TestRecovery::test_last_worker_detach_retains_only_within_idle_ttl[expired-detach]` | 68.959 |
| `TestPrefillDecode::test_store_changes_prefill_choice_and_decode_completes` | 4.783 |
| `TestPrefillDecode::test_store_restored_decode_kv_still_reserves_gpu_capacity` | 4.738 |

Reproduce with the command in [README.md](README.md#run-and-measure).
JUnit and phase-duration output are the raw measurement inputs.

## Decode selection regression control

The revised Mooncake-mode case first verifies cold equal-load Decode rotation,
then requires two consecutive drained requests to choose the Store-backed
Decode. Each held request reserves the full 65-token logical GPU context and
releases all P/D reservations on completion. Mock bootstrap responses use the
Prefill workers' own ephemeral ports.

A separate private fault-injection run dropped every `decode@` Store object
event while preserving Prefill and control events. The previous test at
`28755151ef21faa298c8d17e03b48854e3907952` still passed (4.34 s). The revised
test failed at its Decode choice assertion (5.08 s), as expected; its normal
targeted run passed (5.27 s). These checks validate assertion sensitivity,
not physical KV transfer. They are separate from the serial full-suite timings.
