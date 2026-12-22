# Proposed real Mooncake Store acceptance matrix

Status: design only. These groups are not implemented or included in the 42
passing mock cases in PR #753. Their runtime and L4 memory usage are unmeasured.

## Resource and deployment contract

- One job requests `l4_2`: two NVIDIA L4 GPUs.
- Worker A uses the first allocated GPU; worker B uses the second. TP=1 each.
- Two independent colocated inference workers, not Prefill/Decode roles.
- Use one real Router and a real Mooncake Master/data pool. Both workers use
  the same backend and isolated per-case tenant, with their actual model and
  Store lookup identities reported by the connector.
- Run groups serially; tear down only processes owned by the test between groups.
- Select supported, pinned worker/Store/model revisions before execution.
- Keep CI wiring deferred until actual setup, scenario and teardown durations
  have been measured, following the existing runtime-first task constraint.

## Five groups

| Group | Worker A | Worker B | Main expected behavior |
| --- | --- | --- | --- |
| Full / full, same model | Qwen/Qwen3-0.6B | Qwen/Qwen3-0.6B | A writes real KV; GPU-cold B restores it. Router weighted Store credit and engine external hits agree with the complete RAM prefix. |
| Full / full, different models | Qwen/Qwen3-0.6B | Qwen/Qwen2.5-0.5B-Instruct | A-only objects give B zero Store credit and zero external reuse. B completes using its own weights. B's own Store objects must subsequently give a positive restoration control. |
| Hybrid / full | Qwen/Qwen3.5-0.8B | Qwen/Qwen3-0.6B | Check both hybrid-to-full and full-to-hybrid isolation. The receiver cannot reuse the other model's objects; its own compatible objects restore successfully. |
| Hybrid / hybrid, same model | Qwen/Qwen3.5-0.8B | Qwen/Qwen3.5-0.8B | Complete attention objects and matching state checkpoints restore on cold B. Missing required checkpoints reduce reuse to an earlier complete boundary, or zero if none remains. Fresh real writes rebuild restoration. |
| Hybrid / hybrid, different models | Qwen/Qwen3.5-0.8B | Qwen/Qwen3.5-2B | Identical input token IDs do not make the weights or state layouts interchangeable. No cross-model Store credit or external reuse; each receiver must pass an own-model restoration control. |

The candidate full models have ordinary full attention. Both Qwen3.5 candidates
report linear-attention and full-attention layers in their model configs.
Actual connector compatibility is a prerequisite to validate, not a measured
result of this proposal. Use different real checkpoints for different-model
cases; changing only `served-model-name` does not establish weight isolation.

## Common test sequence and evidence

1. Start the real isolated Store, the two real workers and the Router. Confirm
   the actual model/cache identities, Store capabilities and live event subscription.
2. Use identical explicit token IDs valid for both vocabularies. Match the hash
   algorithm and seed. Compute usable boundaries from reported cache groups,
   Store chunks and final-token recomputation rules; do not assume 16-token
   chunks or a 65-token request for every hybrid model. Keep the two requested
   length classes: a full-block boundary and an incomplete block. Apply the
   final-token recomputation cap when calculating both expected restore lengths.
3. Establish a no-reuse output baseline for each actual model in a clean Store
   and GPU state before seeding the objects under test. Drain asynchronous writes
   before clearing the test's own isolated tenant. Compare a model with its own
   baseline, never compare outputs between different weights.
4. Seed on the sender only. Wait for actual Store writes and native Master
   events to be applied by the Router. Do not inject mock Store events.
5. Ensure the receiver's GPU prefix cache is cold. On the inspected vLLM 0.34.0
   stack, start the isolated test workers with `VLLM_SERVER_DEV_MODE=1` to expose
   the cache-reset API. `POST /reset_prefix_cache?reset_external=false` preserves
   external Store contents; require JSON `success: true` and confirm the Router
   applied the corresponding local cache invalidation. HTTP 200 alone is
   insufficient.
6. Exclude the warm sender from this probe's Router candidates while retaining
   the receiver's verified Store binding. Check the Router's actual weighted
   credit, not merely successful dispatch to the only eligible worker.
7. Record per-request engine external cached tokens and connector load bytes /
   errors. A positive claim needs actual restored KV on the GPU-cold receiver.
   A negative claim needs zero cross-model external reuse and a successful
   deterministic response matching that receiver model's clean baseline.
8. For every negative model/layout pair, seed the receiver's own Store objects,
   clear only its GPU prefix cache and repeat. Positive own-model restoration
   prevents a disabled or broken connector from passing an isolation test.
9. In the same-hybrid group, remove selected real state-checkpoint objects via
   the Store API and wait for native removal events. Recompute the expected
   earlier complete boundary. Clear receiver GPU state before every probe;
   recreate removed objects through real engine writes for the recovery check.
10. Save Router/worker/Master logs, per-request metrics and credit, full revision
    and model metadata, JUnit setup/call/teardown durations and peak GPU memory.

No real transfer, successful restoration, model compatibility, L4 capacity or
runtime result is claimed until these steps execute against the selected stack.

## Execution prerequisites

The existing CI image and GPU smokes use vLLM 0.30.0. Prepare a separate
compatible worker/Store stack and validate the transport supported by the L4
job before execution. The GPU-only cache-reset API described above was
inspected in vLLM 0.34.0; it must be checked for the exact selected image.
The worker image must include the actual Mooncake runtime, not only the
Python connector source. These prerequisites are not met merely by selecting
`l4_2` or by collecting a pytest case.

## Model architecture references

- https://huggingface.co/Qwen/Qwen3-0.6B/blob/main/config.json
- https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/blob/main/config.json
- https://huggingface.co/Qwen/Qwen3.5-0.8B/blob/main/config.json
- https://huggingface.co/Qwen/Qwen3.5-2B/blob/main/config.json
