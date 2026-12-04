# router_policy replay traces

## TraceLab (PD merged)

Merged case `runtime.trace_path` points at the TraceLab subset:

`tests/python/e2e/perf/router_policy/data/tracelab-ci-uniform-28.jsonl`

`tracelab-ci-uniform-28.jsonl` is eight Codex sessions (28 requests) from
`UW-SyFI/TraceLab` revision `7256bbf77e76d5cb83f4ddbd5ad31d8faee9dc7a`, file
`data/v0.0.2/syfi_coding_trace.jsonl.gz`.

Regenerate it with [`extract_tracelab.py`](extract_tracelab.py):

```bash
python tests/python/e2e/perf/router_policy/data/extract_tracelab.py syfi_coding_trace.jsonl.gz
```

The script checks the compressed source SHA-256 and the extracted file SHA-256.

## AgentX (PD disaggregated)

The three disaggregated scenarios share `agentx-l4-fanout-8x3.jsonl`, with eight
distinct source sessions and 24 source requests. The slice retains the original
subagent groups, source model names, token counts, hash IDs, and timing fields.

The source is the Apache-2.0 [SemiAnalysis AgentX 256k dataset](https://huggingface.co/datasets/semianalysisai/cc-traces-weka-062126-256k/tree/8fecd2fc56694469f758f0afbbb6335ad3043740),
file `traces.jsonl` at revision `8fecd2fc56694469f758f0afbbb6335ad3043740`.
AgentInfer 0.2.0 replays a prefix-priming call first in each session. Two
overlapping branches then reuse that prefix, exceeding the cache-aware
affinity threshold of 0.3. In each session, the two branches need about
89,600 to 100,600 distinct KV token slots if both are fully resident,
including their planned outputs. A 12 GiB Qwen3-4B BF16 KV pool has 87,376
slots per worker with 16-token blocks.

Each PD case uses `task-num=8`, `max-concurrency=[1]`, `max_inflight=2`, and
`gap_scale=0.002`. AgentInfer uses `replay_agentX.yaml` and sends hash snapshots
as token IDs through `/v1/completions`. Maximum input plus output is 64,619
tokens. Each of the 24 source requests is replayed once per policy, for
1,191,040 input tokens and 7,735 output tokens. AgentInfer assigns each
runtime session its own token hash namespace.

Each worker uses a 65,536-token context and 12 GiB of GPU KV cache. CI runs
2P2D on four L4 GPUs with vLLM 0.30.0 and NIXL.

Regenerate the committed subset with [`extract_agentx_ci.py`](extract_agentx_ci.py):

```bash
curl -fL -o agentx-source.jsonl \
  https://huggingface.co/datasets/semianalysisai/cc-traces-weka-062126-256k/resolve/8fecd2fc56694469f758f0afbbb6335ad3043740/traces.jsonl
python tests/python/e2e/perf/router_policy/data/extract_agentx_ci.py agentx-source.jsonl
```

The source SHA-256 is
`e39cd2ff3eba21d4a3664be51da743ac3d2149a1933898cafc7bfeac8147eeef`.
The output SHA-256 is
`178a94d83d844e43c51415a363a0dfefc2e53f9d74cc4a20d1395ed4ad095987`.
The extractor verifies both digests before writing the fixture. All three
PD cases check the output digest before GPU startup, normalizing CRLF to LF
without rewriting the file. Other content changes still fail verification.
Publication requires one runtime session per source session and exactly 24
requests that match the replay plan. Nightly uses the committed subset.

`TRACELAB_JSONL_URL` overrides only the merged TraceLab workload. It cannot
replace the pinned AgentX fixture or relax the PD session/request counts.
