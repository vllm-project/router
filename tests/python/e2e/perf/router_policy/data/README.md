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

The three disaggregated scenarios share `agentx-l4-6x6.jsonl`, the context-capped
AgentX subset in [PR #615's six-run 6x6 results](https://github.com/vllm-project/router/pull/615#issuecomment-7239155931).
It contains **six sessions with six direct calls each: 36 requests**.
Original token counts, hash IDs, and timing fields are retained.

The source is the Apache-2.0 [SemiAnalysis AgentX 256k dataset](https://huggingface.co/datasets/semianalysisai/cc-traces-weka-062126-256k/tree/8fecd2fc56694469f758f0afbbb6335ad3043740),
file `traces.jsonl` at revision `8fecd2fc56694469f758f0afbbb6335ad3043740`.
This is the context-capped 256k source used by the comment's L4-sized slice.

The extractor checks the first twelve top-level entries of each candidate
session. It requires local hash IDs, positive input, more than one output
token, valid hash-block counts, and at most 65,536 input plus output tokens
for every call, including nested subagent calls. It sorts the 57 eligible
sessions by total input tokens, breaking ties by session ID. The old 12x12
fixture used one-based ranks 5-8, 27-30, and 50-53. The 6x6 slice takes the
middle two sessions from each cohort (ranks 6-7, 28-29, and 51-52) and keeps
their first six turns. These sessions contain no subagent groups and expand
into exactly 36 model requests with AgentInfer 0.2.0. Maximum input plus output
is 58,174 tokens; total input and output are 1,275,264 and 36,817 tokens.

Each PD case uses `task-num=6`, `max-concurrency=[6]`, `max_inflight=1`, and
`gap_scale=0.002`. Requests within each session are serial, so observed request
concurrency can be below six. AgentInfer 0.2.0 uses `replay_agentX.yaml`
and sends hash snapshots as token IDs through `/v1/completions`.

Each worker uses a 65,536-token context and 12 GiB of GPU KV cache. CI runs
2P2D on four L4 GPUs with vLLM 0.30.0 and NIXL. Runtime on that CI lane remains
to be measured.

Regenerate the committed subset with [`extract_agentx_ci.py`](extract_agentx_ci.py):

```bash
curl -fL -o agentx-source.jsonl \
  https://huggingface.co/datasets/semianalysisai/cc-traces-weka-062126-256k/resolve/8fecd2fc56694469f758f0afbbb6335ad3043740/traces.jsonl
python tests/python/e2e/perf/router_policy/data/extract_agentx_ci.py agentx-source.jsonl
```

The source SHA-256 is
`e39cd2ff3eba21d4a3664be51da743ac3d2149a1933898cafc7bfeac8147eeef`.
The output SHA-256 is
`2a56b5de298c07542d82026b85b5f3fdebc838df070c80d534802c9cec1e6bee`.
The extractor verifies both digests before writing the fixture. All three
PD cases check the output digest before GPU startup, normalizing CRLF to LF
without rewriting the file. Other content changes still fail verification.
Publication requires
exactly six distinct source sessions and 36 matched requests. Nightly
uses the committed subset and does not download the full source. Reproduction
instructions and hashes live here and in the extractor; no manifest is needed.

`TRACELAB_JSONL_URL` overrides only the merged TraceLab workload. It cannot
replace the pinned AgentX fixture or relax the PD session/request counts.
