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

The original cache-aware and KV-aware scenarios share `agentx-l4-pd-decode-c8.jsonl`, with 16
distinct source sessions and 34 source requests. The slice retains the original
requests, source model names, token counts, hash IDs, and timing fields.

The source is the Apache-2.0 [SemiAnalysis AgentX 256k dataset](https://huggingface.co/datasets/semianalysisai/cc-traces-weka-062126-256k/tree/8fecd2fc56694469f758f0afbbb6335ad3043740),
file `traces.jsonl` at revision `8fecd2fc56694469f758f0afbbb6335ad3043740`.
The replay uses AgentInfer 0.2.0 and sample seed `4773` to order two waves of
eight sessions. Each wave starts one long fan-out session and seven short
two-request sessions together. The second wave starts when all sessions in
the first wave finish, with no added delay.

In each fan-out session, two branches with long outputs reuse the priming
call's prefix. Sharing that prefix on one Decode worker uses a combined
87,040 prompt tokens in the first wave and 88,576 in the second. Including
the planned outputs raises the combined demand to 92,699 and 95,549 tokens.
Both exceed the expected 87,376 KV token slots per worker in a 12 GiB
Qwen3-4B BF16 pool with 16-token blocks. With one branch per Decode worker,
the block-aligned upper bound for one branch plus all seven short sessions
is 85,520 tokens in the first wave and 86,240 in the second.

Each original PD case uses `task-num=16`, `max-concurrency=[8]`, `max_inflight=2`,
`task_waves=true`, and `gap_scale=0.002`. AgentInfer uses `replay_agentX.yaml`
and sends hash snapshots as token IDs through `/v1/completions`. Maximum
input plus output is 62,714 tokens. Each of the 34 source requests is
replayed once per policy, for 402,624 input tokens and 19,148 output tokens.
AgentInfer assigns each runtime session its own token hash namespace.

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
`4df595c9edd1f2842d1d7af08f86e4c65bb4eb8b069ee3a0fe5bacdd07af3e68`.
The extractor verifies both digests before writing the fixture. Both original
PD cases check the output digest before GPU startup, normalizing CRLF to LF
without rewriting the file. Other content changes still fail verification.
Publication requires the planned sessions to match the two pinned waves, one
runtime session per source session, and exactly 34 requests that match the
replay plan. Nightly uses the committed subset.

`TRACELAB_JSONL_URL` overrides only the merged TraceLab workload. It cannot
replace the pinned AgentX fixture or relax the PD session/request counts.

## AgentX session prefixes for the L4 bypass pair

Both bypass cases use the first consecutive requests that fit a 65,536-token
context in each of [#579's eight sessions](https://github.com/vllm-project/router/pull/579#issuecomment-7827954727).
The source is the Apache-2.0 [SemiAnalysis AgentX dataset](https://huggingface.co/datasets/semianalysisai/cc-traces-weka-062126/tree/23f152f6f0f9399a85901b89a6458def0ef16729).
Stop each session before its first oversized request. Keep the original
timestamps, lengths and hash IDs. The retained counts are 1, 7, 1, 4, 5,
12, 7 and 1. The 38 requests contain 1,595,072 input and 11,226 output
tokens. The longest request needs 65,477 tokens. This shorter replay cannot
reproduce the full 191-request performance results.

To regenerate `agentx-l4-pd-bypass-c8.jsonl`, run the following in this directory
with the pinned source file `traces.jsonl`.

```python
import hashlib
import json
from itertools import takewhile
from pathlib import Path

with open("traces.jsonl", "rb") as source:
    lines = [line for i, line in enumerate(source, 1) if i in (34, 65, 104, 196, 263, 325, 355, 387)]
assert hashlib.sha256(b"".join(lines)).hexdigest() == "17a7f1cf062600a7478126e795ee74de455db3b8d0736b58646a70afb90d097c"
with Path("agentx-l4-pd-bypass-c8.jsonl").open("w", encoding="utf-8", newline="\n") as out:
    for line in lines:
        session = json.loads(line)
        fits = lambda r: r["in"] + r["out"] <= 65536
        session["requests"] = list(takewhile(fits, session["requests"]))
        print(json.dumps(session, separators=(",", ":")), file=out)
```
