# Mooncake Store mock functional acceptance

These cases exercise a real Router process, cold HTTP worker mocks, and the
Mooncake Master's three-frame ZMQ / MessagePack event protocol. They need no
GPU, model download, vLLM engine, Mooncake server, or Python Router extension.

Worker responses deliberately report **zero actual cached tokens** and never
warm caches while serving requests. Assertions check Router credit and actual
dispatch separately. They do not establish physical KV transfer or engine hits.

## Run and measure

Build the Router and install the existing CPU acceptance dependencies:

```bash
cargo build --locked --bin vllm-router
python -m pip install -r .buildkite/requirements/kv-reliability.txt
export ROUTER_BIN="$PWD/target/debug/vllm-router"

python -m pytest \
  --confcutdir=tests/python/e2e/function/mooncake_store \
  tests/python/e2e/function/mooncake_store -v \
  --durations=0 --durations-min=0 \
  --junitxml=mooncake-store-junit.xml
```

The isolated confcutdir avoids unrelated GPU and Python-extension fixtures.
Each JUnit testcase time includes setup, call, and teardown; pytest's duration
report also exposes the phases separately. Build and installation time are
outside the measured pytest run.

The latest measured run and every testcase duration are recorded in
[TIMINGS.md](TIMINGS.md).

There is intentionally no CI pipeline edit or `ready` mark in this PR.
Measure the scenarios first, then decide their CI placement. To measure the
shorter cases separately, use `-m "not timing_sensitive"`; the two idle-lifetime
cases use `timing_sensitive` and intentionally wait 4 and 65 seconds.

## Scenarios and examples

Prompts normally contain 65 tokens with 16-token cache chunks. Unless a case
explicitly changes load, candidates are idle. Expected integer Router credits
are fixed from GPU / RAM / disk weights of 1 / 0.6 / 0.3.

| Group | Small scenarios | Simple example and assertion |
| --- | --- | --- |
| Discovery | Reported access; subscription disabled; missing or invalid layout; operator precedence; access removal and return | Manual pool binding overrides a different automatic report. A Store report disappearing leaves A's 16-token GPU credit intact. |
| Placement | Cold GPU; GPU versus Store; overlap; active load | A's 64-token RAM prefix credits 38 versus B's 32-token GPU prefix. Downgrade A to disk and B wins. GPU 32 plus overlapping RAM 64 credits 51, without double counting. |
| Completeness | Incomplete/full block request boundaries; missing shards; early/middle/late gaps; hybrid checkpoint; block-interior restore | A chunk with two required objects gives no complete credit until both arrive. A hybrid attention prefix cannot restore without its exact checkpoint. |
| Media | RAM; disk; mixed shards with capability on/off; RAM after disk | Four chunks `[disk, RAM, RAM, RAM]` credit 33, while `[RAM, disk, disk, disk]` credit 24. |
| Isolation | Backend; tenant; model object prefix; real two-rank DP; LoRA namespace | Only rank 0 has the target Store binding. On Store removal, rank 1's shorter GPU prefix wins. Adapter objects must not credit base-model requests. |
| Invalidation | Object removal; tenant clear; unrelated clear; local fallback | Delete Store coverage through token 64 and preserve the valid 16-token local prefix. Clearing another tenant changes neither. |
| Recovery | Sequence gap; malformed/trailing bytes; disconnect/reconnect; Router restart; worker idle TTL | After losing event history, old objects get zero credit. New writes restore credit without a tenant clear. A pool survives a brief detach but expires after 60 seconds idle. |
| P/D | Prefill choice; Decode Store tie-break; GPU reservation and release | Store credit changes Prefill selection. Cold equal-load Decode choices rotate; after Store writes, two consecutive drained requests select the Store-backed Decode, reserve the full logical context, and release it after completion. |

The request-boundary checks use two classes: **incomplete block** (23 tokens)
and **full blocks** (32 tokens), with a 16-token chunk size. Both start with
the same two complete Store chunks. A 33-token control request first proves
that both chunks earn 19 weighted tokens of credit. A 23-token request can
reuse only the first 16-token chunk; a 32-token request must recompute its
final token and also credits only the first chunk. Both boundary requests
therefore earn 9 weighted tokens, without rounding up or counting the final
block in full.

The Decode Store selection case explicitly uses `--kv-connector mooncake`.
NIXL pull intentionally gives the Prefill handoff precedence and excludes
Decode Store credit. The cold control verifies rotating equal-load choices;
two consecutive Store-backed choices then distinguish Store selection from
that rotation. The case checks routing and logical GPU reservation only.

## Planned real-worker coverage

[REAL_SCENARIOS.md](REAL_SCENARIOS.md) records five requested follow-up groups:
full/full with the same or different models, hybrid/full in both directions,
and hybrid/hybrid with the same or different models. The resource target is
one job with two L4 GPUs, one GPU per worker.

This is an unimplemented real-worker design, separate from the 42 passing
mock cases and their recorded timings. Model compatibility, actual transfers,
L4 memory usage and scenario durations still require real execution.

## Synchronization and limits

Every Store update is followed by a separate batch containing a new control
prefix owned by another mock worker/rank. A public request must observe that
prefix's expected credit and destination before the test checks earlier changes,
including removals. Using the next batch acknowledges all pool projections,
regardless of the order in which the adapter visits them.
This avoids fixed event-application sleeps, accidental cache warming, and
single lucky selections on a cold tie.

The mock Store has no replay service or inventory API. Restart tests therefore
require new writes. Tests retain Router logs and request observations in pytest's
temporary directory; use `--basetemp=/path/to/artifacts` to choose its location.

This suite covers HTTP routing and HTTP P/D dispatch. The engine-plugin RPC
retry, native gRPC discovery, and exact lookup-to-commit revocation race have
existing Python/Rust or debugger tests elsewhere; they are not simulated as
successful engine behavior here. Real Mooncake restore, backend-version
compatibility, generated-token correctness, and inference performance still
require the matching real connector and topology.
