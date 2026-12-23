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
cases use `timing_sensitive` and a debug-only 5-second test TTL.

## Scenarios and examples

Prompts normally contain 65 tokens with 16-token cache chunks. Unless a case
explicitly changes load, candidates are idle. Expected integer Router credits
are fixed from GPU / RAM / disk weights of 1 / 0.6 / 0.3.

| Group | Small scenarios | Simple example and assertion |
| --- | --- | --- |
| Discovery | Reported access; subscription disabled; missing or invalid layout; operator precedence; access removal and return | Manual pool binding overrides a different automatic report. Manual-only bindings, first grants and changed pool reports retain local GPU credit and require fresh Store evidence. |
| Placement | Cold GPU; GPU versus Store; overlap; active load | A's 64-token RAM prefix credits 38 versus B's 32-token GPU prefix. Downgrade A to disk and B wins. GPU 32 plus overlapping RAM 64 credits 51, without double counting. |
| Completeness | Incomplete/full block request boundaries; missing shards; early/middle/late gaps; hybrid checkpoint; block-interior restore | A chunk with two required objects gives no complete credit until both arrive. Shard revocation, joint hybrid boundaries, coarse Store chunks and sliding-window tails must respect the actual restore contract. |
| Media | RAM; disk; mixed shards with capability on/off; RAM after disk | Independent RAM/disk copies survive removal of the other medium. Four chunks `[disk, RAM, RAM, RAM]` credit 33; `[RAM, disk, disk, disk]` credit 24. |
| Isolation | Backend; tenant; model object prefix; real two-rank DP; LoRA namespace | Only rank 0 has the target Store binding. On Store removal, rank 1's shorter GPU prefix wins. Adapter-only objects carrying base hashes must not credit base requests; held rank 0 makes rank 1's negative Store evidence explicit. |
| Invalidation | Object removal; tenant clear; unrelated clear; local fallback | Delete Store coverage through token 64 and preserve the valid 16-token local prefix. Clearing another tenant or backend changes neither; new writes after clear and same-batch ordering rebuild the correct prefix. |
| Recovery | Sequence gap; malformed/trailing bytes; disconnect/reconnect; Router restart; worker idle TTL | After losing event history, old objects get zero credit. New writes restore credit without a tenant clear. Local GPU hits survive stream resets. Fresh-instance replacement and the last shared binding determine idle retention; public coverage and gap metrics track transitions. |
| P/D | Prefill choice; Decode Store tie-break; GPU reservation and release | Store credit changes Prefill selection; matching Decode Store objects leave NIXL-pull rotation unchanged. Cold equal-load Decode choices rotate; after Store writes, two consecutive drained requests select the Store-backed Decode, reserve the full logical context, and release it after completion. |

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

## Real-worker coverage

[REAL_SCENARIOS.md](REAL_SCENARIOS.md) maps the routing checks and the two retained
[physical smoke cases](../mooncake_store_real/README.md): full/full same model
with a full-block boundary/control, and hybrid/hybrid same model with incomplete
input, checkpoint loss and recovery.

One job allocates two L4 GPUs: A on the first allocated device, B on the second,
TP=1 each. Each case starts its own real Master and vLLM engines. The broader
different-model real matrix was removed to reduce startup cost. The 65 CPU
cases retain routing-rule coverage; they do not replace physical transfer,
actual tensor layout or generated-output checks.

The full/hybrid model-prefix negative uses identical token hashes. For a hybrid
receiver, foreign attention plus own state gets zero credit; own attention plus
foreign state also gets zero. Complete own-model objects give 38, removal gives
zero and genuine matching event writes rebuild 38.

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

Exact per-request regular credit and native local-event ACKs currently use
centralized parsers in `runtime.py`, because there is no public endpoint for
those observations. A missing log observation fails explicitly. Disconnect
invalidation instead waits on public `stream_reset` and credit observations.
Disabled subscription is checked with a bounded negative XPUB handshake poll.

This Python suite does **not** exercise the exact interleaving where a pool is
withdrawn between lookup and commit while local GPU hits remain valid.
Related regression coverage is explicit:

- The pool-specific Rust test
  [`store_revocation_preserves_local_prefill_and_decode_occupancy`](../../../../../src/policies/kv_aware/tests/mooncake_store.rs)
  checks Store-proof revocation, local fallback and occupancy.
- The debugger-controlled native-worker tests
  [`test_revocation_between_lookup_and_reservation` and `test_disconnect_between_credit_pin_and_commit`](../../acc/test_kv_credit_revalidation.py)
  check lookup/reservation and pin/commit races. They do not substitute for a
  pool-specific Python race test.

The engine-plugin RPC retry and native gRPC discovery are also outside this
suite. Real Mooncake restore, backend-version compatibility, generated-token
correctness and inference performance require the matching real connector
and topology.

## Idle-lifetime measurement

The `timing_sensitive` cases set
`VLLM_ROUTER_TEST_MOONCAKE_IDLE_TTL_SECS=5` on the child Router.
Only debug binaries read this bounded test override (1 through 60 seconds).
An unset override preserves 60 seconds; release binaries never read it.

The brief-detach case waits 0.5 seconds. The expired case waits 7 seconds
while another worker still binds the pool, proving that retention outlives
the configured test TTL while active. After the last detach, it polls the
public visible-pool gauge for retirement within 10 seconds.
A replacement worker is prepared before the last detach, so process startup
does not consume the brief-retention window. It gets a fresh identity,
publisher topic and URL.

The supplied-instant Rust tests
`configured_idle_ttl_controls_retirement_boundary` and
`idle_pool_retirement_fences_only_the_expired_projection` verify the short
boundary and the unchanged 60-second default without wall-clock waits.
`-m "not timing_sensitive"` still excludes both process-level idle cases.
