# Program scheduling

Program scheduling is an optional layer before native vLLM Router forwarding. It groups related requests into a long-lived Program, retains requests in a Router RequestPool when a backend has insufficient logical capacity, and protects reusable KV across short tool calls with Progress-TTL. Requests that do not carry the configured Program metadata continue through the existing request-level routing policy.

## Enablement

Library users configure Program scheduling through `RouterConfig.program_scheduling`. The standalone Rust and Python CLIs use `--enable-program-scheduling` as the explicit feature switch; `--program-scheduling-config-json` optionally overrides the default configuration and is rejected when the switch is absent. Individual scheduling fields are not exposed as separate CLI flags. The `program_scheduling_enable_key` field controls which requests opt in after the feature is enabled:

| Value | Behavior |
|---|---|
| `vllm_xargs.agentic_context` | Default. Only the canonical body object enables Program scheduling. |
| `auto` | Also accepts `agent_hint`, Claude Code Headers, Codex/OpenCode Headers, DeepSeek Harness Headers, and `x-session-id`. |

The default is a strict per-request opt-in contract, not a claim that existing agents already emit this field. Program scheduling can retain requests and change admission, pause, resume, and capacity accounting, so requests without the configured metadata must remain on the native request-level path. AgentInfer adapters and [replay transport](https://github.com/openJiuwen-ai/agent-infer/blob/f764c9a7c387eef632defa96fb3ccae6f654c0f9/agentinfer/agentbench/replay/transport.py#L198-L204) currently inject `vllm_xargs.agentic_context`; other harnesses need an equivalent integration. This follows the general pattern of Dynamo's [`nvext.agent_hints`](https://docs.nvidia.com/dynamo/dev/agents/agent-hints), which defines an extensible serving-hint envelope even though its documented [Claude Code, Codex, and OpenCode integrations](https://docs.nvidia.com/dynamo/dev/agents/agent-harnesses) primarily emit session headers. Deployments that intentionally want those identity-only compatibility inputs to opt in can select `auto`; the canonical context still has precedence when several sources are present.

```json
{
  "program_scheduling_enable_key": "vllm_xargs.agentic_context",
  "global_queue": true,
  "resume_order": "mru",
  "token_capacity_per_dp_rank": 266864,
  "metrics_interval_seconds": 1.0,
  "prefill_cost_model": {
    "intercept_seconds": 0.06600061907132926,
    "linear_seconds_per_1k_tokens": 0.05702024012166613,
    "quadratic_seconds_per_1k_tokens_squared": 0.0044057347937978475,
    "decode_throughput_alpha": 0.15
  },
  "decode_throughput_model": {
    "fixed_step_seconds": 0.010635218423115973,
    "batch_step_seconds_per_request": 0.0004192803698834784,
    "context_step_seconds_per_token": 1.420458414996201e-7
  }
}
```

`global_queue: true` is the recommended deployment mode. MRU/FCFS first try the previous Rank before considering cross-Rank placement under their capacity/headroom gates; TAO jointly selects eligible Program/Rank assignments within its budgets. MRU/FCFS also support strict Rank-local scheduling with `global_queue: false`. TAO requires `true`.

To adapt Program scheduling to a different model or hardware configuration, operators generally only need to recalibrate `prefill_cost_model` and `decode_throughput_model`. The [AgentInfer backend calibration README](https://github.com/openJiuwen-ai/agent-infer/blob/main/tools/calibration/README.md) describes how to measure these coefficients for the target deployment.

## Launch the Router

No file is required to enable Program scheduling with every default:

```bash
vllm-router \
  --worker-urls http://worker-0:8000 http://worker-1:8000 \
  --enable-program-scheduling
```

The enable flag selects `ProgramSchedulingConfig` with every field defaulted; omitting the flag disables Program scheduling. The JSON option is configuration only: pass it together with the enable flag for overrides, and the Router reports a configuration error if JSON is supplied without explicit enablement. The defaults use the Program-count guard because token capacity is unset and emit a calibration warning because the built-in performance coefficients are reference values. For a production deployment, save the calibrated configuration above as `program-scheduling.json`, compact it into one CLI argument, and start the Router with the backend API endpoints. One Worker URL may expose multiple internal DP Ranks; `--intra-node-data-parallel-size` is the number of internal Ranks behind each Worker URL.

Input-token counting defaults to `exact`. With `capacity_first_binding`,
eligible client token-ID prompts use the number of IDs after truncation
during Engine usage verification.
HTTP chat tokenization remains a separate opt-in. The supported compatibility
mode is `"token_count_mode": "estimated"`. See [Input-token facts](#input-token-facts)
for fallback behavior and diagnostics.

```bash
export PROGRAM_CONFIG_JSON="$(python -c \
  'import json,sys; print(json.dumps(json.load(open(sys.argv[1])), separators=(",", ":")))' \
  program-scheduling.json)"

vllm-router \
  --host 0.0.0.0 \
  --port 3001 \
  --worker-urls http://worker-0:8000 http://worker-1:8000 \
  --intra-node-data-parallel-size 2 \
  --policy consistent_hash \
  --prometheus-host 0.0.0.0 \
  --prometheus-port 29000 \
  --enable-program-scheduling \
  --program-scheduling-config-json "${PROGRAM_CONFIG_JSON}"
```

`--policy` remains the native request-level fallback for requests without Program identity. `binding_strategy` in `program-scheduling.json` independently selects the initial Rank for a new Program. After startup, verify that the diagnostics contain the expected number of concrete DP Ranks and fresh backend observations before sending production traffic.

With gRPC workers and `--policy kv_aware`, set `{"capacity_first_binding":true,"binding_strategy":"kv_aware"}` to delay the initial choice until a Rank has room. These options must be enabled together.
Sessions and nested tasks retain separate identities. Both regular Workers and PD decode Ranks use the same admission checks.
The policy scores a read-only candidate list. A stale choice consumes neither a seat nor a round-robin step.
On a later turn the Program reuses its valid placement and checks the new demand.
Unbound Programs wait by model pool. Each head scores the available ranks
independently. The Router rechecks capacity at commit, so concurrent selections
cannot spend the same slot. Bound Programs keep their existing resume order,
force-resume deadlines and segment limits. With `global_queue` enabled,
new heads join the same model queue as paused Programs. A colocated Program
at its segment limit yields when a new head of equal or higher priority
needs its seat and fits there.
A retained Decode seat also passes the growth check before replacing its
previous budget. A shorter turn cannot release KV still reported by the engine.
Set `capacity_first_binding` to `false` and use a legacy strategy to restore binding before queuing.

If no eligible rank can reuse any tokens, the Router chooses the rank with
the fewest active requests, breaking ties by remaining Prefill tokens.
A rank's active count is the larger of the gateway's in-flight count and
the worker's latest fresh running count. With reusable KV, the score is
remaining Prefill work plus new Prefill work, multiplied by the active
count after the new request joins.
KV-aware Program binding requires gRPC workers. Scoring uses the same
post-truncation token IDs as dispatch and does not reserve worker load.
If a registration changes during scoring, the Router retries placement.

```bash
curl -fsS http://127.0.0.1:3001/health
curl -fsS http://127.0.0.1:3001/scheduling/diagnostics | python -m json.tool
```

The diagnostics report `observation_age_seconds`, `observation_fresh`, and `capacity_accounting_source` for each target. Per-Program token facts are reported as `context_tokens`, `context_token_source`, `shadow_context_tokens`, and `context_token_fingerprint`; `estimated_context_tokens` is kept as a deprecated compatibility alias of `context_tokens` until consumers migrate. If a capacity observation is missing, stale (older than three polling intervals), or cannot produce a token estimate, scheduling preserves its existing Router-ledger fallback. The Router emits one `capacity_observation_fallback` warning when the source changes into a fallback state and one `capacity_observation_recovered` event when usable backend accounting returns; it does not repeat the same warning every polling interval.

At INFO level, Program scheduling logs committed `program_admit` and `program_pause` transitions plus `unexpected_cache_discontinuity` when an explicitly observed cache hit unexpectedly breaks within one placement. High-frequency `capacity_observation`, `cache_observation`, `ttl_armed`, `request_dispatch`, and `continuity_sample` events remain available at DEBUG. Their normal-path numerical data is also exposed through the `vllm_router_agent_aware_*` Prometheus metrics, including cache-miss impact, request intervals, armed TTL, explicit shared-prefix observations, and admission capacity snapshots. Metric labels are limited to target IDs and bounded enums.

Identity-free requests do not create Program state, enter RequestPool, or trigger Program backend polling. Existing `x-session-id` Consistent Hash routing therefore remains the fallback unless `auto` is explicitly configured.

## Configuration reference

All fields below belong to `program_scheduling`. Values omitted from the JSON object use the listed defaults.

| Parameter | Effective default (non-PD) | Effect on scheduling |
|---|---:|---|
| `program_scheduling_enable_key` | `vllm_xargs.agentic_context` | Selects which identity inputs opt a request into Program scheduling. The default accepts only canonical `vllm_xargs.agentic_context`; `auto` additionally accepts the documented `agent_hint` and framework Header schemas. |
| `binding_only` | `false` | Preserves Program identity and initial Program-to-Rank binding but bypasses RequestPool admission, Progress-TTL pause, and resume scheduling. This isolates the effect of Program affinity. |
| `global_queue` | `false` | When `false`, MRU/FCFS can resume a paused Program only on its bound Rank. TAO requires `true`. When `true`, MRU/FCFS prefer local resumes before cross-Rank placement, while TAO jointly selects eligible Program/Rank assignments. |
| `resume_order` | `mru` | `mru` and `fcfs` retain native ordering; `dp_admission_tao` lets DP decide admission directly. TAO requires `cache_aware` binding with both `global_queue: true` and `dynamic_token_capacity: true`. See [TAO admission](#tao-admission). |
| `cross_rank_headroom_ratio` | `1.2` | Controls MRU/FCFS cross-Rank migration conservatism. A destination must have at least the source Rank's free capacity plus this multiple of the Program's complete estimated context. It has no effect when `global_queue` is `false`. |
| `capacity_first_binding` | `false` | Enable only with `kv_aware` binding to rank targets that can admit the front turn. Incompatible with `binding_only`. |
| `binding_strategy` | `consistent_hash` | Selects the initial home Rank for each new Program generation. Supported values are `consistent_hash`, `program_round_robin`, `least_program_count`, `reasoning_token_balance`, `cache_aware`, and `kv_aware`. The last option requires `capacity_first_binding` and prepared KV inputs for KV scoring. |
| `hash_virtual_nodes` | `160` | Sets the number of virtual nodes used by `consistent_hash` initial binding. It has no effect on the other binding strategies. |
| `dynamic_token_capacity` | `false` | Opt into live per-rank engine block-headroom estimates. Omit static token capacity; missing or stale metrics defer new admissions. See Dynamic backend capacity below. |
| `token_capacity_per_dp_rank` | `null` | Supplies the logical KV-token capacity of each concrete DP Rank. A value enables token-based admission, growth reserve, capacity repair, and cross-Rank headroom checks; `null` falls back to the Program-count guard. `reasoning_token_balance` requires this value. The deprecated input alias `token_capacity_per_target` is accepted but is never emitted when the configuration is serialized. |
| `token_count_mode` | `exact` | During verification, capacity-first admission estimates eligible client ID prompts from the ID count after truncation. Other requests use the byte estimator. Apply prepared counts after matching Engine settlements. `estimated` is a supported compatibility override, not deprecated. `shadow` is an advanced diagnostic that keeps estimated decisions and records prepared counterfactuals even after verification. See [Input-token facts](#input-token-facts). |
| `token_count_model_pools` | `[]` | Model pools allowed to apply prepared exact counts. Empty allows every pool; entries may be plain model names (`model-a`) or internal pool keys (`program:model:model-a`, `program:all`, `program:fallback:unlabeled`). Unknown-looking entries are not validated against live pools, so check `vllm_router_agent_aware_context_token_fallbacks_total{reason="pool_not_allowed"}` after enabling. |
| `token_count_verification_settlements` | `1` | Matching Engine settlements a fingerprint needs before `exact` applies it (probation). Before verification, capacity-first admission estimates eligible client ID prompts from the truncated ID count. A mismatch revokes the class until Router restart. After correcting the mismatch, restart to begin fresh probation. `0` restores legacy trust-on-first-use. |
| `metrics_base_urls` | `{}` | Maps a Program target base URL to the HTTP `/metrics` endpoint of the same Engine/DP rank. Required for `grpc://` targets: without a mapping the target keeps reporting a missing observation, and a stale sample is never promoted to live capacity. Keys are matched literally against the configured target base URL, including any trailing slash; values must be `http(s)://` URLs (config validation rejects anything else). |
| `exact_text_endpoints` | `[]` | Text endpoints allowed to use a Router-tokenized exact count (for example `["/v1/chat/completions"]`). Only consulted when `token_count_mode` is not `estimated`; configuration validation rejects routes that are not `/v1/chat/completions` or `/v1/completions`, so a typo fails at startup instead of silently never matching. Enable it only after the Router renderer and tokenizer are verified equal to the Engine's; set `VLLM_ROUTER_TOKENIZER` to the deployed model directory, and watch `vllm_router_agent_aware_context_token_observation_delta_ratio` plus revocations for drift. |
| `max_active_programs_per_target` | `64` | Limits active Programs on one Rank as a coarse concurrency guard. It is the primary capacity guard when token capacity is absent and remains a count guard when token capacity is configured. Forced resume can bypass growth reserves, but must respect the active Program cap and immediate KV capacity in capacity-first and P/D scheduling. Legacy colocated scheduling can override the cap. |
| `metrics_interval_seconds` | `1.0` | Sets the backend metrics polling and periodic scheduling interval. It also defines observation freshness and the minimum residence used by parts of cross-Rank resume. |
| `admission_waiting_request_threshold` | `1` | Blocks ordinary admission or resume to a Rank when its native vLLM waiting-request count reaches this threshold. |
| `queue_timeout_seconds` | `600.0` | Sets the hard deadline from registration through dispatch. PD also applies it to stage queues, preparation and pre-output retries. The request-scoped `deadline_seconds` hint controls force-resume priority only. |
| `force_resume_timeout_seconds` | `300.0` | Sets the fallback and upper bound for the workload-derived force-resume deadline that prevents starvation. The actual deadline may be shorter based on queued work and measured request throughput. |
| `paused_retention_ttl_seconds` | `1800.0` | Releases an idle paused Program generation after this retention period so stale Program state and logical capacity do not persist indefinitely. |
| `shared_prefix_freshness_warmup_seconds` | `100.0` | Sets the shared-prefix observation lifetime before rolling statistics are mature, and acts as the fallback lifetime when the dynamic estimate cannot be computed. |
| `shared_prefix_freshness_kv_turnovers` | `2.0` | Scales the mature shared-prefix freshness interval by the estimated time required for this many whole-KV-pool turnovers. Larger values retain an observation longer and reduce prefix queries, but increase stale-observation risk. |
| `decode_buffer_tokens` | `100` | Adds an immediate output-growth allowance to a Program's private-token demand when the request does not provide `expected_output_length`. It affects admission, resume, and logical occupancy accounting. |
| `max_acting_ttl_seconds` | `10.0` | Caps automatic TTL selection. The rank-level fit is zero before its continuity window fills. A request-scoped `kv_retention_ttl_seconds` overrides automatic selection. |
| `high_watermark_ratio` | `1.0` | Multiplies token capacity to define when capacity repair starts pausing reasoning Programs. It must be greater than or equal to `low_watermark_ratio`. |
| `low_watermark_ratio` | `1.0` | Multiplies token capacity to define the admission/resume limit and the occupancy target of capacity repair. Lower values leave more free KV headroom. |
| `capacity_repair_policy` | `legacy` | Selects capacity-repair victim ordering. `legacy` preserves the original age/context heuristic. `retention_value` first releases observed candidates with the lowest applied-TTL value, calculated from remaining or last-applied TTL and cache-miss impact. Programs with no completed request have unknown value, not zero value: they sort after observed candidates and use legacy ordering within that group. They remain eligible if needed to reach the repair target. Legacy ordering is the deterministic tie-breaker for equal observed values. Both policies preserve the same watermarks and capacity-safety fallback. |
| `max_segment_rounds` | `14` | Caps the rolling estimate of protected continuous-service rounds. An idle Program that reaches this limit yields under local queue pressure and receives one-shot lower resume priority. |
| `stats_window_size` | `100` | Sets the fixed number of valid samples required before request-growth and continuity estimates become active, and bounds their rolling windows. Until then, growth reserve is zero and the rank-level fitted TTL is zero. In active mode a mature workflow prediction can supply the acting TTL. |
| `enable_batch_gain_admission` | `true` | Allows modeled decode batch gain to bypass only the continuous-growth reserve when it covers candidate recovery and continuity-loss costs. It never bypasses immediate capacity or Program-count limits. |
| `prefill_cost_model.intercept_seconds` | `0.06600061907132926` | Adds the fixed component of estimated cold-prefill cost used by TTL utility and batch-gain decisions. |
| `prefill_cost_model.linear_seconds_per_1k_tokens` | `0.05702024012166613` | Adds the linear cold-prefill cost for each 1K uncached prompt tokens. |
| `prefill_cost_model.quadratic_seconds_per_1k_tokens_squared` | `0.0044057347937978475` | Adds the quadratic cold-prefill cost for long uncached prompts. |
| `prefill_cost_model.decode_throughput_alpha` | `0.15` | Estimates the fraction of decode throughput retained while prefill is mixed into the batch. Lower values increase the cache-miss impact used by TTL and batch-gain decisions. |
| `decode_throughput_model.fixed_step_seconds` | `0.010635218423115973` | Sets the batch-independent decode-step latency in the throughput surface used to estimate admission batch gain. |
| `decode_throughput_model.batch_step_seconds_per_request` | `0.0004192803698834784` | Sets the additional decode-step latency contributed by each request in the batch. |
| `decode_throughput_model.context_step_seconds_per_token` | `1.420458414996201e-7` | Sets the additional decode-step latency contributed by each token in the sum of full Program contexts. |

For `max_active_programs_per_target` and `admission_waiting_request_threshold`, omitting the field or setting it to `0` uses the default shown above. With a waiting threshold of `0`, the gate stays active and blocks ordinary admission or resume to a Rank as soon as one backend request is waiting there.

## Canonical request metadata

The canonical contract is `vllm_xargs.agentic_context`. Identity semantics match AgentInfer EngineCore.
Agent and harness authors implementing workflow-conditioned return-time TTL should also follow the
[agent integration contract](agent-integration.md), which defines field stability, terminal signaling,
classification cardinality, and rollout validation.

```json
{
  "vllm_xargs": {
    "agentic_context": {
      "program_id": "task-a:researcher",
      "task_id": "task-a",
      "session_id": "session-a",
      "agent_id": "researcher",
      "parent_program_id": "task-a:lead",
      "root_program_id": "task-a:lead",
      "blocks_parent": false,
      "expected_resume": true,
      "agent_role": "subagent",
      "spawn_reason": "research",
      "request_id": "request-a",
      "step_id": 7,
      "priority": 10,
      "deadline_seconds": 30,
      "expected_output_length": 2048,
      "kv_retention_ttl_seconds": 5
    }
  }
}
```

`program_id` is stable for one Program generation. `parent_program_id` and `root_program_id` form a model-scoped parent forest that supports multi-level agent trees but does not grant scheduling privilege. An omitted first `step_id` becomes zero; a later omitted value becomes the previous observed value plus one.

On a `grpc://` pool the canonical `vllm_xargs.agentic_context` payload is accepted as router-plane metadata: the scheduler reads it before dispatch and the proto conversion does not forward it to the Engine. Header-based identity (Claude Code/Codex/DeepSeek Harness/generic schemas) works on both pool kinds.

`request_id`, `priority`, `deadline_seconds`, `expected_output_length`, and `kv_retention_ttl_seconds` are request-scoped. They are retained with exactly one RequestPool entry; dispatch transfers them only to that exact in-flight request, and completion or cancellation drops them. Priority affects resume ordering, deadline overrides the force-resume wait, expected output length replaces the default output allowance in capacity demand, and KV-retention TTL replaces the automatic acting TTL after that request completes.

## Input-token facts

Program admission, context-growth accounting, and Progress-TTL cost all consume one number: how many input tokens a request adds to a Program's context. Historically that number came from a byte estimator whose only input is the request text.

### Default and compatibility override

Leave token-count fields out of the deployment JSON to use
`exact`. Program scheduling itself stays disabled unless
explicitly enabled. In the colocated Prefill/Decode path, the default reuses
available token IDs, estimates during verification, and falls back when a
prepared count is unavailable or cannot be trusted. HTTP chat text still uses
the estimator unless its extra tokenization is explicitly enabled below.

The former configuration value `exact_when_verified` is accepted as an input
alias for `exact`. Serialized configuration, diagnostics, and the
`vllm_router_agent_aware_context_token_mode{mode="exact"}` metric use the new
name; update dashboards that selected the old mode label. Verification and
estimation fallback are unchanged by the rename.

This changes the previous `estimated` default for enabled Program deployments:
eligible token-ID prompts can change capacity-first admission from the first
request. Other prepared inputs can change admission after verification. The compatibility
override below preserves byte-estimated decisions.

To preserve byte-estimated admission decisions, use this compatibility override
with the Program scheduling enable flag (or merge it into the deployment JSON):

```json
{
  "token_count_mode": "estimated"
}
```

`estimated` remains supported and is not deprecated: it provides an explicit
compatibility override, and estimation is still the default mode's fallback.
There is no required `estimated` → `shadow` → exact rollout sequence. The
defaults require one matching Engine settlement, allow all eligible model
pools, and leave additional HTTP text tokenization disabled. These are
input-token overrides; capacity and performance calibration remain part of
the deployment configuration described above.

`context_token_source` reports `estimated`, `client_token_ids`, or
`prepared_token_ids`; the `fingerprint_unverified` fallback marks probation.
During probation, capacity-first admission in exact mode sizes eligible
client token-ID prompts using the number of IDs after truncation. The source
stays `estimated` until Engine verification succeeds. The short routing label
is excluded from byte-estimator training while admission uses this provisional
count. Revocation restores the byte estimate for pending requests.

### Available facts and optional HTTP chat tokenization

A prepared count exists for three request shapes:

- **Token-ID prompts** (`/v1/completions` with one integer `prompt` array) when the request sets `add_special_tokens: false`. The array *is* the Engine input, so its length is exact and no tokenizer runs. This applies on both the typed and the transparent HTTP path. When the request also sets `truncate_prompt_tokens: N`, the Engine keeps only the last N tokens, so the exact count is `min(len, N)`; an invalid limit falls back to the estimator.
- **gRPC chat/completions** where `EngineFrontend::prepare` already rendered and encoded the request. The same IDs are sent to the Engine, so admission reuses `tokenized.token_ids.len()` and no attempt re-encodes. For a gRPC completion with client IDs, capacity-first admission uses those truncated IDs during probation even if `add_special_tokens` is omitted.
- **HTTP chat** when the deployment lists the endpoint in `exact_text_endpoints` and `token_count_mode` is not `estimated`. The Router runs the same render + encode once per request before admission and includes the result as a prepared fact. This is a second tokenization that the Engine repeats, so it costs Router CPU (`vllm_router_agent_aware_token_prepare_seconds`, with `vllm_router_agent_aware_token_prepare_failures_total` for the fallback path) and it is only safe after the renderer/tokenizer equivalence below is verified. The count mirrors the Engine's left truncation, so `truncate_prompt_tokens` does not inflate it. Preparation is skipped for model pools excluded by `token_count_model_pools` and for requests without Program identity, so identity-free traffic never pays the second tokenization. Because the HTTP pool passes the Engine response through, a request with active tool calling (or `reasoning_effort`) can still be counted exactly: only the rendered prompt is needed here, while gRPC dispatch keeps its response-adapter checks.

Before enabling `exact_text_endpoints`, verify that the Router's rendering and tokenization equal the Engine's for the deployed model, template and chat options. `examples/render_count.rs` performs that check on CPU against a fixture of conversations with Engine-side counts (no GPU required); a mismatch is also visible at runtime as a non-zero `vllm_router_agent_aware_context_token_observation_delta_ratio` and as fingerprint revocations (`vllm_router_agent_aware_context_token_revocations_total`).

After that check, HTTP chat deployments can opt into the additional work with:

```json
{
  "token_count_mode": "exact",
  "exact_text_endpoints": ["/v1/chat/completions"]
}
```

Selecting exact mode alone does not enable this second tokenization. Ordinary
HTTP text requests without an enabled preparation path continue to estimate;
eligible token-ID and gRPC requests can reuse IDs that already exist.

### Advanced diagnostics and scope controls

Use `"token_count_mode": "shadow"` only when an optional observation period is
useful. It keeps estimated scheduling decisions indefinitely, even after a
fingerprint verifies, and records how prepared counts would change queued
front admissions. Counterfactuals use the same rank admission plan (count, low
watermark, growth reserve, and batch-gain); the results appear in
`vllm_router_agent_aware_context_token_shadow_total`. Shadow still prepares
facts and collects Engine usage, including the streaming usage handling below;
enabling HTTP text preparation in shadow has the same second-tokenization cost.

Other token-count fields are advanced overrides, not prerequisites for exact
counting. Use `token_count_model_pools` to limit rollout scope, increase
`token_count_verification_settlements` to require more matching observations,
and enable `exact_text_endpoints` only for the intended HTTP text path. Keep the
default verification threshold of `1` unless there is a deployment-specific
reason to change it; `0` bypasses probation. `metrics_base_urls` independently
maps gRPC targets to their Engine HTTP metrics endpoints for capacity accounting.

### Verification and settlement

Every prepared count carries a fingerprint of the token-equivalence inputs (request model, Router frontend asset overrides, template options, encode backend). Per-request identity, sampling knobs and credentials are excluded. At completion the Router compares the prepared count with Engine `prompt_tokens`:

- equal counts advance that fingerprint's probation. Once `token_count_verification_settlements` matches have accumulated, exact mode uses the verified source for later requests. With capacity-first admission, eligible client IDs already use their count during probation with the `estimated` source.
- any difference records `vllm_router_agent_aware_context_token_observation_delta_ratio`, revokes that fingerprint once, and returns its later requests to estimation **until the Router restarts**. There is no automatic cooldown or re-verification of revoked fingerprints in this implementation; later matching settlements do not restore trust or reinsert the fingerprint into the verified cache. After correcting the tokenizer/template mismatch, restart the Router to begin fresh probation. The revoked set is bounded; when it fills, that model pool falls back to estimation until restart while other pools keep their exact facts;
- an Engine-observed count may replace a trusted prepared context immediately when the Program has no other in-flight or retained attempt; estimated inputs and overlapping attempts keep the two-observation shrink confirmation.

The fingerprint includes `reasoning_effort` and `response_format`, which can change the rendered prompt. It covers Router-side configuration, not Engine version or target rank. All targets in an enabled model pool must use equivalent tokenizer assets, chat templates, and token-accounting behavior. A match on one rank does not establish equivalence for a heterogeneous pool; one mismatching rank revokes the shared fingerprint for the pool until restart. Keep exact HTTP tokenization disabled during mixed-version or mixed-template rollouts, or put those targets in separate model pools.

Revocation also replaces affected retained requests with their original byte estimates, including FIFO successors and all prepared fingerprints in a saturated pool. A committed admission that has not yet been claimed by `admit_front` returns to admission for a capacity recheck; a second check under the retention lock covers revocation between arrival-time resolution and enqueueing. Once `admit_front` claims an attempt, it is in flight and cannot be recalled by revocation, even if the transport has not sent it yet. Such attempts retain their dispatch facts and reconcile at settlement; queued successors and later arrivals use estimates. This leaves a small claim-to-send window and does not guarantee that every unsent request is rechecked.

On an HTTP pool the Router can only verify a prepared count when settlement sees Engine usage. For eligible streaming requests with an actual prepared count in exact or shadow mode whose client did not request `stream_options.include_usage`, the Router injects `include_usage: true` into the upstream request and strips only the final usage-only chunk (never an ordinary delta, even one that carries `usage: null`) for that client, so the fact can still be verified. During injection, any client-supplied `continuous_usage_stats` option is disabled upstream so ordinary content deltas do not gain usage; clients that explicitly request usage keep their original streaming options. If optional preparation fails or produces no usable count, no usage is injected or filtered. Error frames are preserved even when they carry usage. Filtering negotiates `Accept-Encoding: identity`; a backend that still sends encoded content is rejected with 502. The filter retains at most a 1 MiB partial SSE line; exceeding that bound fails the stream and increments `vllm_router_agent_aware_usage_filter_errors_total`.

If Engine prompt usage is absent or zero, settlement records `vllm_router_agent_aware_context_token_unobserved_total` without advancing verification. Zero is treated as missing evidence for context and TTL accounting too; it cannot clear a retained context reservation. Three consecutive **successful** settlements without positive prompt usage disable optional prepared facts for that model pool until restart: HTTP text preparation, injected usage, and filtering stop, and admissions use `usage_unavailable` estimates. An observed count resets an incomplete streak. On the regular HTTP Router, OpenAI chat and completions streams must reach `data: [DONE]` to count as successful, including transparent forwarding. Clean EOF after a partial answer is a failed settlement. Failed, cancelled, duplicate, and stale settlements do not advance the streak. An already disabled pool stays disabled even if a late response includes usage. Diagnostics expose `usage_unavailable_model_pools` and `usage_tracking_saturated`, alongside the `vllm_router_agent_aware_context_token_usage_unavailable` gauge. The tracking map holds at most 64 pools; overflow conservatively disables optional prepared facts globally until restart. In-flight work may finish after the breaker opens. Requests known to be unobservable use the estimator (`unobservable_stream` fallback). gRPC normally observes usage internally; if its Engine also repeatedly omits prompt information, the same fallback applies without changing gRPC's required request preparation.

Operational note: the `estimated` compatibility mode does not guarantee optimal scheduling performance. The tight-capacity E2E run showed estimated token facts plus Program scheduling can be **slower than no Program scheduling at all** (762.5 s vs 340.0 s wall) because false denials and forced resumes thrash; exact facts were faster than both (240.0 s). Measure under the deployment's token budget. Shadow can optionally quantify counterfactual decisions while retaining the estimator, but it is not a performance fallback or a required step before exact mode.

These settings govern colocated Program admission, context accounting, Progress-TTL cost, binding, migration and diagnostics. [P/D scheduling](pd-program-scheduling.md) counts prepared gRPC token IDs after truncation and explicit HTTP completion token IDs directly. Other HTTP P/D requests use the byte estimator.

Diagnostics expose the effective `token_count_mode`, `token_count_verification_settlements`, the model-pool and endpoint allowlists, the current revoked and verified fingerprint counts (excluding fingerprints still in probation), and per-pool saturation (`saturated_model_pools`), so an operator can see why exact mode fell back. Saturation also sets `vllm_router_agent_aware_context_token_pool_saturated{model_pool}` and the current revoked count is exported as `vllm_router_agent_aware_context_token_revoked_fingerprints`.

When the Router strips an injected usage frame, it removes the upstream `Content-Length` because the response body has changed; unfiltered streams retain their original length header. On gRPC, only the producer's Engine `prompt_info` can verify the input count. If it is absent, a synthetic prompt count in the client-visible usage frame cannot advance verification or calibrate the estimator. HTTP usage remains independent Engine evidence and is preserved for settlement.

Settlement follows the response's terminal state for Program-scoped requests on every transport: an error payload observed in the response (an HTTP/PD `200` body or SSE error frame, or a gRPC stream error frame) settles the attempt as failed, and a gRPC streaming attempt settles when the stream ends rather than at the response header. A gRPC streaming finish with `finish_reason="abort"` is recorded as an error, so the attempt settles as failed instead of succeeding on body EOF. A gRPC non-streaming attempt still settles at header time from the response status, using the producer-recorded Engine usage.

Exactness covers only the input IDs sent to the Engine. Future output length, the next tool-return time, physical KV occupancy, and future KV hits remain unknown, and an L0/L1 encoding-cache hit is never counted as an Engine KV hit or used to fill the logical shared-prefix deduction.

## Compatibility identity inputs

`auto` uses this strict precedence: canonical context, `agent_hint`, then one known Header schema. Claude Code uses `x-claude-code-session-id`, `x-claude-code-agent-id`, and `x-claude-code-parent-agent-id`; Codex/OpenCode uses `session-id` and `thread-id`; DeepSeek Harness (`dsh`) uses `x-deepseek-harness-session-id` (and may also send `x-deepseek-harness-user-id`, which is not part of Program identity); the generic schema uses `x-session-id`. Recognized schemas are not mixed. The DSH session header enables Program scheduling under `auto` and KV-aware affinity; standalone sticky, consistent-hash, and rendezvous-hash policies do not consume it.

For `agent_hint`, `session_id` becomes both Program ID and session ID, `task_id` remains absent, and `blocks_parent` defaults to true. A blocking hint requires `parent_session_id`. Explicit `expected_resume` always overrides the blocking-subagent default.

## Resume ordering and capacity

### TAO admission

For aggregated HTTP serving, select `resume_order: "dp_admission_tao"` with
`binding_strategy: "cache_aware"`, `dynamic_token_capacity: true` and
`global_queue: true`. Omit `token_capacity_per_dp_rank` and leave `binding_only`
disabled. See [the example configuration](../../examples/configs/program_dynamic_dp_admission.json).

Each scheduling pass prices at most 128 waiting Programs per model pool,
independently of the solver frontier limit. Up to 64 slots prioritize the earliest
overdue requests; the remaining slots rotate through the queue so infeasible
requests cannot permanently hide later candidates. Prefix pricing and option
storage are bounded by 128 times the eligible backend count; queue discovery
and sorting still depend on queue length. This is a work bound, not a tuned
throughput setting.

For each selected paused Program with a waiting model request, TAO estimates how many
input tokens match the prefix on each eligible backend in the same model pool.
Placing that request consumes its input length minus its estimated match on that
backend. The DP maximizes total estimated cached tokens, breaking ties by total
input tokens, subject to each backend's budget and one placement per Program.
An active Program returning within its TTL keeps its placement if its next
request fits. TAO uses KV headroom for admission and bypasses the native
per-target active-Program count and growth-reserve gates.

Within the selected batch, overdue requests are considered in earliest-deadline order. Each uses
its best-value currently feasible backend without exceeding its token budget;
an unplaceable overdue request does not block other work. The configured solver
then selects ordinary admissions from the remaining budget. Deadline expiry is
a scheduling priority, not a guarantee that an oversized request can be served.

The backend's cache configuration still supplies total reference capacity C.
The existing metrics converter supplies sampled free reference tokens F, with
the null-block correction. The router additionally retains each admitted but
unfinished request's frozen tree cost R (input tokens minus predicted prefix
hits). The budget is `max(0, F - sum(R))`, equivalently
`max(0, C - ((C - F) + sum(R)))`. Backend waiters keep their reservation across
scrapes; completion/cancellation releases the reservation, not observed occupancy.
Missing/invalid/stale required metrics block new admissions. Unexpired returning
placements use the same budget and keep their placement when the next turn fits.

This deliberately double-counts some KV already reflected in F. It is a
conservative experiment, not an exact per-request block allocator or an OOM
guarantee. Tree prediction errors and unreserved decode growth remain. A valid
zero-free sample still permits a zero-estimated-cost full prefix hit, as before;
unknown capacity does not. No arbitrary safety factor is introduced.

For this path, `/scheduling/diagnostics` reports:

- `token_capacity_source`: `vllm_usage_plus_reservations_tao`.
- `effective_token_capacity`: total backend reference capacity C (unchanged).
- `backend_available_tokens_at_observation`: F.
- `router_reasoning_reserved_tokens`: sum(R), router reservations only.
- `router_estimated_used_tokens`: C - F + sum(R), conservative combined charge.
- `dynamic_admission_headroom_tokens`: max(0, F - sum(R)).

The `tao_admission` INFO event also records backend unavailable tokens,
aggregate router reservations and the remaining budget after selection.

### Native ordering

Resume first selects expired force-resume deadlines, then larger request priorities. Within each equal force/priority cohort, a Program paused because it reached `max_segment_rounds` ranks behind other candidates. Rank-local ordering defaults to MRU and can be changed to FCFS, while cross-Rank candidates always use FCFS. Successful resume clears the one-shot yield marker. Priority and yield ordering only change selection order and never grant a new capacity bypass; established force-resume admission behavior remains unchanged.

With capacity-first admission, a new Program waits under its original queue timeout.
Only bound resumes use force-resume deadlines and segment yield.
In capacity-first mode, cancelling a queue head restores the next request’s own arrival time and deadline. Legacy queues keep the Program’s position and force-resume deadline on cancellation.

With capacity-first colocated admission, a returning turn keeps the larger
of its prompt and the retained context. Overlapping turns also keep the
larger output budget. Only growth must pass ordinary admission again,
including the backend queue threshold and growth reserve. The check replaces
the Program's own seat and reservation. A return that cannot fit releases
its idle seat and queues on the same binding so peers can make progress.
Live turns keep their reservations.

Acting Programs hold their seats until TTL expiry, terminal release or capacity repair. Waiting Programs never preempt in-flight work.

## Offline calibration models

The prefill and decode coefficients depend on the model, accelerator, parallel configuration, inference-engine version, and execution settings. Operators should measure them on the deployed backend rather than copying values calibrated for a different system. Follow the [AgentInfer backend calibration procedure](https://github.com/openJiuwen-ai/agent-infer/blob/main/tools/calibration/README.md), retain its fit-quality evidence, and copy the constrained coefficients from `calibration.json` into the Router configuration:

| AgentInfer `calibration.json` coefficient | Router field |
|---|---|
| `ttl_prefill_model_intercept_seconds` | `prefill_cost_model.intercept_seconds` |
| `ttl_prefill_model_linear_seconds_per_1k_tokens` | `prefill_cost_model.linear_seconds_per_1k_tokens` |
| `ttl_prefill_model_quadratic_seconds_per_1k_tokens_squared` | `prefill_cost_model.quadratic_seconds_per_1k_tokens_squared` |
| `decode_step_fixed_seconds` | `decode_throughput_model.fixed_step_seconds` |
| `decode_step_seconds_per_request` | `decode_throughput_model.batch_step_seconds_per_request` |
| `decode_step_seconds_per_context_token` | `decode_throughput_model.context_step_seconds_per_token` |

`prefill_cost_model.decode_throughput_alpha` represents retained decode throughput while prefill is mixed into the batch and is configured separately; the current cold-prefill and warm-prefix decode calibration artifact does not derive it.

The built-in values remain backward-compatible defaults. When Program scheduling is enabled with `binding_only: false` and one or more coefficient fields are omitted, startup emits `program_scheduling_reference_calibration`. The warning lists exactly which fields used defaults, reports the effective reference estimates (about `13.93` seconds for a 50,000-token cold prefill and `98.23` aggregate tokens/second for batch size 4 with 200,000 total context tokens when all reference defaults apply), and warns that a deployment mismatch can degrade scheduling decisions. Explicitly configuring all seven fields suppresses the warning; invalid explicit values remain configuration errors.

For `x = uncached_prompt_tokens / 1000`, the cold-prefill estimate is `prefill_seconds = intercept_seconds + linear_seconds_per_1k_tokens * x + quadratic_seconds_per_1k_tokens_squared * x^2`. Progress-TTL includes mixed-batch decode interference as `cache_miss_impact_seconds = prefill_seconds * (2 - decode_throughput_alpha)`.

Once the continuity window is full, the rank-level TTL fit considers durations up to `min(max_acting_ttl_seconds, cache_miss_impact_seconds)`. It fits the observed return intervals and selects the duration with the highest estimated utility. Zero is a candidate even when the upper bound is positive.

| `prefill_cost_model` field | Unit | Constraint | Default |
|---|---|---|---:|
| `intercept_seconds` | seconds | finite and >= 0 | `0.06600061907132926` |
| `linear_seconds_per_1k_tokens` | seconds per 1K uncached tokens | finite and >= 0 | `0.05702024012166613` |
| `quadratic_seconds_per_1k_tokens_squared` | seconds per squared 1K-token unit | finite and >= 0 | `0.0044057347937978475` |
| `decode_throughput_alpha` | retained decode-throughput ratio during prefill | finite and within `[0, 1]` | `0.15` |

For batch size `B` and the sum of full Program contexts `C`, aggregate decode throughput is `B / (fixed_step_seconds + batch_step_seconds_per_request * B + context_step_seconds_per_token * C)`. Full Program contexts are used even when Programs share prefixes because the fitted surface models execution cost rather than physical KV occupancy.

| `decode_throughput_model` field | Unit | Constraint | Default |
|---|---|---|---:|
| `fixed_step_seconds` | seconds per decode step | finite and > 0 | `0.010635218423115973` |
| `batch_step_seconds_per_request` | additional step seconds per batched request | finite and >= 0 | `0.0004192803698834784` |
| `context_step_seconds_per_token` | additional step seconds per total context token | finite and >= 0 | `1.420458414996201e-7` |

## Performance tuning workflow

Program scheduling improves an HBM-only deployment by retaining reusable Program KV across short tool calls while limiting how many Programs concurrently own logical capacity. Tune it as a sequence of controlled checks: first establish that the baseline has meaningful KV pressure, then verify that scheduling improves token-weighted cache reuse, and only then adjust admission if protection reduces useful backend concurrency too much.

For a step-by-step procedure and worked example, see the [Program tuning skill](../../.agents/skills/program-ttl-tuning/SKILL.md) and the [Ascend A3 case study](ascend-a3-deepseek-v4-flash.md).

### Establish a comparable pressure point

Use the same task population, concurrency, sampling settings, model, engine configuration, and DP layout for the baseline and candidate. Replay is preferred because it fixes request dependencies and tool-call intervals. For a live, non-replay comparison, confirm that the completed-task set and total input/output token counts remain close. A large workload difference makes job-completion time incomparable, although throughput can still be reported with that limitation.

Measure prompt-token reuse as `vllm:prompt_tokens_cached_total / vllm:prompt_tokens_total` from the backend metrics. These counters describe the cached portion of the prompt-token workload actually served. Do not substitute `vllm:prefix_cache_queries_total` and `vllm:prefix_cache_hits_total`, which describe prefix-cache lookup accounting and need not match end-to-end prompt-token accounting. If the native baseline already has nearly perfect token cache reuse, the experiment does not exercise the intended mechanism. Increase concurrency or reduce available KV capacity until eviction pressure is visible. A baseline around 80% token cache hit has been useful for controlled evaluation, but it is an experimental pressure point rather than a production target.

Check that the workload contains reuse opportunities before tuning the policy. From a replay `requests.jsonl`, compare completion-to-next-request intervals for each Program with the calibrated cold-prefill or cache-miss impact for its context size. Progress-TTL is most useful when many Programs return from tool calls before recomputing their context would have been cheaper. A workload dominated by long tool calls should naturally produce short or zero automatic TTLs and is primarily a non-regression case.

### Verify KV protection before tuning admission

First compare the baseline and candidate token cache-hit ratio. If it does not improve:

- Confirm that `vllm_router_agent_aware_request_interval_seconds` and `vllm_router_agent_aware_cache_miss_impact_seconds` describe the expected short-tool-call regime.
- Inspect `vllm_router_agent_aware_armed_ttl_seconds`. A predominance of zero TTLs can mean that the continuity window has not matured, the tool gaps are too long, or the prefill/decode calibration understates recomputation cost.
- Check `vllm_router_agent_aware_transitions_total` for TTL and `max_segment_yield` pauses. A Program that was not paused but returns with a very low cache hit should also produce `unexpected_cache_discontinuity`; that points to backend eviction or insufficient logical growth reserve rather than an overly short Router TTL.
- Compare `vllm_router_agent_aware_context_growth_tokens`, the observed shared-prefix tokens, and the configured capacity. Repeatedly exhausting the reserved growth segment before the next request can erase the expected continuity benefit.
- Use `binding_only: true` as an A/B diagnostic when necessary. It preserves Program-to-Rank affinity while bypassing RequestPool admission and Progress-TTL, separating affinity gains from admission/retention behavior.

Do not lengthen TTL or loosen fairness limits solely to increase cache hit. Validate that the retained KV reduces cold-prefill work and improves the end-to-end objective without starving other Programs.

### Diagnose throughput or job-completion regressions

If token cache hit improves but throughput and job completion time regress, admission is probably suppressing useful backend concurrency more than the avoided recomputation is worth. Inspect these signals together:

- `vllm_router_agent_aware_rank_queue_size` and `vllm_router_agent_aware_queue_wait_seconds` for Router-side retention;
- `vllm_router_agent_aware_rank_active_programs` for the admitted Program set;
- admission used, required, growth-reserve, capacity-pressure, and projected-pressure metrics for the committed decisions;
- backend running/waiting requests and `capacity_accounting_source` for each Rank;
- fitted decode throughput and cold-prefill coefficients for the exact model, accelerator, parallel layout, engine version, and serving configuration.

Common causes are an underestimated shared prefix, an oversized growth reserve, a token capacity that does not match one DP Rank, stale backend observations, or prefill/decode coefficients calibrated on a different deployment. Correct observation and calibration errors before changing watermarks or waiting gates. Then adjust one admission control at a time and repeat the same trace; simultaneous changes make cache-retention gains indistinguishable from concurrency changes.

Report absolute and relative results for job completion time, request throughput/latency, prompt-token cache hit, completed tasks, input/output tokens, cross-Rank migrations, queue-time distribution, and force-resume or maximum-segment-yield events. A higher cache-hit ratio by itself is an intermediate mechanism result, not sufficient evidence of an end-to-end improvement.

## Engine KV-control boundary

Progress-TTL currently protects KV indirectly by controlling request admission. Physical eviction, offload, and prefetch are not executed by this feature. A future Router-to-engine KV hint must receive explicit `accepted`, `rejected`, or `unsupported` feedback and an eventual `applied`, `failed`, or `expired` result. Router residency accounting must not change until the engine reports `applied`.

## Dynamic backend capacity (opt-in, aggregated HTTP)

Set `dynamic_token_capacity: true` and **omit** `token_capacity_per_dp_rank`.

Token capacity distinguishes an unrestricted target (static mode without a token
limit), a known token limit, and unavailable dynamic capacity. Unknown dynamic
capacity blocks admission and is represented as fully pressured for initial
binding; Cache-aware excludes unknown targets when a target with known capacity
exists, even if that known target currently requires queueing.
No Python launcher, fixed H200 budget, or new backend metric is required.
The Rust metrics provider reads each worker's `/metrics` every
`metrics_interval_seconds` (default 1 second). It selects the matching
`engine` label for each internal DP rank; it does not multiply by TP size or
sum ranks. Multiple models/duplicate series for the same rank are rejected as
ambiguous. An unlabelled metric is rank 0 only, never broadcast across DP ranks.

See `examples/configs/program_dynamic_dp_admission.json`.

### What is measured, and what is estimated

The required standard vLLM metrics are:

- `vllm:kv_cache_usage_perc{engine="..."}`: actual used fraction of the engine's
  shared block pool, not CUDA allocated-memory utilization.
- `vllm:cache_config_info{engine="...",kv_cache_size_tokens="...",num_gpu_blocks="..."} 1`:
  group-aware reference token capacity and physical pool size.

vLLM's `KVCacheManager.usage` calls `BlockPool.get_usage()`. For the inspected
engine this is `1 - free_blocks / (num_gpu_blocks - 1)`, with one null block
reserved. The Rust conversion is:

```
reference_free_tokens = floor((1 - usage) * reference_token_capacity
                              * (num_gpu_blocks - 1) / num_gpu_blocks)
```

TAO subtracts outstanding request reservations from the sampled free tokens, as
described under [TAO admission](#tao-admission). Dynamic MRU/FCFS instead track
positive occupancy charges since the scrape and also limit headroom by active
reasoning reservations. A logical release does not refund a charge made since
the last scrape. A scrape begun before an admission preserves the intervening
charge through the observation epoch.

This is a **reference-token headroom estimate**, not an exact hybrid-KV token
capacity or an OOM-prevention guarantee. The block pool responds to compression,
SWA block release, and linear-attention state allocation. However,
`kv_cache_size_tokens` is an equivalent capacity computed for the backend's
reference/max-length request layout, not a universal bytes-per-token constant.
Two sets of requests with the same total logical tokens can require different
numbers of blocks. Prefix hits, block rounding, in-flight decode and stats
publication latency also matter. The router estimates incremental KV use for a request from its predicted prefix match.
The engine's actual allocation also depends on request layout and block reuse.

### Failure behavior and diagnostics

Before the first valid sample, or if required metrics are missing/invalid,
new Program admissions wait. Samples older than the existing freshness rule
(`3 * metrics_interval_seconds`) also block new admissions. Already active
inference is not cancelled. Missing data does not trigger a zero-capacity
mass pause, and there is no silent static-capacity or Program-count fallback.
A force-resume deadline cannot bypass unknown or exhausted dynamic headroom.
Existing queue timeout behavior remains in effect. Poll freshness measures
HTTP observation time, not engine-side stats production time; a responding
API that republishes stale engine stats cannot be detected by these metrics.

For dynamic MRU/FCFS, inspect `/scheduling/diagnostics` per rank. TAO reports its own budget fields [above](#tao-admission).

- `token_capacity_source`: `vllm_block_headroom_estimate` or `backend_unavailable`.
- `backend_reference_token_capacity`: the backend's reference conversion scale.
- `backend_available_tokens_at_observation`: uncharged sampled equivalent headroom.
- `dynamic_admission_headroom_tokens`: remaining headroom after local charges.
- `effective_token_capacity`: current logical occupancy plus remaining headroom.
- `observation_age_seconds` and `observation_fresh`: scrape freshness.

Zero headroom is valid; absent headroom is unknown. Both stop positive-cost
admission. The default remains the previous static/count-only path. Supplying
both dynamic mode and static token capacity is a configuration error, as is
combining dynamic mode with `binding_only`.

Engine references:
- https://docs.vllm.ai/en/v0.32.0/api/vllm/v1/core/block_pool/
- https://docs.vllm.ai/en/v0.32.0/api/vllm/v1/core/kv_cache_utils/
- https://docs.vllm.ai/en/v0.32.0/api/vllm/v1/core/kv_cache_manager/


## Solver configuration

`dp_capacity_quantum` defaults to 512: ceil option token costs and floor per-target
capacities. Values remain unscaled.
`dp_state_budget` defaults to 50,000 frontier states. Supply a positive integer to override it or explicit JSON `null` for an unlimited frontier.
Exhaustion recomputes from the full candidate set with best-fit decreasing on raw
token costs and eligible targets. The cap applies to each solver invocation.
`resume_solver_strategy` is `dp` (default) or objective-ranked `greedy`. Use with
`resume_order=dp_admission_tao`. `greedy` is a solver
choice, not a replacement for the lifecycle scheduling policy.
Diagnostics expose all three fields.
`program_resume` supplements `program_admit` for activations with a recorded
pause reason, with `pause_elapsed_seconds`; first admission is not a resume.

## Workflow prediction profiles

Program scheduling can collect two independent workflow signals:

- Return-time prediction conditions completion-to-next-arrival intervals on
  stable workflow identity. Explicit terminal completions contribute
  `no_return`; TTL expiration and process shutdown remain censored.
- Output-length prediction conditions completion-token histograms on workflow,
  model pool, and profile role. The profile role uses
  `spawn_reason` (for example `planner`, `explorer`, `engineer`, `reviewer`, or
  `verifier`) and falls back to `agent_role` when no workflow stage is supplied.

Requests may supply `workflow_profile_id` and `profile_version` inside
`vllm_xargs.agentic_context`. These values select a compatible offline seed;
they are never metric labels. Both predictors always maintain a bounded online
overlay when `prediction_profile.mode` is `shadow` or `active`.
See [Agent integration for workflow TTL prediction](agent-integration.md) for
the complete agent-side metadata and lifecycle contract.

```json
{
  "prediction_profile": {
    "mode": "shadow",
    "profile_path": "/etc/vllm-router/workflow-profile.json",
    "snapshot_path": "/var/lib/vllm-router/workflow-profile-online.json",
    "snapshot_interval_seconds": 60,
    "prior_weight": 1.0,
    "max_keys": 4096,
    "return_time_bucket_bounds_seconds": [1, 2, 5, 10],
    "return_time_min_support": 20,
    "return_time_horizon_seconds": 5,
    "step_bucket_size": 4,
    "output_length_bucket_bounds_tokens": [32, 64, 128, 256, 512, 1024],
    "output_length_quantile": 0.95,
    "output_length_min_support": 100,
    "output_length_tail_samples": 5,
    "stability_window_size": 100,
    "stability_tolerance": 0.15
  }
}
```

All thresholds and bucket boundaries are configuration, not hard-coded policy.
An exact state with insufficient support backs off through role/model/global
profiles. Output maturity additionally requires enough tail observations and a
stable recent window. Explicit `expected_output_length` and
`kv_retention_ttl_seconds` keep their existing semantics.

The offline JSON uses schema version `1`, contains the exact configured return
and output bucket boundaries, and stores keyed bucket counts. The online
snapshot uses the same schema, so an operator may validate and promote it as a
future offline seed. File serialization and replacement occur outside the
scheduler mutex.

`off` disables collection and prediction. `shadow` exposes both predictions in
structured logs, `/scheduling/diagnostics`, and bounded-cardinality metrics
without changing decisions. In regular HTTP mode, `active` replaces the
rank-level fitted acting TTL with a mature key-conditioned `suggested_ttl`.
Request-scoped `kv_retention_ttl_seconds` remains authoritative, and an
unavailable or insufficiently supported return prediction falls back to the
existing fitted TTL. Output-length prediction remains observational in this
branch. vLLM PD mode accepts only `off` or `shadow`.

## PD Program scheduling

Program-scoped PD scheduling and warm remote KV reuse with automatic TTL are documented in
[PD Program Scheduling](pd-program-scheduling.md), including router/engine/client requirements, the full configuration
reference, diagnostics, tuning recipes and troubleshooting.
