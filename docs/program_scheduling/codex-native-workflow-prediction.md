# Codex-native workflow prediction

Status: **implemented**. Return-time prediction for live Codex traffic using
**only** Codex wire signals from `openai/codex` (`codex-rs`). The router does
**not** synthesize `vllm_xargs.agentic_context` and does not invent SWE
role/spawn vocabularies.

Histogram / EU / CVaR **algorithms** are shared with AgentInfer, but
`workflow_profile_id=codex-native` uses **Codex-native key columns** on
`ReturnTimeKey` / `ProgramIdentity` — not AgentInfer's `agent_role` /
`spawn_reason`.

Implementation: `src/program_scheduling/codex_workflow.rs` + overlay in
`identity.rs` + Codex backoff in `return_time.rs`.

## Codex-native key columns

| Key column | Codex-native source |
| --- | --- |
| `workflow_profile_id` | constant `codex-native` |
| `profile_version` | `x-codex-version` (major.minor pin) |
| `model_pool` | request model (unchanged) |
| `subagent_kind` | record `subagent_kind` → `x-openai-subagent` (not `agent_name` path, not `thread_source`) |
| `request_kind` | `request_kind`, or compaction.reason/phase when `request_kind=compaction` (not `turn_trigger`) |
| `blocks_parent` | `true` iff `parent_thread_id` present **and** ThreadSpawn (`subagent_kind=thread_spawn` or `x-openai-subagent=collab_spawn`) |
| `expected_resume` | `true` when `request_kind` is absent or `turn`; `false` for Codex non-Turn kinds `prewarm` / `compaction` / `memory` |
| `step_id` / `step_bucket` | unset (scheduler auto-increments; not `window_number`) |

AgentInfer continues to use `agent_role` / `spawn_reason`. Codex leaves those
unset and fills `subagent_kind` / `request_kind` instead.

## Codex wire ingress

Canonical blob: `client_metadata["x-codex-turn-metadata"]` /
compatibility header `x-codex-turn-metadata`
([`CodexResponsesMetadata`](https://github.com/openai/codex/blob/main/codex-rs/core/src/responses_metadata.rs)).

| Codex signal | Record field |
| --- | --- |
| `session-id` | `session_id` |
| `thread-id` | `thread_id` |
| `x-codex-parent-thread-id` / metadata `parent_thread_id` | `parent_thread_id` |
| `x-openai-subagent` | `subagent` |
| metadata `subagent_kind` | `subagent_kind` |
| metadata `thread_source` | `thread_source` |
| metadata `agent_name` | `agent_name` |
| metadata `request_kind` | `request_kind` (`turn` / `prewarm` / `compaction` / `memory`) |
| metadata `turn_trigger` | `turn_trigger` |
| metadata `compaction.{phase,reason}` | `compaction_phase` / `compaction_reason` |
| metadata `window_number` | `window_number` |
| metadata `parent_turn_id` / `root_turn_id` / `turn_id` | lineage ids (stored; tree uses parent thread) |
| metadata `sandbox_mode` | `sandbox_mode` |
| `x-codex-version` | `codex_version` |

### `x-openai-subagent` values (Codex `subagent_header_value`)

`review` | `compact` | `memory_consolidation` | `collab_spawn` | `Other(label)` |
`guardian` / `memory_consolidation` (Internal) | omitted for Cli/VSCode/…

### Optional body mirror

Only Codex field names (for tests / non-header clients):

```json
{
  "vllm_xargs": {
    "codex_workflow": {
      "session_id": "…",
      "thread_id": "…",
      "parent_thread_id": null,
      "subagent": "collab_spawn",
      "subagent_kind": "thread_spawn",
      "thread_source": "subagent",
      "agent_name": "explorer",
      "request_kind": "turn",
      "turn_trigger": "spawn_agent",
      "window_number": 7,
      "codex_version": "0.173.0"
    }
  }
}
```

Precedence: body overrides headers field-by-field. Canonical `agentic_context`
remains a separate path (takes precedence; no Codex overlay).

## What we deliberately do **not** do

- Change histogram / EU / CVaR **algorithms** relative to AgentInfer; only the
  Codex key schema differs.
- Stuff Codex values into AgentInfer columns (`agent_role` / `spawn_reason`).
- Fall back to `agent_name` for `subagent_kind` (Codex `agent_name` is a path
  such as `/root` / `/root/worker`, not a kind token).
- Map `thread_source` or `turn_trigger` into prediction keys (origin/launch
  modality, not workflow role/stage).
- Pin `window_number` → `step_id` (freezes step buckets; leave unset to auto-increment).
- Borrow AgentInfer body fields (`agentic_context.step_id`, SWE `spawn_reason`, …)
  into the Codex contract.
- Collapse Codex tokens into a private stage enum (`collab` vs `collab_spawn`).
- Invent `lead` / `child` roles.

## Backoff

1. drop `step_bucket` (auto-incremented step)
2. drop `request_kind`
3. keep `subagent_kind` + model under `codex-native`
4. model only under `codex-native`
5. global `codex-native`

## Acceptance

- No path synthesizes `agentic_context` from Codex headers.
- Codex keys use Codex-named columns; AgentInfer keys stay on AgentInfer columns.
- Histogram / EU / CVaR algorithms unchanged.
