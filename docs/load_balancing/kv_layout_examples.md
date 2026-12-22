# Manual KV layout examples

## Model layouts

Replace the `ranks` entry in the [layout template](kv_aware.md#layout-template) with the profile for your checkpoint and mode. Array order defines the group IDs. Keep every group, including scratch groups, and use the block sizes reported by your worker.

- GPU Qwen3.5-4B, Qwen3.6-27B and Qwen3.8-27B without speculation use the four groups in the layout template.
- Set `hash_block_size` to your worker's actual value when Router cannot discover it.

<details>
<summary>GPU · Qwen3.8-27B with MTP and one hash lookahead token</summary>

For MTP with zero hash lookahead, keep these four groups and use the corresponding fields in [MTP and DSpark](#mtp-and-dspark).

```json
{
  "rank": 0,
  "hash_block_size": 16,
  "speculative_tokens": 3,
  "hash_lookahead_tokens": 1,
  "partial_hash_hits": true,
  "groups": [
    {"kind": "mamba", "block_size": 832, "mamba_cache_mode": "align"},
    {"kind": "mamba", "block_size": 832, "mamba_cache_mode": "align"},
    {"kind": "mamba", "block_size": 832, "mamba_cache_mode": "align"},
    {"kind": "full_attention", "block_size": 832}
  ]
}
```

</details>

<details>
<summary>GPU · Qwen3.8-27B with DSpark</summary>

Use this full profile for DSpark because the cache groups differ from MTP.

```json
{
  "rank": 0,
  "hash_block_size": 16,
  "speculative_tokens": 8,
  "hash_lookahead_tokens": 0,
  "tail_drop_groups": [],
  "groups": [
    {"kind": "mamba", "block_size": 832, "mamba_cache_mode": "align"},
    {"kind": "mamba", "block_size": 832, "mamba_cache_mode": "align"},
    {"kind": "mamba", "block_size": 832, "mamba_cache_mode": "align"},
    {"kind": "mamba", "block_size": 832, "mamba_cache_mode": "align"},
    {"kind": "mamba", "block_size": 832, "mamba_cache_mode": "align"},
    {"kind": "mamba", "block_size": 832, "mamba_cache_mode": "align"},
    {"kind": "mamba", "block_size": 832, "mamba_cache_mode": "align"},
    {"kind": "mamba", "block_size": 832, "mamba_cache_mode": "align"},
    {"kind": "mamba", "block_size": 832, "mamba_cache_mode": "align"},
    {"kind": "mamba", "block_size": 832, "mamba_cache_mode": "align"},
    {"kind": "full_attention", "block_size": 832},
    {"kind": "full_attention", "block_size": 832},
    {"kind": "full_attention", "block_size": 832},
    {"kind": "full_attention", "block_size": 832},
    {"kind": "sliding_window", "block_size": 832, "sliding_window": 2048}
  ]
}
```

</details>

<details>
<summary>GPU · Qwen3.8-Flash-Next-FP8 (Qwen4Exp QSA)</summary>

```json
{
  "rank": 0,
  "hash_block_size": 1600,
  "speculative_tokens": 0,
  "groups": [
    {"kind": "mamba", "block_size": 1600, "mamba_cache_mode": "align"},
    {"kind": "mamba", "block_size": 1600, "mamba_cache_mode": "align"},
    {"kind": "mamba", "block_size": 1600, "mamba_cache_mode": "align"},
    {"kind": "mamba", "block_size": 1600, "mamba_cache_mode": "align"},
    {"kind": "scratch", "block_size": 4, "tokens_per_state": "1"},
    {"kind": "mla_attention", "block_size": 1600, "cache_role": "sparse", "tokens_per_state": "4"}
  ]
}
```

</details>

<details>
<summary>GPU · HY4 Flash</summary>

Use vLLM `0.34.1rc0` or later over HTTP with `tencent/Hy4-flash-FP8` (FP8) or `tencent/Hy4-flash` (BF16).

```json
{
  "rank": 0,
  "hash_block_size": 256,
  "speculative_tokens": 0,
  "groups": [
    {"kind": "mla_attention", "block_size": 256, "cache_role": "indexer", "tokens_per_state": "4"},
    {"kind": "scratch", "block_size": 4, "tokens_per_state": "1"},
    {"kind": "sliding_window_mla", "block_size": 256, "sliding_window": 512},
    {"kind": "sliding_window_mla", "block_size": 256, "sliding_window": 512}
  ]
}
```

- For colocated FP8 with five DFly tokens, set `speculative_tokens` to `5`, `hash_lookahead_tokens` to `0` (also required for image and multi-image HTTP chat Prefill scoring), `tail_drop_groups` to `[]`, and `groups[1].block_size` to `16`.
- For NIXL P/D, use the Prefill worker URL and leave DFly disabled.

</details>

<details>
<summary>GPU · DeepSeek-V4-Flash-0731</summary>

```json
{
  "rank": 0,
  "hash_block_size": 4,
  "speculative_tokens": 0,
  "groups": [
    {"kind": "sliding_window_mla", "block_size": 64, "sliding_window": 128},
    {"kind": "sliding_window_mla", "block_size": 64, "sliding_window": 128},
    {"kind": "mla_attention", "block_size": 256, "cache_role": "sparse", "tokens_per_state": "4"},
    {"kind": "sliding_window_mla", "block_size": 4, "sliding_window": 8},
    {"kind": "sliding_window_mla", "block_size": 8, "sliding_window": 128}
  ]
}
```

</details>

<details>
<summary>GPU · DeepSeek-V4-Pro</summary>

```json
{
  "rank": 0,
  "hash_block_size": 4,
  "speculative_tokens": 0,
  "groups": [
    {"kind": "sliding_window_mla", "block_size": 64, "sliding_window": 128},
    {"kind": "sliding_window_mla", "block_size": 64, "sliding_window": 128},
    {"kind": "mla_attention", "block_size": 256, "cache_role": "sparse", "tokens_per_state": "128"},
    {"kind": "sliding_window_mla", "block_size": 8, "sliding_window": 128},
    {"kind": "sliding_window_mla", "block_size": 4, "sliding_window": 8}
  ]
}
```

</details>

<details>
<summary>GPU · DeepSeek-V4.1-Flash (1017) with bounded replay</summary>

For vLLM 0.31–0.34, this profile applies to bounded replay with the 1017 checkpoint.

```json
{
  "rank": 0,
  "hash_block_size": 128,
  "speculative_tokens": 0,
  "groups": [
    {"kind": "sliding_window_mla", "block_size": 32, "sliding_window": 128, "prefix_replay_tokens": 128},
    {"kind": "sliding_window_mla", "block_size": 32, "sliding_window": 128, "prefix_replay_tokens": 128},
    {"kind": "sliding_window_mla", "block_size": 32, "sliding_window": 128, "prefix_replay_tokens": 128},
    {"kind": "sliding_window_mla", "block_size": 32, "sliding_window": 128, "prefix_replay_tokens": 128},
    {"kind": "sliding_window_mla", "block_size": 32, "sliding_window": 128, "prefix_replay_tokens": 128},
    {"kind": "mla_attention", "block_size": 128, "cache_role": "sparse", "tokens_per_state": "2"},
    {"kind": "scratch", "block_size": 8, "tokens_per_state": "1"}
  ]
}
```

</details>

<details>
<summary>Ascend A2 · Qwen3-4B, manual full-attention layout</summary>

```json
{
  "rank": 0,
  "hash_block_size": 128,
  "speculative_tokens": 0,
  "declared_groups": 1,
  "groups": [
    {"kind": "full_attention", "block_size": 128}
  ]
}
```

</details>

<details>
<summary>Ascend A2 · Qwen3.5-4B, Qwen3.6-27B W8A8 and Qwen3.8-27B W8A8</summary>

This example uses 896-token blocks. Use the block sizes reported by your worker, such as 640 for Qwen3.5-4B. For Qwen3.8-27B W8A8 over gRPC, use the [MTP settings](#mtp-and-dspark).

```json
{
  "rank": 0,
  "hash_block_size": 896,
  "speculative_tokens": 0,
  "groups": [
    {"kind": "full_attention", "block_size": 896},
    {"kind": "mamba", "block_size": 896, "mamba_cache_mode": "align"},
    {"kind": "mamba", "block_size": 896, "mamba_cache_mode": "align"},
    {"kind": "mamba", "block_size": 896, "mamba_cache_mode": "align"}
  ]
}
```

</details>

<details>
<summary>Ascend A2 · Qwen3.5-4B with DSpark</summary>

```json
{
  "rank": 0,
  "hash_block_size": 640,
  "speculative_tokens": 8,
  "hash_lookahead_tokens": 0,
  "tail_drop_groups": [],
  "groups": [
    {"kind": "full_attention", "block_size": 640},
    {"kind": "full_attention", "block_size": 640},
    {"kind": "sliding_window", "block_size": 640, "sliding_window": 2048},
    {"kind": "mamba", "block_size": 640, "mamba_cache_mode": "align"},
    {"kind": "mamba", "block_size": 640, "mamba_cache_mode": "align"},
    {"kind": "mamba", "block_size": 640, "mamba_cache_mode": "align"},
    {"kind": "mamba", "block_size": 640, "mamba_cache_mode": "align"},
    {"kind": "mamba", "block_size": 640, "mamba_cache_mode": "align"}
  ]
}
```

</details>

<details>
<summary>Ascend A2 · Qwen3.8-27B BF16 with DSpark</summary>

```json
{
  "rank": 0,
  "hash_block_size": 896,
  "speculative_tokens": 8,
  "hash_lookahead_tokens": 0,
  "tail_drop_groups": [],
  "groups": [
    {"kind": "full_attention", "block_size": 896},
    {"kind": "full_attention", "block_size": 896},
    {"kind": "full_attention", "block_size": 896},
    {"kind": "full_attention", "block_size": 896},
    {"kind": "sliding_window", "block_size": 896, "sliding_window": 2048},
    {"kind": "mamba", "block_size": 896, "mamba_cache_mode": "align"},
    {"kind": "mamba", "block_size": 896, "mamba_cache_mode": "align"},
    {"kind": "mamba", "block_size": 896, "mamba_cache_mode": "align"},
    {"kind": "mamba", "block_size": 896, "mamba_cache_mode": "align"},
    {"kind": "mamba", "block_size": 896, "mamba_cache_mode": "align"},
    {"kind": "mamba", "block_size": 896, "mamba_cache_mode": "align"},
    {"kind": "mamba", "block_size": 896, "mamba_cache_mode": "align"},
    {"kind": "mamba", "block_size": 896, "mamba_cache_mode": "align"},
    {"kind": "mamba", "block_size": 896, "mamba_cache_mode": "align"},
    {"kind": "mamba", "block_size": 896, "mamba_cache_mode": "align"}
  ]
}
```

</details>

<details>
<summary>Ascend A2 · Qwen3.8-Flash-Next W4A8 (Qwen4Exp) with MTP</summary>

```json
{
  "rank": 0,
  "hash_block_size": 1664,
  "speculative_tokens": 3,
  "hash_lookahead_tokens": 0,
  "tail_drop_groups": [],
  "groups": [
    {"kind": "scratch", "block_size": 8, "tokens_per_state": "1"},
    {"kind": "full_attention", "block_size": 1664, "tokens_per_state": "1"},
    {"kind": "mamba", "block_size": 1664, "mamba_cache_mode": "align", "tokens_per_state": "-1"},
    {"kind": "mamba", "block_size": 1664, "mamba_cache_mode": "align", "tokens_per_state": "-1"},
    {"kind": "mamba", "block_size": 1664, "mamba_cache_mode": "align", "tokens_per_state": "-1"},
    {"kind": "mamba", "block_size": 1664, "mamba_cache_mode": "align", "tokens_per_state": "-1"},
    {"kind": "mamba", "block_size": 1664, "mamba_cache_mode": "align", "tokens_per_state": "-1"}
  ]
}
```

For Ascend Qwen4Exp with speculation off, use one Full group and four Mamba groups after scratch. Set the scratch `block_size` to `4`, remove the last Mamba group, set `speculative_tokens` to `0`, and omit `hash_lookahead_tokens` and `tail_drop_groups`.

</details>

<details>
<summary>Ascend A2 · DeepSeek-V4-Flash-0731 W8A8</summary>

```json
{
  "rank": 0,
  "hash_block_size": 8,
  "speculative_tokens": 0,
  "groups": [
    {"kind": "mla_attention", "block_size": 512, "cache_role": "sparse", "tokens_per_state": "4"},
    {"kind": "mla_attention", "block_size": 16384, "cache_role": "sparse", "tokens_per_state": "128"},
    {"kind": "sliding_window_mla", "block_size": 128, "sliding_window": 128, "tokens_per_state": "1"},
    {"kind": "sliding_window_mla", "block_size": 128, "sliding_window": 128, "tokens_per_state": "1"},
    {"kind": "sliding_window_mla", "block_size": 8, "sliding_window": 8, "tokens_per_state": "1"},
    {"kind": "sliding_window_mla", "block_size": 32, "sliding_window": 128, "tokens_per_state": "1"}
  ]
}
```

</details>

<details>
<summary>Ascend A5 · HY4 Flash</summary>

Serve HY4 Flash over HTTP using the image from the [vLLM-Ascend HY4 Flash recipe](https://docs.vllm.ai/projects/ascend/en/latest/tutorials/models/HY4-Flash.html).

```json
{
  "rank": 0,
  "hash_block_size": 64,
  "speculative_tokens": 0,
  "declared_groups": 1,
  "groups": [
    {"kind": "mla_attention", "block_size": 64, "cache_role": "sparse", "tokens_per_state": "1"}
  ]
}
```

- For colocated DFly with five speculative tokens, set `speculative_tokens` to `5`, `hash_lookahead_tokens` to `0` (also required for image and multi-image HTTP chat Prefill scoring), and `tail_drop_groups` to `[]`.
- For P/D, use the recipe image and `MooncakeConnectorV2` in pull mode on both workers. Set `--kv-connector mooncake-v2` on Router and key the layout by the Prefill worker URL.

</details>

## MTP and DSpark

Use a model example above that matches the worker's cache groups. Set the fields below next to `rank` and `groups`, replacing any existing values for those fields. Use the worker's `num_speculative_tokens` for `speculative_tokens`.

Use the worker's actual hash lookahead. For zero lookahead, include `tail_drop_groups` even when it is empty. In P/D, configure each scored rank using the rules for its stage.

| Worker and mode | Fields in the `ranks[]` object |
| --- | --- |
| GPU Qwen3.8, MTP with hash lookahead | `"speculative_tokens":3,"hash_lookahead_tokens":1` |
| GPU Qwen3.8, MTP with `disable_lookahead_block_hashes` | `"speculative_tokens":3,"hash_lookahead_tokens":0,"tail_drop_groups":[3]` |
| GPU Qwen3.8, DSpark | `"speculative_tokens":8,"hash_lookahead_tokens":0,"tail_drop_groups":[]` |
| GPU DeepSeek V4 Flash, DSpark | `"speculative_tokens":4,"hash_lookahead_tokens":0,"tail_drop_groups":[]` |
| Ascend A2 Qwen3.5, Qwen3.6, Qwen3.8 W8A8 or Qwen4Exp, MTP | `"speculative_tokens":3,"hash_lookahead_tokens":0,"tail_drop_groups":[]` |
| Ascend A2 Qwen3.5, Qwen3.6 or Qwen3.8 BF16, DSpark | `"speculative_tokens":8,"hash_lookahead_tokens":0,"tail_drop_groups":[]` |
| Ascend A2 DeepSeek V4 Flash, DSpark | `"speculative_tokens":7,"hash_lookahead_tokens":0,"tail_drop_groups":[]` |
