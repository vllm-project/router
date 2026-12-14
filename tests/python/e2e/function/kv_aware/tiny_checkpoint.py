"""Weight-name adaptation for the BF16 DeepSeek V4 2.7B test checkpoint.

The checkpoint uses Transformers names; vLLM 0.30's native V4 loader expects
the original DeepSeek names. Tensor values and shapes are retained.
"""

import shutil
from pathlib import Path


def prepare_tiny_tokenizer(
    model: str, revision: str, config_directory: str, directory: Path
) -> str:
    """Use the native metadata for tokenizer validation, retaining its BPE files."""
    directory.mkdir()
    shutil.copyfile(Path(config_directory) / "config.json", directory / "config.json")
    for name in ("tokenizer.json", "tokenizer_config.json"):
        if Path(model).is_dir():
            source = Path(model) / name
        else:
            from huggingface_hub import hf_hub_download

            source = Path(hf_hub_download(model, name, revision=revision))
        shutil.copyfile(source, directory / name)
    return str(directory)


def native_tiny_weight_name(name: str) -> str:
    # Transformers nests the indexer inside the attention compressor; the
    # native model owns it directly under attention, with its own compressor.
    replacements = (
        (
            ".self_attn.compressor.indexer.scorer.weights_proj.",
            ".attn.indexer.weights_proj.",
        ),
        (".self_attn.compressor.indexer.q_b_proj.", ".attn.indexer.wq_b."),
        (".self_attn.compressor.indexer.", ".attn.indexer.compressor."),
        (".self_attn.", ".attn."),
        (".mlp.", ".ffn."),
        (".input_layernorm.", ".attn_norm."),
        (".post_attention_layernorm.", ".ffn_norm."),
        (".attn_hc.", ".hc_attn_"),
        (".ffn_hc.", ".hc_ffn_"),
        ("model.hc_head.hc_", "model.hc_head_"),
        (".compressor.kv_proj.", ".compressor.wkv."),
        (".compressor.gate_proj.", ".compressor.wgate."),
        (".compressor.kv_norm.", ".compressor.norm."),
        (".compressor.position_bias", ".compressor.ape"),
        (".attn.q_a_proj.", ".attn.wq_a."),
        (".attn.q_b_proj.", ".attn.wq_b."),
        (".attn.q_a_norm.", ".attn.q_norm."),
        (".attn.kv_proj.", ".attn.wkv."),
        (".attn.o_a_proj.", ".attn.wo_a."),
        (".attn.o_b_proj.", ".attn.wo_b."),
        (".attn.sinks", ".attn.attn_sink"),
        (".shared_experts.gate_proj.", ".shared_experts.w1."),
        (".shared_experts.up_proj.", ".shared_experts.w3."),
    )
    for original, native in replacements:
        name = name.replace(original, native)
    return name
