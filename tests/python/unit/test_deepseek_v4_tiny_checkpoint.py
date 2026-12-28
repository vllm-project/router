"""The tiny checkpoint uses the same tensors under native vLLM V4 names."""

import json
from pathlib import Path

import pytest

from tests.python.e2e.function.kv_aware import config
from tests.python.e2e.function.kv_aware.tiny_checkpoint import (
    native_tiny_weight_name,
    prepare_tiny_tokenizer,
)

pytestmark = [pytest.mark.ready, pytest.mark.cpu]


@pytest.mark.parametrize(
    "source,target",
    [
        ("self_attn.q_a_proj.weight", "attn.wq_a.weight"),
        ("self_attn.q_a_norm.weight", "attn.q_norm.weight"),
        ("self_attn.q_b_proj.weight", "attn.wq_b.weight"),
        ("self_attn.kv_proj.weight", "attn.wkv.weight"),
        ("self_attn.kv_norm.weight", "attn.kv_norm.weight"),
        ("self_attn.o_a_proj.weight", "attn.wo_a.weight"),
        ("self_attn.o_b_proj.weight", "attn.wo_b.weight"),
        ("self_attn.sinks", "attn.attn_sink"),
        ("self_attn.compressor.gate_proj.weight", "attn.compressor.wgate.weight"),
        ("self_attn.compressor.position_bias", "attn.compressor.ape"),
        (
            "self_attn.compressor.indexer.kv_proj.weight",
            "attn.indexer.compressor.wkv.weight",
        ),
        (
            "self_attn.compressor.indexer.kv_norm.weight",
            "attn.indexer.compressor.norm.weight",
        ),
        ("self_attn.compressor.indexer.q_b_proj.weight", "attn.indexer.wq_b.weight"),
        (
            "self_attn.compressor.indexer.scorer.weights_proj.weight",
            "attn.indexer.weights_proj.weight",
        ),
        ("mlp.experts.3.w1.weight", "ffn.experts.3.w1.weight"),
        ("mlp.gate.e_score_correction_bias", "ffn.gate.e_score_correction_bias"),
        ("mlp.shared_experts.gate_proj.weight", "ffn.shared_experts.w1.weight"),
        ("mlp.shared_experts.up_proj.weight", "ffn.shared_experts.w3.weight"),
        ("mlp.shared_experts.down_proj.weight", "ffn.shared_experts.down_proj.weight"),
        ("input_layernorm.weight", "attn_norm.weight"),
        ("post_attention_layernorm.weight", "ffn_norm.weight"),
        ("attn_hc.fn", "hc_attn_fn"),
        ("ffn_hc.scale", "hc_ffn_scale"),
    ],
)
def test_checkpoint_name_preserves_native_parameter_meaning(source, target):
    assert (
        native_tiny_weight_name(f"model.layers.1.{source}")
        == f"model.layers.1.{target}"
    )


@pytest.mark.parametrize("suffix", ["fn", "scale", "base"])
def test_hyper_connection_head_keeps_its_head_namespace(suffix):
    assert (
        native_tiny_weight_name(f"model.hc_head.hc_{suffix}")
        == f"model.hc_head_{suffix}"
    )


@pytest.mark.parametrize(
    "name", ["head.weight", "model.embed_tokens.weight", "model.norm.weight"]
)
def test_standard_top_level_names_are_left_for_the_native_loader(name):
    assert native_tiny_weight_name(name) == name


@pytest.mark.parametrize("missing", [False, True])
def test_case_config_path_is_resolved_before_worker_start(
    tmp_path, monkeypatch, missing
):
    monkeypatch.setattr(config, "__file__", str(tmp_path / "config.py"))
    directory = tmp_path / "cases" / "hybrid_model"
    native = directory / "checkpoints" / "tiny"
    native.mkdir(parents=True)
    (directory / "tiny.json").write_text(
        json.dumps({"worker_params": {"hf_config_path": "checkpoints/tiny"}})
    )
    if missing:
        with pytest.raises(ValueError, match="Missing HF config for tiny"):
            config.load_hybrid_kv_aware_cases()
    else:
        (native / "config.json").write_text("{}")
        monkeypatch.chdir(tmp_path.parent)
        case = config.load_hybrid_kv_aware_cases()["tiny"]
        assert Path(case["worker_params"]["hf_config_path"]) == native.resolve()


def test_tokenizer_uses_native_metadata_without_modifying_checkpoint(tmp_path):
    checkpoint = tmp_path / "checkpoint"
    native = tmp_path / "native"
    checkpoint.mkdir()
    native.mkdir()
    original = {
        "config.json": '{"mlp_layer_types":["hash_moe"]}',
        "tokenizer.json": '{"model":{}}',
        "tokenizer_config.json": '{"tokenizer_class":"TokenizersBackend"}',
    }
    for name, data in original.items():
        (checkpoint / name).write_text(data)
    normalized = '{"mlp_layer_types":["sparse"]}'
    (native / "config.json").write_text(normalized)
    prepared = Path(
        prepare_tiny_tokenizer(
            str(checkpoint), "pinned-revision", str(native), tmp_path / "prepared"
        )
    )
    assert (prepared / "config.json").read_text() == normalized
    for name, data in original.items():
        assert (checkpoint / name).read_text() == data
        if name != "config.json":
            assert (prepared / name).read_text() == data
