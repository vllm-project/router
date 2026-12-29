"""Test-only checkpoint loader; all inference and cache code stays native."""

from vllm.models.deepseek_v4.nvidia.model import DeepseekV4ForCausalLM

from tests.python.e2e.function.kv_aware.tiny_checkpoint import native_tiny_weight_name


class DeepseekV4TinyForCausalLM(DeepseekV4ForCausalLM):
    def load_weights(self, weights):
        return super().load_weights(
            (native_tiny_weight_name(name), tensor) for name, tensor in weights
        )
