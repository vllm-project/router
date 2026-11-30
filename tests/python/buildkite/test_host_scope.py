"""Hardware scope must survive pipeline expansion without losing test settings."""

import sys
from pathlib import Path

import pytest
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / ".buildkite" / "scripts"))
from upload_pipeline import expand_steps, load_presets, render  # noqa: E402

pytestmark = [pytest.mark.ready, pytest.mark.cpu]


@pytest.mark.parametrize("name,scope", [("mi300_2", "single"), ("mi300_rdma", "pair")])
def test_hardware_scope_preserves_step_env(name, scope):
    step = {"mirror_hardwares": name, "env": {"MORIIO_READ_MODE": "1"}}
    result = expand_steps([step], load_presets())[0]
    assert result["env"] == {"MORIIO_READ_MODE": "1", "ROCM_CI_HOST_SCOPE": scope}
    assert step["env"] == {"MORIIO_READ_MODE": "1"}


def test_conflicting_scope_rejected():
    with pytest.raises(SystemExit, match="overrides hardware env"):
        expand_steps(
            [
                {
                    "mirror_hardwares": "mi300_rdma",
                    "env": {"ROCM_CI_HOST_SCOPE": "single"},
                }
            ],
            load_presets(),
        )


def test_rendered_rocm_steps_use_hardware_scope():
    root = Path(__file__).resolve().parents[3]

    def walk(steps):
        for step in steps:
            if isinstance(step, dict):
                yield step
                yield from walk(step.get("steps", []))

    for filename in ("test-ready.yml", "test-merge.yml", "test-nightly.yml"):
        source = yaml.safe_load((root / ".buildkite" / filename).read_text())
        rendered = yaml.safe_load(render(root / ".buildkite" / filename))
        original_steps = list(walk(source["steps"]))
        expanded_steps = list(walk(rendered["steps"]))
        assert len(original_steps) == len(expanded_steps)
        for original, expanded in zip(original_steps, expanded_steps):
            name = original.get("mirror_hardwares")
            if name in ("mi300_2", "mi300_rdma"):
                assert expanded["env"]["ROCM_CI_HOST_SCOPE"] == (
                    "single" if name == "mi300_2" else "pair"
                )
                for key, value in original.get("env", {}).items():
                    assert expanded["env"][key] == value
