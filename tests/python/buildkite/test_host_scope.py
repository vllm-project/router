"""Job resources drive node admission; undeclared jobs preserve two-host exclusion."""

import shlex
import sys
from pathlib import Path
import pytest
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / ".buildkite/scripts"))
from upload_pipeline import expand_steps, load_presets, render  # noqa: E402

pytestmark = [pytest.mark.ready, pytest.mark.cpu]


@pytest.mark.parametrize("nodes", [1, 2])
def test_job_drives_nodes_and_preserves_env(nodes):
    step = {
        "mirror_hardwares": "mi300_2",
        "resources": {"nodes": nodes, "gpus_per_node": 2, "exclusive": True},
        "env": {"TEST_MODE": "smoke"},
    }
    result = expand_steps([step], load_presets())[0]
    assert result["env"] == {
        "TEST_MODE": "smoke",
        "AMD_CI_NODES": str(nodes),
        "AMD_CI_GPU_COUNT": "2",
        "AMD_CI_EXCLUSIVE": "true",
    }
    assert "resources" not in result and "resource_backend" not in result
    assert step["env"] == {"TEST_MODE": "smoke"}


@pytest.mark.parametrize("name", ["mi300_2", "mi300_rdma"])
def test_no_declaration_defaults_to_two_hosts(name):
    result = expand_steps([{"mirror_hardwares": name}], load_presets())[0]
    assert result["env"] == {"AMD_CI_NODES": "2"}


@pytest.mark.parametrize(
    "key,value",
    [
        ("ROCM_CI_HOST_SCOPE", "single"),
        ("AMD_CI_NODES", "1"),
        ("AMD_CI_GPU_COUNT", "2"),
        ("AMD_CI_EXCLUSIVE", "false"),
    ],
)
def test_environment_is_not_a_second_resource_interface(key, value, tmp_path):
    with pytest.raises(SystemExit, match="declare job resources"):
        expand_steps(
            [{"mirror_hardwares": "mi300_2", "env": {key: value}}], load_presets()
        )
    pipeline = tmp_path / "pipeline.yml"
    pipeline.write_text(
        yaml.safe_dump(
            {"env": {key: value}, "steps": [{"mirror_hardwares": "mi300_2"}]}
        )
    )
    with pytest.raises(SystemExit, match="declare job resources"):
        render(pipeline)


@pytest.mark.parametrize(
    "resource_spec",
    [
        None,
        {},
        {"nodes": True, "gpus_per_node": 1},
        {"nodes": 3, "gpus_per_node": 1},
        {"nodes": 1, "gpus_per_node": 0},
    ],
)
def test_invalid_request_is_rejected(resource_spec):
    with pytest.raises(SystemExit):
        expand_steps(
            [{"mirror_hardwares": "mi300_2", "resources": resource_spec}],
            load_presets(),
        )


def test_caller_cannot_claim_backend_capability():
    with pytest.raises(SystemExit):
        expand_steps(
            [
                {
                    "mirror_hardwares": "l4_2",
                    "resource_backend": "rocm",
                    "resources": {"gpus_per_node": 1},
                }
            ],
            load_presets(),
        )


def test_real_rocm_jobs_preserve_admission_requirements():
    root = Path(__file__).resolve().parents[3]

    def walk(steps):
        for step in steps:
            if isinstance(step, dict):
                yield step
                yield from walk(step.get("steps", []))

    for filename in ("test-ready.yml", "test-merge.yml", "test-nightly.yml"):
        source = yaml.safe_load((root / ".buildkite" / filename).read_text())
        expanded = yaml.safe_load(render(root / ".buildkite" / filename))
        original_steps = list(walk(source["steps"]))
        expanded_steps = list(walk(expanded["steps"]))
        assert len(original_steps) == len(expanded_steps)
        for original, result in zip(original_steps, expanded_steps):
            if original.get("mirror_hardwares") in ("mi300_2", "mi300_rdma"):
                if "resources" not in original:
                    assert "run_moriio_" not in original.get("command", "")
                    assert result["env"]["AMD_CI_NODES"] == "2"
                    assert "AMD_CI_GPU_COUNT" not in result["env"]
                    assert "AMD_CI_EXCLUSIVE" not in result["env"]
                    continue
                assert result["env"]["AMD_CI_NODES"] == str(
                    original["resources"]["nodes"]
                )
                assert result["env"]["AMD_CI_GPU_COUNT"] == str(
                    original["resources"]["gpus_per_node"]
                )
                assert "resources" not in result
                if original["mirror_hardwares"] == "mi300_rdma":
                    assert result["env"]["AMD_CI_EXCLUSIVE"] == "true"
                    assert "AMD_CI_JOB_LEASE" not in result["command"]
                    assert shlex.split(result["command"])[-1] == original["command"]


@pytest.mark.parametrize("exclusive", [False, True])
@pytest.mark.parametrize("nodes", [None, 1, 2])
def test_rdma_requires_two_hosts_in_both_modes(exclusive, nodes):
    resources = {"gpus_per_node": 1, "exclusive": exclusive}
    if nodes is not None:
        resources["nodes"] = nodes
    step = {"mirror_hardwares": "mi300_rdma", "resources": resources, "command": "true"}
    if nodes == 2:
        assert expand_steps([step], load_presets())[0]["env"]["AMD_CI_NODES"] == "2"
    else:
        with pytest.raises(SystemExit, match="requires 2 nodes"):
            expand_steps([step], load_presets())
