"""CPU checks for test pipeline filtering and hardware preset expansion."""

import copy
import importlib.util
import shlex
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).parents[3]

pytestmark = [pytest.mark.ready, pytest.mark.cpu]


@pytest.fixture
def upload_pipeline(monkeypatch):
    path = ROOT / ".buildkite/scripts/upload_pipeline.py"
    monkeypatch.syspath_prepend(str(path.parent))
    spec = importlib.util.spec_from_file_location(
        "router_pipeline_uploader_under_test", path
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _leaf_steps(steps):
    for step in steps:
        if not isinstance(step, dict):
            continue
        if "steps" in step:
            yield from _leaf_steps(step["steps"])
        else:
            yield step


@pytest.mark.parametrize(
    ("changed_files", "expect_h100"),
    [
        (["tests/python/e2e/perf/grpc/test_grpc_perf.py"], False),
        (["tests/python/e2e/function/kv_aware_backup/test_example.py"], False),
        (["tests/python/unit/test_kv_aware_metrics.py"], False),
        (["tests/rust/grpc_pd_routing.rs"], False),
        (["src/otel_trace.rs"], False),
        pytest.param([".buildkite/test-nightly.yml"], False, id="nightly_pipeline"),
        pytest.param([".buildkite/test-merge.yml"], False, id="merge_pipeline"),
        pytest.param([".buildkite/release-pipeline.yml"], False, id="release_pipeline"),
        pytest.param([".buildkite/pipeline.yml"], False, id="docs_bootstrap_pipeline"),
        pytest.param([".buildkite/scripts/skip_docs.py"], False, id="docs_skip_script"),
        pytest.param(
            [".buildkite/scripts/changed_files.py"], False, id="changed_files_script"
        ),
        ([".buildkite/ci_mirror_hardwares.yml"], False),
        ([".buildkite/test-ready.yml"], False),
        ([".buildkite/bootstrap-upload-steps.yml"], False),
        ([".buildkite/scripts/upload_pipeline.py"], False),
        ([".buildkite/scripts/build-ci-image.sh"], False),
        ([".buildkite/scripts/install_packages.sh"], False),
        ([".buildkite/ci_apt_packages.conf"], False),
        ([".cargo/config.toml"], False),
        (["Cargo.toml"], False),
        (["Cargo.lock"], False),
        (["pytest.ini"], False),
        pytest.param(["wit/router-middleware.wit"], False, id="wasm_interface"),
        (["src/kv_index/mod.rs"], True),
        (["src/policies/kv_aware.rs"], True),
        (["src/routers/router_manager.rs"], True),
        (["src/config/types.rs"], True),
        (["src/core/worker.rs"], True),
        (["src/backend/grpc.rs"], True),
        (["src/main.rs"], True),
        (["src/lib.rs"], True),
        (["src/server.rs"], True),
        pytest.param(["src/logging.rs"], True, id="router_logging"),
        pytest.param(["src/request_identity.rs"], True, id="request_identity"),
        pytest.param(["src/protocols/spec.rs"], True, id="completion_protocol"),
        pytest.param(["src/middleware.rs"], True, id="request_id_middleware"),
        (["tests/python/e2e/function/kv_aware/cases/example.json"], True),
        (["tests/python/helpers/mark.py"], True),
        (["docker/Dockerfile.ci"], True),
        (None, True),
    ],
)
def test_ready_upload_filters_only_h100(
    changed_files, expect_h100, monkeypatch, upload_pipeline
):
    bootstrap = yaml.safe_load(
        (ROOT / ".buildkite/bootstrap-upload-steps.yml").read_text(encoding="utf-8")
    )
    ready = next(
        step
        for step in bootstrap["steps"]
        if step.get("key") == "upload-ready-pipeline"
    )
    args = shlex.split(ready["command"])[2:]
    path = ROOT / args[-1]
    args[-1] = str(path)
    uploads = []
    monkeypatch.setenv("BUILDKITE_PULL_REQUEST", "639")
    monkeypatch.setattr(
        upload_pipeline, "resolve_changed_files", lambda env: changed_files
    )
    monkeypatch.setattr(
        upload_pipeline.subprocess,
        "run",
        lambda command, *, input, **kwargs: uploads.append(input),
    )

    assert upload_pipeline.main(args) == 0
    (upload,) = uploads
    expected = yaml.safe_load(upload_pipeline.render(path))["steps"]
    if not expect_h100:
        expected = [
            step for step in expected if step.get("key") != "kv-aware-hybrid-smoke"
        ]
    steps = yaml.safe_load(upload)["steps"]
    assert steps == expected
    assert (
        any(step.get("key") == "kv-aware-hybrid-smoke" for step in steps) is expect_h100
    )
    assert all("source_file_dependencies" not in step for step in _leaf_steps(steps))


@pytest.mark.parametrize("dependencies", [None, [], [""], ["  "], "src/", [123]])
def test_render_rejects_invalid_source_file_dependencies(
    dependencies, tmp_path, upload_pipeline
):
    pipeline = tmp_path / "pipeline.yml"
    pipeline.write_text(
        yaml.safe_dump(
            {
                "steps": [
                    {
                        "key": "bad-dependencies",
                        "command": "true",
                        "source_file_dependencies": dependencies,
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(
        SystemExit, match="source_file_dependencies must be a non-empty list of paths"
    ):
        upload_pipeline.render(pipeline)


def test_filter_flag_logs_when_build_is_not_a_pr(monkeypatch, capsys, upload_pipeline):
    monkeypatch.setenv("BUILDKITE_PULL_REQUEST", "false")
    monkeypatch.setattr(
        upload_pipeline,
        "resolve_changed_files",
        lambda env: pytest.fail("non-PR builds should not resolve a PR diff"),
    )
    path = ROOT / ".buildkite/test-ready.yml"

    assert upload_pipeline.main(["--filter-pr-changes", str(path)]) == 0
    captured = capsys.readouterr()
    assert "Skipping PR path filtering for a non-PR build." in captured.err
    assert yaml.safe_load(captured.out) == yaml.safe_load(upload_pipeline.render(path))


@pytest.mark.parametrize(
    "name", ["test-ready.yml", "test-merge.yml", "test-nightly.yml"]
)
def test_render_inherits_shared_hardware_retry(name, upload_pipeline):
    path = ROOT / ".buildkite" / name
    source = yaml.safe_load(path.read_text(encoding="utf-8"))
    rendered = yaml.safe_load(upload_pipeline.render(path))
    registry = yaml.safe_load(upload_pipeline.HARDWARE_PATH.read_text(encoding="utf-8"))
    shared = registry["x-hardware-retry"]
    hardware_jobs = 0
    original_steps = list(_leaf_steps(source["steps"]))
    expanded_steps = list(_leaf_steps(rendered["steps"]))
    assert len(original_steps) == len(expanded_steps)
    for original, expanded in zip(original_steps, expanded_steps):
        if "env" in original:
            for key, value in original["env"].items():
                assert expanded["env"][key] == value
            assert all(isinstance(value, str) for value in expanded["env"].values())
        if "mirror_hardwares" in original:
            hardware_jobs += 1
            assert expanded["retry"] == original.get("retry", shared)
            assert "mirror_hardwares" not in expanded
        else:
            assert expanded == original
    assert hardware_jobs > 0
    assert shared["manual"]["allowed"] is True
    assert shared["manual"]["permit_on_passed"] is True
    assert {rule.get("exit_status") for rule in shared["automatic"]} == {-1, 128, None}
    assert {rule.get("signal_reason") for rule in shared["automatic"]} == {
        "agent_stop",
        "agent_refused",
        None,
    }
    assert all(rule["limit"] == 1 for rule in shared["automatic"])


@pytest.mark.parametrize(
    "override",
    [
        {"manual": {"allowed": False}},
        {"automatic": [{"exit_status": 1, "limit": 3}]},
    ],
)
def test_step_retry_replaces_the_entire_preset(override, upload_pipeline):
    steps = [
        {"command": "echo override", "mirror_hardwares": "l4_4", "retry": override}
    ]
    original = copy.deepcopy(steps)
    expanded = upload_pipeline.expand_steps(steps, upload_pipeline.load_presets())
    assert expanded[0]["retry"] == override
    assert steps == original


def test_shared_retry_is_copied_for_each_job(upload_pipeline):
    presets = upload_pipeline.load_presets()
    expected = copy.deepcopy(presets["l4_4"]["retry"])
    expanded = upload_pipeline.expand_steps(
        [
            {"command": "echo first", "mirror_hardwares": "l4_4"},
            {"command": "echo second", "mirror_hardwares": "l4_4"},
        ],
        presets,
    )
    expanded[0]["retry"]["automatic"][0]["limit"] = 5
    assert expanded[1]["retry"] == expected
    assert all(preset["retry"] == expected for preset in presets.values())


def test_changing_the_shared_policy_updates_all_hardware_jobs(
    tmp_path, monkeypatch, upload_pipeline
):
    registry = yaml.safe_load(upload_pipeline.HARDWARE_PATH.read_text(encoding="utf-8"))
    registry["x-hardware-retry"]["automatic"][0]["limit"] = 3
    path = tmp_path / "hardware.yml"
    path.write_text(yaml.safe_dump(registry), encoding="utf-8")
    monkeypatch.setattr(upload_pipeline, "HARDWARE_PATH", path)
    pipeline = ROOT / ".buildkite" / "test-nightly.yml"
    source = yaml.safe_load(pipeline.read_text(encoding="utf-8"))
    rendered = yaml.safe_load(upload_pipeline.render(pipeline))
    hardware_jobs = [
        expanded
        for original, expanded in zip(
            _leaf_steps(source["steps"]), _leaf_steps(rendered["steps"]), strict=True
        )
        if "mirror_hardwares" in original and "retry" not in original
    ]
    assert hardware_jobs
    assert all(step["retry"]["automatic"][0]["limit"] == 3 for step in hardware_jobs)


def test_command_list_keeps_step_env_and_runtime_hf_token_export(upload_pipeline):
    commands = ["pytest rust_grpc", "pytest python_http"]
    env = {"PERF_STACK_TIMEOUT": "1800", "PERF_WORKER_STARTUP_TIMEOUT": "1800"}
    source = {"mirror_hardwares": "h100_2", "command": commands, "env": env}
    expanded = upload_pipeline.expand_steps([source], upload_pipeline.load_presets())[0]
    assert expanded["command"] == [upload_pipeline.CUDA_HF_TOKEN_EXPORT, *commands]
    assert expanded["env"] == env
    assert source["command"] == commands


@pytest.mark.parametrize(
    ("name", "cards"),
    [("l4_1", 1), ("l4_2", 2), ("l4_4", 4), ("h100_1", 1), ("h100_2", 2)],
)
def test_isolated_cuda_jobs_use_scoped_hf_token(name, cards, upload_pipeline):
    chip = name.split("_", 1)[0]
    step = upload_pipeline.expand_steps(
        [{"mirror_hardwares": name, "commands": ["pytest tests/example"]}],
        upload_pipeline.load_presets(),
    )[0]
    assert step["commands"][0] == upload_pipeline.CUDA_HF_TOKEN_EXPORT
    pod = step["plugins"][0]["kubernetes"]["podSpec"]
    assert pod["serviceAccountName"] == f"{chip}-job"
    assert pod["automountServiceAccountToken"] is False
    assert pod["hostNetwork"] is False
    assert pod["nodeSelector"] == {"vllm.ai/ci-pool": f"{chip}-isolated"}
    assert all("emptyDir" in volume for volume in pod["volumes"])
    command = pod["containers"][0]
    assert command["resources"]["limits"]["nvidia.com/gpu"] == cards
    assert command["securityContext"]["allowPrivilegeEscalation"] is False
    assert command["securityContext"]["capabilities"]["drop"] == ["ALL"]
    assert [
        item for item in command["env"] if "secretKeyRef" in item.get("valueFrom", {})
    ] == [
        {
            "name": "VLLM_CI_HF_TOKEN",
            "valueFrom": {
                "secretKeyRef": {"name": "hf-readonly-token", "key": "token"}
            },
        }
    ]
