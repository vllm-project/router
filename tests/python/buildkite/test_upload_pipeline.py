"""CPU checks for test pipeline filtering and hardware preset expansion."""

import copy
import importlib.util
import json
import shlex
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).parents[3]
HTTP_PD_JOB = "pd-disagg-smoke"
GRPC_PD_JOB = "grpc-pd-disagg-smoke"
L4_JOBS = {HTTP_PD_JOB, GRPC_PD_JOB}
H100_JOB = "kv-aware-hybrid-smoke"
MOONCAKE_JOB = "mooncake-store-smoke"

pytestmark = [pytest.mark.ready, pytest.mark.cpu]


@pytest.fixture(autouse=True)
def clear_build_flags(monkeypatch):
    for key in (
        "NIGHTLY",
        "BUILDKITE_SOURCE",
        "ROCM_ONLY",
        "RUN_ROCM_XGMI",
        "RUN_ROCM_RDMA",
    ):
        monkeypatch.delenv(key, raising=False)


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


@pytest.fixture
def upload_test_steps(monkeypatch, upload_pipeline):
    bootstrap = yaml.safe_load(
        (ROOT / ".buildkite/bootstrap-upload-steps.yml").read_text(encoding="utf-8")
    )
    monkeypatch.setenv("BUILDKITE_PULL_REQUEST", "639")

    def upload(pipeline_key, changed_files):
        step = next(
            step for step in bootstrap["steps"] if step.get("key") == pipeline_key
        )
        args = shlex.split(step["command"])[2:]
        path = ROOT / args[-1]
        args[-1] = str(path)
        uploads = []
        monkeypatch.setattr(
            upload_pipeline, "resolve_changed_files", lambda env: changed_files
        )
        monkeypatch.setattr(
            upload_pipeline.subprocess,
            "run",
            lambda command, *, input, **kwargs: uploads.append(input),
        )

        assert upload_pipeline.main(args) == 0
        (uploaded,) = uploads
        pipeline = yaml.safe_load(uploaded)
        steps = list(_leaf_steps(pipeline["steps"]))
        assert all("source_file_dependencies" not in step for step in steps)
        return path, steps

    return upload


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
def test_ready_upload_filters_h100(changed_files, expect_h100, upload_test_steps):
    _, steps = upload_test_steps("upload-ready-pipeline", changed_files)
    assert any(step.get("key") == H100_JOB for step in steps) is expect_h100


@pytest.mark.parametrize(
    ("changed_files", "expected_l4_jobs"),
    [
        pytest.param(None, L4_JOBS, id="unavailable-diff"),
        pytest.param(["src/tokenizer/cache.rs"], L4_JOBS, id="router-source"),
        pytest.param(["wit/router-middleware.wit"], L4_JOBS, id="wasm-interface"),
        pytest.param(["docker/Dockerfile.ci"], L4_JOBS, id="ci-image"),
        pytest.param(
            [".buildkite/ci_apt_packages.conf"], L4_JOBS, id="ci-apt-packages"
        ),
        pytest.param(
            [".buildkite/scripts/install_packages.sh"], L4_JOBS, id="ci-image-install"
        ),
        pytest.param([".cargo/config.toml"], set(), id="cargo-config"),
        pytest.param(["Cargo.toml"], {GRPC_PD_JOB}, id="cargo-manifest"),
        pytest.param(["Cargo.lock"], {GRPC_PD_JOB}, id="cargo-lock"),
        pytest.param([".buildkite/ci_mirror_hardwares.yml"], set(), id="ci-hardware"),
        pytest.param([".buildkite/test-ready.yml"], set(), id="ci-pipeline"),
        pytest.param(["pytest.ini"], {GRPC_PD_JOB}, id="pytest-config"),
        pytest.param(["conftest.py"], {GRPC_PD_JOB}, id="pytest-bootstrap"),
        pytest.param(
            ["tests/python/helpers/mark.py"], {GRPC_PD_JOB}, id="hardware-marks"
        ),
        pytest.param(
            ["tests/python/e2e/pd_disagg_vllm/run_accuracy_test.sh"],
            {HTTP_PD_JOB},
            id="http-pd",
        ),
        pytest.param(
            ["tests/python/e2e/pd_disagg_vllm/test_grpc_pd_chat.py"],
            {GRPC_PD_JOB},
            id="grpc-pd",
        ),
        pytest.param(
            ["tests/python/e2e/pd_disagg_vllm/test_lm_eval_accuracy.py"],
            set(),
            id="nightly-lm-eval",
        ),
        pytest.param(
            ["tests/python/e2e/perf/router_policy/cases/pd_disagg_kv_aware.json"],
            set(),
            id="router-policy-case",
        ),
        pytest.param(["tests/python/e2e/perf/baseline.py"], set(), id="perf-helper"),
        pytest.param(
            ["tests/python/e2e/perf/l1_encode/cases/qwen3_16k.json"],
            set(),
            id="unrelated-perf-case",
        ),
    ],
)
def test_ready_upload_filters_l4_jobs(
    changed_files, expected_l4_jobs, upload_test_steps, upload_pipeline
):
    path, steps = upload_test_steps("upload-ready-pipeline", changed_files)
    selected_l4_jobs = {step["key"] for step in steps if step.get("key") in L4_JOBS}
    full_steps = _leaf_steps(yaml.safe_load(upload_pipeline.render(path))["steps"])
    filtered_keys = (L4_JOBS - expected_l4_jobs) | {H100_JOB, MOONCAKE_JOB}
    assert [
        step for step in steps if step.get("key") not in {H100_JOB, MOONCAKE_JOB}
    ] == [step for step in full_steps if step.get("key") not in filtered_keys]
    assert selected_l4_jobs == expected_l4_jobs


AGENTX_JOBS = {f"router-{target}-perf-e2e" for target in ("program", "smg", "dynamo")}
POLICY_JOBS = {
    "router-policy-perf-e2e",
    "router-policy-pd-disagg-perf-e2e",
}
PERF_JOBS = POLICY_JOBS | AGENTX_JOBS | {"grpc-perf-e2e"}
MORI_JOBS = {"pd-disagg-moriio-test", "pd-disagg-moriio-rdma-test"}
POWER_OF_TWO_JOBS = {"pd-disagg-test", "grpc-pd-disagg-test"}
PD_JOBS = POWER_OF_TWO_JOBS | MORI_JOBS
PD_ROUTER_JOBS = PD_JOBS | AGENTX_JOBS | {"router-policy-pd-disagg-perf-e2e"}
PYTEST_GPU_JOBS = PERF_JOBS | {"grpc-pd-disagg-test"}


@pytest.mark.parametrize(
    ("changes", "expected"),
    [
        (None, PERF_JOBS | PD_JOBS),
        (["src/main.rs"], PERF_JOBS | PD_JOBS),
        ([".buildkite/test-nightly.yml"], PERF_JOBS | PD_JOBS),
        ([".buildkite/test-nightly.yml", "src/logging.rs"], PERF_JOBS | PD_JOBS),
        ([".buildkite/test-nightly.yml", "src/policies/kv_aware.rs"], POLICY_JOBS),
        (
            [
                ".buildkite/test-nightly.yml",
                "tests/python/e2e/perf/router_policy/cases/pd_merge_new.json",
            ],
            {"router-policy-perf-e2e"},
        ),
        (["tests/python/unit/test_example.py"], set()),
        (["wit/router-middleware.wit"], set()),
        (["src/policies/random.rs"], set()),
        (["src/logging.rs"], set()),
        (["src/admission/scheduler_admission.rs"], AGENTX_JOBS),
        (["tests/python/e2e/perf/router_policy/competitors/launch.py"], AGENTX_JOBS),
        (
            ["tests/python/e2e/perf/router_policy/data/agentx-l4-pd-merge-c8.jsonl"],
            AGENTX_JOBS,
        ),
        (["tests/python/e2e/perf/l1_encode/test_l1_encode.py"], set()),
        ([".buildkite/ci_mirror_hardwares.yml"], PERF_JOBS | PD_JOBS),
        (
            ["tests/python/e2e/perf/router_policy/cases/pd_merge_new.json"],
            {"router-policy-perf-e2e"},
        ),
        (["src/policies/consistent_hash.rs"], MORI_JOBS),
        (["src/policies/power_of_two.rs"], POWER_OF_TWO_JOBS),
        (["src/policies/kv_aware.rs"], POLICY_JOBS | AGENTX_JOBS),
        (["src/kv_index/routing_provider.rs"], POLICY_JOBS | AGENTX_JOBS),
        (["src/policies/cache_aware.rs"], PERF_JOBS - AGENTX_JOBS),
        (["src/backend/grpc.rs"], PERF_JOBS | {"grpc-pd-disagg-test"}),
        (["src/routers/factory.rs"], PERF_JOBS | PD_JOBS),
        (["src/policies/registry.rs"], PERF_JOBS | PD_JOBS),
        (["src/routers/http/dp_utils.rs"], PERF_JOBS | PD_JOBS),
        (["src/policies/factory.rs"], PD_ROUTER_JOBS),
        (["src/routers/http/vllm_pd_router.rs"], PD_ROUTER_JOBS),
        (["src/routers/http/pd_request_error.rs"], PD_ROUTER_JOBS),
        (["src/routers/http/producer_stream.rs"], PERF_JOBS | {"grpc-pd-disagg-test"}),
        (
            ["src/routers/http/pd_kv_state.rs"],
            AGENTX_JOBS | {"router-policy-pd-disagg-perf-e2e"},
        ),
        (
            ["src/routers/http/router.rs"],
            AGENTX_JOBS | {"grpc-perf-e2e", "router-policy-perf-e2e"},
        ),
        (["docker/Dockerfile.ci"], PERF_JOBS | POWER_OF_TWO_JOBS),
        ([".buildkite/ci_apt_packages.conf"], PERF_JOBS | POWER_OF_TWO_JOBS),
        ([".buildkite/scripts/install_packages.sh"], PERF_JOBS | PD_JOBS),
        (["pytest.ini"], PYTEST_GPU_JOBS),
        (["conftest.py"], PYTEST_GPU_JOBS),
        (["tests/python/conftest.py"], PYTEST_GPU_JOBS),
        (["tests/python/integration/conftest.py"], {"grpc-pd-disagg-test"}),
        (["tests/python/helpers/fixtures/hardware.py"], PYTEST_GPU_JOBS),
        (["tests/python/helpers/worker_manager.py"], PYTEST_GPU_JOBS),
        (["tests/python/helpers/client.py"], PYTEST_GPU_JOBS),
        (["tests/python/helpers/mark.py"], PYTEST_GPU_JOBS),
        (["tests/python/helpers/ports.py"], PYTEST_GPU_JOBS),
        (["tests/python/helpers/process.py"], PYTEST_GPU_JOBS),
        (
            ["tests/python/helpers/completion_validation.py"],
            PYTEST_GPU_JOBS | {"pd-disagg-moriio-rdma-test"},
        ),
        (
            ["tests/python/e2e/perf/router_policy/data/extract_agentx_ci.py"],
            POLICY_JOBS | AGENTX_JOBS,
        ),
        (
            ["src/policies/consistent_hash.rs", "src/policies/kv_aware.rs"],
            MORI_JOBS | POLICY_JOBS | AGENTX_JOBS,
        ),
        (["tests/python/e2e/pd_disagg_vllm/run_accuracy_test.sh"], {"pd-disagg-test"}),
        (
            ["tests/python/e2e/pd_disagg_vllm/run_grpc_pd_accuracy_test.sh"],
            {"grpc-pd-disagg-test"},
        ),
        (
            ["tests/python/e2e/pd_disagg_vllm/run_moriio_accuracy_test.sh"],
            {"pd-disagg-moriio-test"},
        ),
        (["tests/python/e2e/perf/baseline.py"], PERF_JOBS),
        (
            ["tests/python/e2e/perf/router_policy/stack_launcher.py"],
            POLICY_JOBS | AGENTX_JOBS,
        ),
        (["tests/python/e2e/perf/grpc/conftest.py"], {"grpc-perf-e2e"}),
        (["benches/backend/bench_prefix_kvhit.py"], {"grpc-perf-e2e"}),
        (["tests/python/e2e/pd_disagg_vllm/test_lm_eval_accuracy.py"], PD_JOBS),
        (
            ["tests/python/e2e/pd_disagg_vllm/run_moriio_rdma_accuracy_test.sh"],
            {"pd-disagg-moriio-rdma-test"},
        ),
    ],
)
def test_nightly_pr_upload(changes, expected, upload_test_steps):
    _, steps = upload_test_steps("upload-nightly-pipeline", changes)
    assert {step["key"] for step in steps if "key" in step} == expected | {
        "l1-encode-perf-e2e"
    }
    assert len(steps) == len(expected) + 4  # CPU jobs keep their existing conditions.


@pytest.mark.parametrize(
    ("layout", "job"),
    [
        ("pd_merge", "router-policy-perf-e2e"),
        ("pd_disagg", "router-policy-pd-disagg-perf-e2e"),
    ],
)
def test_nightly_policy_inputs_follow_layout(layout, job, upload_test_steps):
    cases = ROOT / "tests/python/e2e/perf/router_policy/cases"
    manifests = list(cases.glob(f"{layout}_*.json"))
    assert manifests
    inputs = set()
    for manifest in manifests:
        inputs.add(manifest.relative_to(ROOT).as_posix())
        case = json.loads(manifest.read_text(encoding="utf-8-sig"))
        if "workload_from" not in case:
            inputs.add(case["runtime"]["trace_path"])
    for path in sorted(inputs):
        _, steps = upload_test_steps("upload-nightly-pipeline", [path])
        expected = {"l1-encode-perf-e2e", job}
        if path.endswith(
            (
                "_cache_aware.json",
                "_competitors.json",
                "_program_kv_aware.json",
                "agentx-l4-pd-decode-c8.jsonl",
            )
        ):
            expected |= AGENTX_JOBS
        assert {step["key"] for step in steps if "key" in step} == expected, path


@pytest.mark.parametrize(
    ("variable", "value"),
    [
        ("BUILDKITE_SOURCE", "schedule"),
        ("NIGHTLY", "1"),
        ("ROCM_ONLY", "1"),
        ("RUN_ROCM_XGMI", "1"),
        ("RUN_ROCM_RDMA", "1"),
    ],
)
def test_full_nightly_upload(variable, value, monkeypatch, upload_pipeline, capsys):
    monkeypatch.setenv("BUILDKITE_PULL_REQUEST", "639")
    monkeypatch.setenv("BUILDKITE_PULL_REQUEST_BASE_BRANCH", "main")
    monkeypatch.setenv(variable, value)
    monkeypatch.setattr(
        upload_pipeline.subprocess,
        "check_output",
        lambda *a, **kw: pytest.fail("unexpected git diff"),
    )
    path = ROOT / ".buildkite/test-nightly.yml"
    assert upload_pipeline.main(["--filter-pr-changes", str(path)]) == 0
    assert capsys.readouterr().out == upload_pipeline.render(path)


@pytest.mark.parametrize(
    "name", ["test-ready.yml", "test-merge.yml", "test-nightly.yml"]
)
def test_source_file_dependency_paths_exist(name):
    pipeline = ROOT / ".buildkite" / name
    source = yaml.safe_load(pipeline.read_text(encoding="utf-8"))
    for step in _leaf_steps(source["steps"]):
        for dependency in step.get("source_file_dependencies", []):
            if name == "test-nightly.yml":
                assert dependency not in {"src/", "wit/"}
            path = ROOT / dependency
            if "*" in dependency:
                assert any(p.is_file() for p in path.parent.glob(path.name)), dependency
                continue
            exists = path.is_dir() if dependency.endswith("/") else path.is_file()
            assert exists, f"{name}: {step.get('key')} lists missing {dependency}"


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
    for original, expanded in zip(
        _leaf_steps(source["steps"]), _leaf_steps(rendered["steps"]), strict=True
    ):
        if "env" in original:
            assert expanded["env"] == original["env"]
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


@pytest.mark.parametrize("target", ["program", "smg", "dynamo"])
def test_nightly_agentx_job(upload_pipeline, target):
    pipeline = yaml.safe_load(
        upload_pipeline.render(ROOT / ".buildkite/test-nightly.yml")
    )
    (step,) = [
        item
        for item in _leaf_steps(pipeline["steps"])
        if item.get("key") == f"router-{target}-perf-e2e"
    ]
    pd = next(
        item
        for item in _leaf_steps(pipeline["steps"])
        if item.get("key") == "router-policy-pd-disagg-perf-e2e"
    )
    for key in ("AGENTX_CELL_GAP_SEC", "AGENTX_PORT_SETTLE_SEC"):
        assert step["env"][key] == pd["env"][key]
    pod = step["plugins"][0]["kubernetes"]["podSpec"]
    assert pod["containers"][0]["resources"]["limits"]["nvidia.com/gpu"] == 4
    assert pod["nodeSelector"]["vllm.ai/ci-pool"] == "l4-isolated"
    assert step["if"] == 'build.env("ROCM_ONLY") != "1"'
    assert "image-build" in step["depends_on"]
    command = "\n".join(step["command"])
    if target == "program":
        assert "test_router_policy_scenarios.py --program" in command
        assert "competitors/install.sh" not in command
    else:
        assert command.index(f"competitors/install.sh {target}") < command.index(
            f"test_router_policy_scenarios.py --competitor {target}"
        )
    assert "tests/python/e2e/results/perf/router_policy/**/*" in step["artifact_paths"]
    assert "tests/python/e2e/run/perf/router_policy/c*-*/**/*" in step["artifact_paths"]


@pytest.mark.parametrize(
    "changed_files,selected",
    [
        (None, True),
        (["src/kv_index/source/events/mooncake_store.rs"], True),
        (["tests/python/e2e/function/mooncake_store/real_worker.py"], True),
        (["tests/python/e2e/helpers/kv_runtime.py"], True),
        (["docker/Dockerfile.ci"], True),
        ([".buildkite/ci_apt_packages.conf"], True),
        ([".buildkite/test-ready.yml"], False),
        (
            [
                ".buildkite/test-ready.yml",
                "tests/python/e2e/function/mooncake_store/real_worker.py",
            ],
            True,
        ),
        ([".buildkite/ci_mirror_hardwares.yml"], True),
        ([".buildkite/scripts/upload_pipeline.py"], False),
        (["tests/python/e2e/perf/baseline.py"], False),
    ],
)
def test_ready_upload_selects_mooncake_smoke(
    changed_files, selected, upload_test_steps
):
    _, steps = upload_test_steps("upload-ready-pipeline", changed_files)
    jobs = [step for step in steps if step.get("key") == MOONCAKE_JOB]
    assert bool(jobs) is selected
    if jobs:
        (job,) = jobs
        assert job["depends_on"] == ["upload-ready-pipeline", "image-build"]
        assert job["if"] == 'build.env("ROCM_ONLY") != "1"'
        assert job["agents"]["queue"] == "l4-k8s"


def test_l1_encode_uses_cpu_and_downloads_mock_build_artifact(upload_pipeline):
    rendered = yaml.safe_load(
        upload_pipeline.render(ROOT / ".buildkite/test-nightly.yml")
    )
    cpu = next(s for s in rendered["steps"] if s.get("group") == "CPU Test")
    # A ready+nightly PR must still run L1; only the three duplicate CPU jobs skip.
    assert "if" not in cpu
    assert len(cpu["steps"]) == 4
    assert sum(s.get("key") == "l1-encode-perf-e2e" for s in cpu["steps"]) == 1
    duplicate_jobs = [s for s in cpu["steps"] if s.get("key") != "l1-encode-perf-e2e"]
    assert {s["label"] for s in duplicate_jobs} == {
        ":rust: Rust Unit Tests",
        ":rust: Rust Integration Tests",
        ":python: Python Tests",
    }
    for job in duplicate_jobs:
        assert " ".join(job["if"].split()) == (
            "build.branch == pipeline.default_branch || "
            '!(build.pull_request.labels includes "ready")'
        )
    step = next(s for s in cpu["steps"] if s.get("key") == "l1-encode-perf-e2e")
    assert step["agents"]["queue"] == "medium_cpu_queue_premerge"
    assert "image-build" not in step["depends_on"]
    assert "if" not in step
    plugin = step["plugins"][0]["docker#v5.11.0"]
    assert "CUDA_VISIBLE_DEVICES=" in plugin["environment"]
    assert {
        "BUILDKITE",
        "BUILDKITE_BUILD_ID",
        "BUILDKITE_COMMIT",
        "BUILDKITE_STEP_KEY",
        "BUILDKITE_JOB_ID",
        "BUILDKITE_RETRY_COUNT",
    } <= set(plugin["environment"])
    assert step["retry"]["automatic"][0] == {"exit_status": 42, "limit": 1}
    command = "\n".join(plugin["command"])
    assert 'artifact download "target/release/examples/mock_vllm_rs_serve"' in command
    assert "tests/python/e2e/perf/l1_encode/test_l1_encode.py" in command
    bootstrap = yaml.safe_load(
        (ROOT / ".buildkite/bootstrap-upload-steps.yml").read_text(encoding="utf-8")
    )
    build = next(
        s
        for s in _leaf_steps(bootstrap["steps"])
        if s.get("label") == ":rust: Build Rust (Release, full optimization)"
    )
    assert "target/release/examples/mock_vllm_rs_serve" in build["artifact_paths"]
