"""Execute the RDMA harness with mocked external services; inspect CLI isolation.

No GPU/SSH/RDMA claim is made: the real lease adapter is tested in the infra repo.
"""

import json
import os
from pathlib import Path
import shlex
import subprocess
import sys

import pytest
import yaml

pytestmark = [pytest.mark.ready, pytest.mark.cpu]
ROOT = Path(__file__).resolve().parents[3]
SCRIPT = ROOT / "tests/python/e2e/pd_disagg_vllm/run_moriio_rdma_accuracy_test.sh"


@pytest.mark.skipif(os.name == "nt", reason="Linux shell/process boundary test")
@pytest.mark.parametrize("shared", [False, True])
def test_harness_uses_both_node_grants_and_keeps_legacy_arguments(tmp_path, shared):
    def executable(name, content):
        path = tmp_path / name
        path.write_text(content)
        path.chmod(0o700)
        return path

    calls = tmp_path / "docker.jsonl"
    executable(
        "docker",
        "#!/usr/bin/env python3\nimport json,os,sys\n"
        "with open(os.environ['CALLS'],'a') as f: f.write(json.dumps([os.getenv('TEST_NODE','local'),sys.argv[1:]])+'\\n')\n"
        "if sys.argv[1:2]==['inspect']: print('true')\n",
    )
    executable("ssh", '#!/bin/bash\nexport TEST_NODE=remote\nexec bash -c "${@: -1}"\n')
    executable("curl", '#!/bin/sh\nprintf \'{"choices":[{"text":"Paris"}]}\'\n')
    router = executable(
        "router",
        '#!/bin/bash\nprintf "%s\\n" "$@" >"$ROUTER_CALLS"\n'
        "trap 'exit 0' TERM\nwhile :; do sleep 0.1; done\n",
    )
    env = {
        **os.environ,
        "PATH": str(tmp_path) + ":" + os.environ["PATH"],
        "CALLS": str(calls),
        "ROUTER_BIN": str(router),
        "ROUTER_CALLS": str(tmp_path / "router-args"),
        "ROUTER_METRICS_PORT": "29999",
        "LOG_DIR": str(tmp_path / "target/ci-logs/moriio-rdma-smoke"),
        "SMOKE_ONLY": "true",
        "RUN_PD_LIFECYCLE": "false",
        "HF_CACHE_DIR": str(tmp_path),
        "WORKER_HF_CACHE_DIR": str(tmp_path),
    }
    for key in ("AMD_CI_JOB_LEASE", "AMD_CI_NODES"):
        env.pop(key, None)
    env["AMD_CI_NODES"] = "2"  # Both shared and exclusive jobs declare topology.
    wrapper = ""
    if shared:
        env.update(AMD_CI_JOB_LEASE="test-grant", AMD_CI_NODES="2")
        adapter = tmp_path / "adapter.sh"
        adapter.write_text(f"""WORKER_SSH_HOST=leased-worker
P_GPU_COUNT=2
D_GPU_COUNT=2
PREFILL_CONTAINER=leased-p
DECODE_CONTAINER=leased-d
EVAL_CONTAINER=leased-eval
HF_CACHE_DIR={shlex.quote(str(tmp_path))}
WORKER_HF_CACHE_DIR={shlex.quote(str(tmp_path))}
PREFILL_PORT=15000
DECODE_PORT=16000
ROUTER_PORT=15001
ROUTER_METRICS_PORT=15005
PROXY_PING_PORT=15002
PREFILL_HANDSHAKE_PORT=15003
DECODE_HANDSHAKE_PORT=16003
PREFILL_NOTIFY_PORT=15004
DECODE_NOTIFY_PORT=16004
COORDINATOR_FABRIC_IP=192.168.200.11
WORKER_FABRIC_IP=192.168.200.12
P_DOCKER_ARGS=(--device=/dev/kfd --device=/dev/dri/renderD130 --device=/dev/dri/renderD131 --device=/dev/infiniband/uverbs2 --network=host --label=amd-ci-lease=p -e HIP_VISIBLE_DEVICES=0,1 -e MORI_DEVICE_NIC=mlx5_2)
D_DOCKER_ARGS=(--device=/dev/kfd --device=/dev/dri/renderD134 --device=/dev/dri/renderD135 --device=/dev/infiniband/uverbs3 --network=host --label=amd-ci-lease=d -e HIP_VISIBLE_DEVICES=0,1 -e MORI_DEVICE_NIC=mlx5_3)
EVAL_DOCKER_ARGS=(--label=amd-ci-lease=p --cpus=1 --memory=2147483648)
""")
        # Intercept only the operator adapter. Docker's Python remains real.
        wrapper = f'python3() {{ if [[ $1 == /usr/local/lib/amd-ci/shared/rdma_environment.py ]]; then cat {shlex.quote(str(adapter))}; else command python3 "$@"; fi; }}\nexport -f python3\n'
    result = subprocess.run(
        ["bash", "-c", wrapper + "bash " + shlex.quote(str(SCRIPT))],
        env=env,
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert result.returncode == 0, result.stderr
    router_args = Path(env["ROUTER_CALLS"]).read_text().splitlines()
    assert router_args[router_args.index("--prometheus-port") + 1] == (
        "15005" if shared else "29999"
    )
    workflow = yaml.safe_load((ROOT / ".buildkite/test-merge.yml").read_text())
    smoke = next(
        s for s in workflow["steps"] if s.get("key") == "pd-disagg-moriio-rdma-smoke"
    )
    artifacts = {
        p for pattern in smoke["artifact_paths"] for p in tmp_path.glob(pattern)
    }
    log_dir = Path(env["LOG_DIR"] + ("-leased-p" if shared else ""))
    assert {
        log_dir / name for name in ("prefill.log", "decode.log", "router.log")
    } <= artifacts
    # Smoke only collects logs, never a stale lifecycle success report.
    stale = log_dir / "pd-lifecycle.json"
    stale.write_text('{"passed": true}')
    assert all(
        stale not in tmp_path.glob(pattern) for pattern in smoke["artifact_paths"]
    )
    recorded = [json.loads(line) for line in calls.read_text().splitlines()]
    servers = [(host, args) for host, args in recorded if "serve" in args]
    assert len(servers) == 2
    assert [host for host, _ in servers] == ["local", "remote"]
    for index, (_, args) in enumerate(servers):
        assert args[args.index("--tensor-parallel-size") + 1] == (
            "2" if shared else "1"
        )
        assert ("--privileged" in args) == (not shared)
        if shared:
            assert "--ipc" not in args
            assert "--device=/dev/dri/renderD" + str(130 + 4 * index) in args
            assert "--device=/dev/infiniband/uverbs" + str(2 + index) in args
            connector = json.loads(args[args.index("--kv-transfer-config") + 1])[
                "kv_connector_extra_config"
            ]
            assert connector["http_port"] == 15000 + 1000 * index
            assert connector["proxy_ping_port"] == 15002
    if shared:
        removals = [args for _, args in recorded if args[:2] == ["rm", "-f"]]
        assert removals and all(
            all(name.startswith("leased-") for name in args[2:]) for args in removals
        )


@pytest.mark.skipif(os.name == "nt", reason="Linux shell boundary test")
def test_missing_two_node_admission_stops_before_host_commands(tmp_path):
    env = {**os.environ, "AMD_CI_NODES": "2"}
    env.pop("AMD_CI_JOB_LEASE", None)
    sys.path.insert(0, str(ROOT / ".buildkite/scripts"))
    from upload_pipeline import expand_steps, load_presets

    step = expand_steps(
        [
            {
                "mirror_hardwares": "mi300_rdma",
                "resources": {"nodes": 2, "gpus_per_node": 1},
                "command": "echo WORKLOAD_RAN",
            }
        ],
        load_presets(),
    )[0]
    result = subprocess.run(
        ["bash", "-c", step["command"].replace("$$", "$")],
        env=env,
        capture_output=True,
        text=True,
        timeout=5,
    )
    assert result.returncode != 0
    assert "WORKLOAD_RAN" not in result.stdout
    assert "admission hook is missing" in result.stderr
