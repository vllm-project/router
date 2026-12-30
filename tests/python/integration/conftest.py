import importlib
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest


@pytest.fixture
def mock_worker(mock_worker_manager):
    """Start a single healthy mock worker; returns (process, url, worker_id)."""
    return mock_worker_manager.start_worker()


@pytest.fixture
def mock_workers(mock_worker_manager):
    """Factory to start N healthy mock workers with custom args."""
    return mock_worker_manager.start_workers


@pytest.fixture(scope="session")
def kv_st_runtime(tmp_path_factory):
    """Generate Python wire bindings from the crate locked by the binary.

    Requires `cargo build --bin vllm-router` and `pip install -e '.[dev]'`.
    Missing prerequisites fail explicitly, including in CI; no silent skips or
    network model downloads. Cargo's offline metadata also honors target-dir.
    """
    from grpc_tools import protoc
    import grpc_tools

    try:
        import tomllib
    except ModuleNotFoundError:
        import tomli as tomllib

    repo = Path(__file__).resolve().parents[3]
    metadata = json.loads(
        subprocess.check_output(
            [
                "cargo",
                "metadata",
                "--offline",
                "--locked",
                "--format-version",
                "1",
                "--no-deps",
            ],
            cwd=repo,
            text=True,
        )
    )
    # Full metadata can try to download unused cross-target/dev dependencies,
    # even after a successful binary build. Read the locked registry version
    # or Git revision and reuse the sources Cargo unpacked for that build.
    with (repo / "Cargo.lock").open("rb") as lock_file:
        packages = tomllib.load(lock_file)["package"]
    locked = [p for p in packages if p["name"] == "vllm-proto"]
    assert len(locked) == 1, "Expected one locked vllm-proto package"
    proto = locked[0]
    cargo_home = Path(os.environ.get("CARGO_HOME", Path.home() / ".cargo"))
    if proto["source"].startswith("git+"):
        revision = proto["source"].rsplit("#", 1)[1]
        checkouts = cargo_home / "git" / "checkouts"
        # Cargo abbreviates the checkout name. Verify the full locked commit.
        sources = []
        for path in checkouts.glob(f"vllm-*/{revision[:7]}*/rust/proto"):
            head = subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=path, text=True
            )
            if head.strip() == revision:
                sources.append(path)
    else:
        sources = list(
            (cargo_home / "registry" / "src").glob(f"*/vllm-proto-{proto['version']}")
        )
    assert sources, "Build the router first to unpack its locked vllm-proto crate"
    proto_dir = sources[0]
    target = Path(metadata["target_directory"])
    suffix = ".exe" if sys.platform == "win32" else ""
    binary = os.environ.get("VLLM_ROUTER_TEST_BIN") or next(
        (
            target / mode / f"vllm-router{suffix}"
            for mode in ("debug", "release")
            if (target / mode / f"vllm-router{suffix}").is_file()
        ),
        None,
    )
    assert binary and Path(binary).is_file(), (
        "Build the router first: cargo build --bin vllm-router"
    )
    output = tmp_path_factory.mktemp("kv-proto")
    result = protoc.main(
        [
            "grpc_tools.protoc",
            f"-I{output}",
            f"-I{proto_dir}",
            f"-I{Path(grpc_tools.__file__).parent / '_proto'}",
            f"--python_out={output}",
            f"--grpc_python_out={output}",
            str(proto_dir / "control.proto"),
            str(proto_dir / "inference.proto"),
        ]
    )
    assert result == 0, "Failed to generate locked vllm-proto bindings"
    sys.path.insert(0, str(output))
    try:
        bindings = tuple(
            importlib.import_module(name)
            for name in (
                "control_pb2",
                "control_pb2_grpc",
                "inference_pb2",
                "inference_pb2_grpc",
            )
        )
        yield bindings, binary
    finally:
        sys.path.remove(str(output))


@pytest.fixture
def kv_workers(kv_st_runtime):
    from tests.python.helpers.mock_worker import GrpcKvWorker

    workers = []

    def start(**kwargs):
        worker = GrpcKvWorker(
            kv_st_runtime[0], worker_id=f"worker-{len(workers)}", **kwargs
        )
        workers.append(worker)
        return worker

    try:
        yield start
    finally:
        for worker in workers:
            worker.close()


@pytest.fixture
def kv_tokenizer(tmp_path):
    """Small local tokenizer; real chat rendering/encoding, predictable blocks."""
    vocab = {"[UNK]": 0, **{f"t{i}": i + 1 for i in range(512)}}
    (tmp_path / "tokenizer.json").write_text(
        json.dumps(
            {
                "version": "1.0",
                "truncation": None,
                "padding": None,
                "added_tokens": [],
                "normalizer": None,
                "pre_tokenizer": {"type": "WhitespaceSplit"},
                "post_processor": None,
                "decoder": None,
                "model": {"type": "WordLevel", "vocab": vocab, "unk_token": "[UNK]"},
            }
        )
    )
    (tmp_path / "config.json").write_text(
        json.dumps(
            {
                "model_type": "llama",
                "vocab_size": len(vocab),
            }
        )
    )
    (tmp_path / "tokenizer_config.json").write_text(
        json.dumps(
            {
                "chat_template": "{% for message in messages %}{{ message['content'] }}{% endfor %}",
            }
        )
    )
    return tmp_path
