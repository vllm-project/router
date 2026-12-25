#!/usr/bin/env bash
# Install on top of the repository NVIDIA CI image, in the comparison job.
set -euo pipefail
requirements="$(dirname "$0")/requirements.txt"
# Keep all CUDA/engine dependencies that were resolved by the CI image.
# Pin the NIXL version as well, so both gateways use the same transfer library.
constraints=$(mktemp)
trap 'rm -f "$constraints"' EXIT
python - "$constraints" <<'PY'
import importlib.metadata as m
import sys
from pathlib import Path
names = ("torch", "torchvision", "torchaudio", "triton", "nixl", "nixl-cu13", "vllm", "agentinfer", "transformers", "tokenizers", "numpy")
lines = []
for name in names:
    try:
        lines.append(f"{name}=={m.version(name)}")
    except m.PackageNotFoundError:
        pass
Path(sys.argv[1]).write_text("\n".join(lines) + "\n")
PY
uv pip install --python "$(command -v python)" --torch-backend=cu130 \
    --constraint "$constraints" --requirement "$requirements"
python - <<'PY'
from importlib.metadata import version
for name, expected in (("vllm", "0.30.0"), ("agentinfer", "0.2.0"), ("ai-dynamo", "1.6.0"), ("smg", "1.14.0"), ("smg-grpc-servicer", "0.15.0")):
    actual = version(name).split("+")[0]
    print(name, actual)
    assert actual == expected, (name, actual, expected)
PY

# Fail before reserving model-serving resources for an incompatible gateway.
python -m smg.cli launch --help >/dev/null
python -m dynamo.vllm.sidecar --help >/dev/null
python -m dynamo.frontend --help >/dev/null
python -m tests.python.e2e.perf.router_policy.comparison.validate_dynamo_policy
