#!/usr/bin/env bash
# Install on top of the repository NVIDIA CI image, one competitor per job.
set -euo pipefail
case "${1:-}" in
    # vLLM 0.35+ requires a servicer that passes collect_stats to CoreEngineProcManager.
    smg) packages=(smg==1.18.0 smg-grpc-servicer==0.19.0 smg-grpc-proto==0.9.0) ;;
    # The Dynamo vllm extra would replace the CI engine. Use its gRPC sidecar.
    dynamo) packages=(ai-dynamo==1.6.0 ai-dynamo-runtime==1.6.0) ;;
    *) echo "Usage: $0 smg|dynamo" >&2; exit 2 ;;
esac
# Keep all CUDA/engine dependencies that were resolved by the CI image.
# Pin the NIXL version as well, so both competitors use the same transfer library.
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
uv pip install --python "$(command -v python)" \
    --constraint "$constraints" vllm agentinfer "${packages[@]}"

if [[ "$1" == smg ]]; then
    python -m smg.cli launch --help >/dev/null
else
    python -m dynamo.vllm.sidecar --help >/dev/null
    python -m dynamo.frontend --help >/dev/null
    python -m tests.python.e2e.perf.router_policy.competitors.launch
fi
