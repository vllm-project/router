#!/usr/bin/env bash
# Source once per Nightly job before starting the router policy pytest suite.

router_policy_default_model="Qwen/Qwen3-4B-Instruct-2507"
router_policy_model="${MODEL:-${router_policy_default_model}}"
router_policy_snapshot="$(python - "${router_policy_model}" "${router_policy_default_model}" <<'PY'
import json
import sys
import time
from pathlib import Path

model, default_model = sys.argv[1:]
local_model = Path(model).expanduser()
if local_model.is_dir():
    print(local_model.resolve())
    raise SystemExit(0)

from huggingface_hub import snapshot_download
from huggingface_hub.errors import LocalEntryNotFoundError

# Pin the default to the revision used by the Nightly benchmarks. Other
# repositories use their default revision and may have a different layout.
revision = "cdbee75f17c01a7cc42f958dc650907174af0554" if model == default_model else None
print(f"[router_policy] Preparing {model}@{revision or 'main'}", file=sys.stderr)

for attempt in range(2):
    try:
        snapshot = Path(snapshot_download(repo_id=model, revision=revision)).resolve()
        if revision is not None:
            # The Hub client can fall back to a partially populated cache.
            index_path = snapshot / "model.safetensors.index.json"
            index = json.loads(index_path.read_text(encoding="utf-8"))
            required = {
                "config.json",
                "generation_config.json",
                "tokenizer.json",
                "tokenizer_config.json",
                *index["weight_map"].values(),
            }
            missing = sorted(name for name in required if not (snapshot / name).is_file())
            if missing:
                raise FileNotFoundError(
                    f"Incomplete model snapshot {snapshot}: {', '.join(missing)}"
                )
        break
    except (LocalEntryNotFoundError, FileNotFoundError) as exc:
        if attempt == 1:
            raise
        print(f"[router_policy] Snapshot unavailable, retrying in 3 seconds: {exc}", file=sys.stderr)
        time.sleep(3)

print(snapshot)
PY
)" || return $?

export MODEL="${router_policy_snapshot}"
export VLLM_ROUTER_MODEL="${VLLM_ROUTER_MODEL:-${router_policy_model}}"
echo "[router_policy] Using local model snapshot ${MODEL}"
unset router_policy_default_model router_policy_model router_policy_snapshot
