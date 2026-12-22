"""Download fixed public checkpoints before the offline GPU test run."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

REVISIONS = {
    "Qwen/Qwen3-0.6B": "c1899de289a04d12100db370d81485cdf75e47ca",
    "Qwen/Qwen2.5-0.5B-Instruct": "7ae557604adf67be50417f59c2c2f167def9a775",
    "Qwen/Qwen3.5-0.8B": "2fc06364715b967f1860aea9cf38778875588b17",
    "Qwen/Qwen3.5-2B": "15852e8c16360a2fea060d615a32b45270f8a8fc",
}


def main():
    from huggingface_hub import snapshot_download

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    args = parser.parse_args()
    manifest = {}
    for name, revision in REVISIONS.items():
        path = Path(
            snapshot_download(
                name,
                revision=revision,
                cache_dir=str(args.cache.resolve()),
                allow_patterns=[
                    "*.json",
                    "*.safetensors",
                    "*.model",
                    "*.tiktoken",
                    "*.txt",
                    "*.jinja",
                    "*.jinja2",
                ],
                max_workers=2,
            )
        )
        manifest[name] = {"path": str(path), "revision": revision}
        args.manifest.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        print(f"Ready: {name}@{revision}", flush=True)


if __name__ == "__main__":
    main()
