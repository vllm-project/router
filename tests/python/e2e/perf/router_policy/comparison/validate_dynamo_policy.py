"""Parse both policy profiles with the installed native Dynamo runtime."""

import sys
import tempfile
from pathlib import Path

import yaml

from tests.python.e2e.perf.router_policy.comparison.gateways import dynamo_policy


def main():
    from dynamo.common.configuration.groups.router_args import build_router_config
    from dynamo.frontend.main import parse_args

    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "policy.yaml"
        for disaggregated in (False, True):
            path.write_text(yaml.safe_dump(dynamo_policy(disaggregated)))
            sys.argv = [
                "dynamo.frontend",
                "--router-mode",
                "kv",
                "--router-policy-config",
                str(path),
                "--router-session-affinity-mode",
                "soft",
                "--router-session-affinity-ttl-secs",
                "1800",
            ]
            config, _, _ = parse_args()
            build_router_config(config)
            print(f"Dynamo policy parsed, disaggregated={disaggregated}")


if __name__ == "__main__":
    main()
