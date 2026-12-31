"""Expose the Python gRPC worker's vLLM registry on its reserved metrics port."""

import sys


if __name__ == "__main__":
    from prometheus_client import start_http_server
    from vllm.entrypoints.cli.main import main

    start_http_server(int(sys.argv.pop(1)), addr="127.0.0.1")
    main()
