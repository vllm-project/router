# Build from the repository root; this does not change the existing CI image.
ARG VLLM_IMAGE=vllm/vllm-openai:v0.30.0
FROM ${VLLM_IMAGE}
ARG PIP_INDEX_URL=https://pypi.org/simple
RUN apt-get update && apt-get install -y --no-install-recommends \
    libibverbs1 ibverbs-providers librdmacm1 libnuma1 \
    && rm -rf /var/lib/apt/lists/*
RUN python3 -m pip install --no-cache-dir --index-url "${PIP_INDEX_URL}" \
    mooncake-transfer-engine-cuda13==0.3.14 pytest==9.2.0 \
    requests psutil pyzmq msgpack cbor2 prometheus-client setuptools wheel
COPY pyproject.toml setup.py README.md /opt/router-plugin/
COPY py_src /opt/router-plugin/py_src
RUN VLLM_ROUTER_BUILD_NO_RUST=1 python3 -m pip install \
    --force-reinstall --no-deps --no-build-isolation /opt/router-plugin
RUN python3 -c 'from importlib.metadata import version; assert version("vllm") == "0.30.0", version("vllm")'
ENTRYPOINT ["python3"]
