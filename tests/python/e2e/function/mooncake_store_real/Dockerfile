# Build from the repository root; this does not change the existing CI image.
ARG VLLM_IMAGE=vllm/vllm-openai:v0.34.0
FROM ${VLLM_IMAGE}
RUN python3 -m pip install --no-cache-dir \
    mooncake-transfer-engine-cuda13==0.3.14 pytest==9.2.0 \
    requests psutil pyzmq msgpack cbor2 prometheus-client
COPY pyproject.toml setup.py README.md /opt/router-plugin/
COPY py_src /opt/router-plugin/py_src
RUN VLLM_ROUTER_BUILD_NO_RUST=1 python3 -m pip install \
    --no-deps --no-build-isolation /opt/router-plugin
ENTRYPOINT ["python3"]
