# Sourced by the 1P1D ready smokes. Keep the accuracy jobs unchanged.
export VLLM_KV_EVENTS_USE_INT_BLOCK_HASHES=0
read -r BYPASS_TOPIC < /proc/sys/kernel/random/uuid
BYPASS_HASH_ARGS=(--prefix-caching-hash-algo sha256_cbor)
BYPASS_DECODE_ARGS=(--enable-prefix-caching --kv-events-config \
  '{"enable_kv_cache_events":true,"publisher":"zmq","endpoint":"tcp://127.0.0.1:5557","replay_endpoint":"tcp://127.0.0.1:5558","topic":"'"$BYPASS_TOPIC"'"}')

check_prefill_bypass() {
  PYTHONPATH="$SCRIPT_DIR/../../../..${PYTHONPATH:+:$PYTHONPATH}" \
    python3 "$SCRIPT_DIR/prefill_bypass.py" --router "$1" --prefill "$2" --decode "$3" \
      --model "$4" --block-size "$5" --topic "$BYPASS_TOPIC"
}
