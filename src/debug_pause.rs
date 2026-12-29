// GDB timing tests pause inside a task. Hand its scheduler core to Tokio
// before stopping, so I/O and queued KV events can run on other workers.
// These functions are absent from release builds and are never called by
// normal request handling.
#[no_mangle]
pub extern "C" fn vllm_router_debug_pause() {
    tokio::task::block_in_place(vllm_router_debug_pause_point);
}

#[inline(never)]
fn vllm_router_debug_pause_point() {
    std::hint::black_box(());
}

pub fn retain_symbols() {
    std::hint::black_box(vllm_router_debug_pause as extern "C" fn());
}
