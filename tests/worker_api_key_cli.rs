#![cfg(all(feature = "cpu", feature = "ready"))]

use std::process::Command;

#[test]
fn cli_does_not_print_worker_api_key() {
    for args in [
        vec!["--api-key", "worker-secret", "--help"],
        vec!["--api-key=worker-secret", "--help"],
    ] {
        let output = Command::new(env!("CARGO_BIN_EXE_vllm-router"))
            .args(args)
            .output()
            .expect("run vllm-router");
        assert!(output.status.success());
        let combined = format!(
            "{}{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
        assert!(!combined.contains("worker-secret"), "{combined}");
    }
}
