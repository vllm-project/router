//! Worker-reported load for `power_of_two`.
//!
//! vLLM serves this at `GET /load` as `{"server_load": N}`. `GET /get_load`
//! and `{"load": N}` are not that endpoint.

pub(super) fn worker_load_url(worker_url: &str) -> String {
    format!("{worker_url}/load")
}

pub(super) fn parse_worker_load(bytes: &[u8]) -> Option<isize> {
    let data: serde_json::Value = serde_json::from_slice(bytes).ok()?;
    data.get("server_load")
        .and_then(|v| v.as_i64())
        .map(|v| v as isize)
}

#[cfg(all(test, feature = "cpu", feature = "ready"))]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    use super::*;

    #[test]
    fn url_is_the_vllm_load_endpoint() {
        let url = worker_load_url("http://worker:8000");
        assert_eq!(url, "http://worker:8000/load");
        assert!(!url.contains("get_load"));
    }

    #[test]
    fn parse_reads_server_load_and_ignores_the_old_field() {
        assert_eq!(parse_worker_load(br#"{"server_load":7}"#), Some(7));
        assert_eq!(parse_worker_load(br#"{"load":7}"#), None);
        assert_eq!(parse_worker_load(br#"not-json"#), None);
    }
}
