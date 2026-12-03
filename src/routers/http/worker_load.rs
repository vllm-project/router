//! Worker-reported load for `power_of_two`.
//!
//! vLLM serves this at `GET /load` as `{"server_load": N}`. `GET /get_load`
//! and `{"load": N}` are not that endpoint.
//!
//! With `--enable-server-load-tracking` left off, that body is
//! `{"server_load": 0}` for every worker. Caching those zeros disables the
//! local in-flight fallback, so an all-zero poll is published as an empty map.

use std::collections::HashMap;

pub(super) fn worker_load_url(worker_url: &str) -> String {
    format!("{worker_url}/load")
}

pub(super) fn parse_worker_load(bytes: &[u8]) -> Option<isize> {
    let data: serde_json::Value = serde_json::from_slice(bytes).ok()?;
    data.get("server_load")
        .and_then(|v| v.as_i64())
        .map(|v| v as isize)
}

/// Cache a poll only when some worker reports a positive load.
///
/// A positive sample means tracking is on, so a `0` beside it is a real idle
/// worker and stays in the map. An all-zero poll is the tracking-disabled
/// default and must not replace `worker.load()`.
pub(super) fn loads_for_policy(samples: HashMap<String, isize>) -> HashMap<String, isize> {
    if samples.values().any(|&load| load > 0) {
        samples
    } else {
        HashMap::new()
    }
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
        assert_eq!(parse_worker_load(br#"{"server_load":0}"#), Some(0));
        assert_eq!(parse_worker_load(br#"{"load":7}"#), None);
        assert_eq!(parse_worker_load(br#"not-json"#), None);
    }

    #[test]
    fn all_zero_poll_stays_out_of_the_cache() {
        let mut samples = HashMap::new();
        samples.insert("http://busy:8000".to_string(), 0);
        samples.insert("http://idle:8000".to_string(), 0);
        assert!(loads_for_policy(samples).is_empty());
        assert!(loads_for_policy(HashMap::new()).is_empty());
    }

    #[test]
    fn a_positive_poll_keeps_an_idle_zero() {
        let mut samples = HashMap::new();
        samples.insert("http://idle:8000".to_string(), 0);
        samples.insert("http://busy:8000".to_string(), 4);
        let published = loads_for_policy(samples);
        assert_eq!(published.get("http://idle:8000"), Some(&0));
        assert_eq!(published.get("http://busy:8000"), Some(&4));
    }
}
