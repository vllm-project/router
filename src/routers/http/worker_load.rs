//! Worker-reported load for `power_of_two`.
//!
//! vLLM serves this at `GET /load` as `{"server_load": N}`. `GET /get_load`
//! and `{"load": N}` are not that endpoint.
//!
//! With `--enable-server-load-tracking` left off, that body is
//! `{"server_load": 0}` for every worker. Caching those zeros disables the
//! local in-flight fallback, so an all-zero poll is published as an empty map.

use std::collections::HashMap;

#[allow(dead_code)] // production poll is fetch_worker_load; tests lock this spelling
pub(super) fn worker_load_url(worker_url: &str) -> String {
    format!("{worker_url}/load")
}

#[allow(dead_code)] // production poll is fetch_worker_load; tests lock this spelling
pub(super) fn parse_worker_load(bytes: &[u8]) -> Option<isize> {
    crate::core::worker::parse_reported_server_load(bytes)
}

/// Keep a parsed sample. `None` is a failed probe and must not become `0`.
/// A negative report is invalid telemetry, not idle.
pub(super) fn insert_probe(
    samples: &mut HashMap<String, isize>,
    url: String,
    probe: Option<isize>,
) {
    if let Some(load) = probe.filter(|load| *load >= 0) {
        samples.insert(url, load);
    }
}

/// Cache a poll only when some worker reports a positive load.
///
/// A positive sample means tracking is on for this pool, so a `0` beside it
/// is a real idle worker and stays in the map. An all-zero poll, and a poll
/// whose every probe failed, is an empty map so selection uses `worker.load()`.
/// A worker with tracking left off can still report `0` next to a worker that
/// has tracking on. `/load` does not say which is which.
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
        assert_eq!(parse_worker_load(br#"{"server_load":-3}"#), None);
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
    fn a_failed_probe_is_omitted_and_an_all_error_poll_is_empty() {
        let mut samples = HashMap::new();
        insert_probe(&mut samples, "http://busy:8000".to_string(), Some(4));
        insert_probe(&mut samples, "http://idle:8000".to_string(), Some(0));
        insert_probe(&mut samples, "http://down:8000".to_string(), None);
        insert_probe(&mut samples, "http://neg:8000".to_string(), Some(-3));
        let published = loads_for_policy(samples);
        assert_eq!(published.get("http://busy:8000"), Some(&4));
        assert_eq!(published.get("http://idle:8000"), Some(&0));
        assert!(!published.contains_key("http://down:8000"));
        assert!(!published.contains_key("http://neg:8000"));

        let mut failed = HashMap::new();
        insert_probe(&mut failed, "http://a:8000".to_string(), None);
        insert_probe(&mut failed, "http://b:8000".to_string(), None);
        assert!(loads_for_policy(failed).is_empty());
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
