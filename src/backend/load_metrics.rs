use std::{collections::HashMap, time::Duration};

use smallvec::SmallVec;
use url::Url;

use crate::protocols::prometheus_text::samples;

const RUNNING: &str = "vllm:num_requests_running";
const WAITING: &str = "vllm:num_requests_waiting";
const MAX_SCRAPE_BYTES: usize = 4 * 1024 * 1024;

#[derive(Debug, thiserror::Error)]
pub(crate) enum ScrapeError {
    #[error("request timed out")]
    Timeout,
    #[error("HTTP request or response body could not be read")]
    Request,
    #[error("HTTP status {0}")]
    Status(reqwest::StatusCode),
    #[error("response exceeds the 4 MiB limit")]
    Oversized,
    #[error("malformed worker metrics response")]
    InvalidMetrics,
}

impl From<reqwest::Error> for ScrapeError {
    fn from(error: reqwest::Error) -> Self {
        if error.is_timeout() {
            Self::Timeout
        } else {
            Self::Request
        }
    }
}

pub(crate) async fn scrape(
    client: &reqwest::Client,
    url: &Url,
    timeout: Duration,
) -> Result<EngineLoads, ScrapeError> {
    let mut response = client.get(url.clone()).timeout(timeout).send().await?;
    if !response.status().is_success() {
        return Err(ScrapeError::Status(response.status()));
    }
    if response
        .content_length()
        .is_some_and(|length| length > MAX_SCRAPE_BYTES as u64)
    {
        return Err(ScrapeError::Oversized);
    }
    let mut body = Vec::new();
    while let Some(chunk) = response.chunk().await? {
        if chunk.len() > MAX_SCRAPE_BYTES - body.len() {
            return Err(ScrapeError::Oversized);
        }
        body.extend_from_slice(&chunk);
    }
    let text = std::str::from_utf8(&body).map_err(|_| ScrapeError::InvalidMetrics)?;
    parse_loads(text).ok_or(ScrapeError::InvalidMetrics)
}

pub(crate) struct EngineLoads {
    ranked: SmallVec<[(usize, usize); 1]>,
    aggregate: Option<usize>,
}

impl EngineLoads {
    pub(crate) fn load_for(&self, rank: Option<usize>) -> Option<usize> {
        match rank {
            Some(rank) => {
                let index = self
                    .ranked
                    .binary_search_by_key(&rank, |&(rank, _)| rank)
                    .ok()?;
                Some(self.ranked[index].1)
            }
            None => self.aggregate,
        }
    }

    pub(crate) fn aggregate_covering(&self, previous_ranks: &mut Vec<usize>) -> Option<usize> {
        let total = self.aggregate?;
        if self.ranked.len() < previous_ranks.len()
            || previous_ranks
                .iter()
                .any(|&rank| self.load_for(Some(rank)).is_none())
        {
            return None;
        }
        if self.ranked.len() > previous_ranks.len() {
            previous_ranks.clear();
            previous_ranks.extend(self.ranked.iter().map(|&(rank, _)| rank));
        }
        Some(total)
    }
}

fn parse_loads(text: &str) -> Option<EngineLoads> {
    // A None key is unranked; a None value marks an invalid or duplicate count.
    let mut engines = HashMap::new();
    for sample in samples(text, &[RUNNING, WAITING]) {
        // An unreadable or ambiguous label set could duplicate any engine.
        let mut sample = sample?;
        sample.labels.sort_unstable_by_key(|(key, _)| *key);
        if sample.labels.windows(2).any(|pair| pair[0].0 == pair[1].0) {
            return None;
        }
        let slot = usize::from(sample.name == WAITING);
        let rank = match sample.labels.iter().find(|(key, _)| *key == "engine") {
            Some((_, value)) => Some(parse_digits(value)?),
            None => None,
        };
        let entry = engines.entry(rank).or_insert(Some([None, None]));
        if let Some(counts) = entry {
            if counts[slot].is_some() || sample.timestamp.is_some() {
                *entry = None;
            } else if let Some(count) = sample.value.and_then(parse_count) {
                counts[slot] = Some((sample.labels, count));
            } else {
                *entry = None;
            }
        }
    }
    let mut aggregate = (!engines.is_empty()
        && (engines.len() == 1 || !engines.contains_key(&None)))
    .then_some(0usize);
    let mut ranked = SmallVec::new();
    for (rank, counts) in engines {
        let total = counts.and_then(|[running, waiting]| {
            let (running_labels, running) = running?;
            let (waiting_labels, waiting) = waiting?;
            if running_labels != waiting_labels {
                return None;
            }
            running.checked_add(waiting)
        });
        aggregate = aggregate
            .zip(total)
            .and_then(|(sum, total)| sum.checked_add(total));
        if let Some(pair) = rank.zip(total) {
            ranked.push(pair);
        }
    }
    if ranked.is_empty() && aggregate.is_none() {
        return None;
    }
    ranked.sort_unstable_by_key(|&(rank, _)| rank);
    Some(EngineLoads { ranked, aggregate })
}

fn parse_count(value: &str) -> Option<usize> {
    let (mantissa, exponent) = match value.split_once(['e', 'E']) {
        Some((mantissa, exponent)) => (mantissa, exponent.parse::<i32>().ok()?),
        None => (value, 0),
    };
    let mantissa = mantissa.strip_prefix('+').unwrap_or(mantissa);
    let (whole, fraction) = mantissa.split_once('.').unwrap_or((mantissa, ""));
    let digits = whole.bytes().chain(fraction.bytes());
    if (whole.is_empty() && fraction.is_empty()) || !digits.clone().all(|b| b.is_ascii_digit()) {
        return None;
    }
    if digits.clone().all(|b| b == b'0') {
        return Some(0);
    }

    // Move the decimal point without rounding or parsing a float.
    let shift = exponent.checked_sub(i32::try_from(fraction.len()).ok()?)?;
    let len = whole.len() + fraction.len();
    let kept = if shift < 0 {
        len.checked_sub(shift.unsigned_abs() as usize)?
    } else {
        len
    };
    if !digits.clone().skip(kept).all(|b| b == b'0') {
        return None;
    }
    let count = digits.take(kept).try_fold(0usize, |n, digit| {
        n.checked_mul(10)?.checked_add(usize::from(digit - b'0'))
    })?;
    count.checked_mul(10usize.checked_pow(shift.max(0) as u32)?)
}

fn parse_digits(value: &str) -> Option<usize> {
    if !value.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    value.parse().ok()
}

#[cfg(all(test, feature = "cpu", feature = "ready"))]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    use super::*;

    const COMPLETE: &str = r#"
# TYPE vllm:num_requests_running gauge
vllm:num_requests_running{engine="0",model_name="m,} \"v\""} 1
vllm:num_requests_waiting{model_name="m,} \"v\"",engine="0"} 2.0
vllm:num_requests_running{engine="1",model_name="m"} 4e0
vllm:num_requests_waiting{engine="1",model_name="m"} 10e-1
"#;

    fn load(text: &str, rank: Option<usize>) -> Option<usize> {
        parse_loads(text)?.load_for(rank)
    }

    #[test]
    fn reads_exact_rank_and_aggregates_complete_engines() {
        assert_eq!(load(COMPLETE, Some(0)), Some(3));
        assert_eq!(load(COMPLETE, Some(1)), Some(5));
        assert_eq!(load(COMPLETE, Some(2)), None);
        assert_eq!(load(COMPLETE, None), Some(8));
    }

    #[test]
    fn timestamped_sample_invalidates_its_rank_but_not_other_ranks() {
        let text = COMPLETE.replace("10e-1", "10e-1 1234567890");
        assert_eq!(load(&text, Some(0)), Some(3));
        assert_eq!(load(&text, Some(1)), None);
        assert_eq!(load(&text, None), None);
    }

    #[test]
    fn unlabelled_zero_is_not_rank_zero_or_missing() {
        let zero = format!("{RUNNING}{{model_name=\"m\"}} 0\n{WAITING}{{model_name=\"m\"}} 0.0");
        assert_eq!(load(&zero, None), Some(0));
        assert_eq!(load(&zero, Some(0)), None);
        assert_eq!(load(&format!("{RUNNING} 0"), None), None);
        assert_eq!(load("# no samples\n", None), None);
        assert_eq!(load(&format!("{COMPLETE}{zero}"), None), None);
    }

    #[test]
    fn incomplete_ambiguous_and_overflowing_engines_do_not_contribute() {
        for sample in [
            format!("{RUNNING}{{engine=\"2\"}} 0"),
            format!("{RUNNING}{{engine=\"1\"}} 4"),
            format!("{RUNNING}{{engine=\"2\",model_name=\"a\"}} 4\n{WAITING}{{engine=\"2\",model_name=\"b\"}} 1"),
            format!("{RUNNING}{{engine=\"2\"}} {}\n{WAITING}{{engine=\"2\"}} 1", usize::MAX),
            format!("{RUNNING}{{engine=\"2\"}} {}\n{WAITING}{{engine=\"2\"}} 0", usize::MAX),
        ] {
            let text = format!("{COMPLETE}{sample}");
            assert_eq!(load(&text, Some(0)), Some(3), "{sample}");
            assert_eq!(load(&text, None), None, "{sample}");
        }
    }

    #[test]
    fn rejects_invalid_counts_and_labels() {
        let overflow = format!("{}0", usize::MAX);
        for count in [
            "-1",
            "0.5",
            "11e-1",
            "1e100",
            "NaN",
            "+Inf",
            "1 trailing",
            &overflow,
        ] {
            let text = format!("{RUNNING}{{engine=\"0\"}} {count}\n{WAITING}{{engine=\"0\"}} 1");
            assert_eq!(load(&text, Some(0)), None, "{count}");
        }
        for labels in [
            r#"engine="0",engine="1""#,
            r#"engine="0",model_name="a",model_name="b""#,
            r#"engine=0"#,
            r#"engine="invalid""#,
            r#"engine="0",model_name="bad\q""#,
        ] {
            let text = format!("{COMPLETE}{WAITING}{{{labels}}} 0");
            assert_eq!(load(&text, None), None, "{labels}");
        }
    }

    #[tokio::test]
    async fn scrape_requires_success_and_enforces_timeout() {
        use axum::{http::StatusCode, routing::get, Router};

        let app = Router::new()
            .route("/ok", get(|| async { COMPLETE }))
            .route(
                "/unrelated",
                get(|| async { "process_uptime_seconds 42\n" }),
            )
            .route(
                "/incomplete",
                get(|| async { "vllm:num_requests_running 0\n" }),
            )
            .route(
                "/failed",
                get(|| async { (StatusCode::SERVICE_UNAVAILABLE, COMPLETE) }),
            )
            .route("/stalled", get(std::future::pending::<&'static str>));
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let endpoint = Url::parse(&format!("http://{}", listener.local_addr().unwrap())).unwrap();
        let server = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
        let client = reqwest::Client::builder().no_proxy().build().unwrap();
        let timeout = Duration::from_secs(5);

        let loads = scrape(&client, &endpoint.join("ok").unwrap(), timeout)
            .await
            .unwrap();
        assert_eq!(loads.load_for(None), Some(8));
        assert!(matches!(
            scrape(&client, &endpoint.join("failed").unwrap(), timeout).await,
            Err(ScrapeError::Status(StatusCode::SERVICE_UNAVAILABLE))
        ));
        for path in ["unrelated", "incomplete"] {
            assert!(matches!(
                scrape(&client, &endpoint.join(path).unwrap(), timeout).await,
                Err(ScrapeError::InvalidMetrics)
            ));
        }
        let stalled = endpoint.join("stalled").unwrap();
        assert!(matches!(
            tokio::time::timeout(
                timeout,
                scrape(&client, &stalled, Duration::from_millis(25))
            )
            .await
            .expect("the scrape timeout should end the request"),
            Err(ScrapeError::Timeout)
        ));
        server.abort();
    }

    #[tokio::test]
    async fn scrape_bounds_response_bodies_with_or_without_content_length() {
        use std::convert::Infallible;

        use axum::{
            body::{Body, Bytes},
            routing::get,
            Router,
        };
        use futures_util::stream;

        let app = Router::new()
            .route(
                "/oversized",
                get(|| async { " ".repeat(MAX_SCRAPE_BYTES + 1) }),
            )
            .route(
                "/stream/{extra}",
                get(
                    |axum::extract::Path(extra): axum::extract::Path<usize>| async move {
                        let padding = vec![b' '; MAX_SCRAPE_BYTES - COMPLETE.len() + extra];
                        Body::from_stream(stream::iter([
                            Ok::<_, Infallible>(Bytes::from_static(COMPLETE.as_bytes())),
                            Ok(Bytes::from(padding)),
                        ]))
                    },
                ),
            );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let endpoint = Url::parse(&format!("http://{}", listener.local_addr().unwrap())).unwrap();
        let server = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
        let client = reqwest::Client::builder().no_proxy().build().unwrap();
        let timeout = Duration::from_secs(5);

        let exact = scrape(&client, &endpoint.join("stream/0").unwrap(), timeout)
            .await
            .unwrap();
        assert_eq!(exact.load_for(None), Some(8));
        for path in ["oversized", "stream/1"] {
            assert!(matches!(
                scrape(&client, &endpoint.join(path).unwrap(), timeout).await,
                Err(ScrapeError::Oversized)
            ));
        }
        server.abort();
    }
}
