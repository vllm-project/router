use metrics::{counter, describe_counter, describe_histogram, histogram};
use metrics_exporter_prometheus::{Matcher, PrometheusBuilder};

const ROUTE_OUTCOMES: &str = "vllm_router_kv_route_outcomes_total";
const PREDICTED_CACHED_TOKENS: &str = "vllm_router_kv_predicted_cached_tokens";
const ACTUAL_CACHED_TOKENS: &str = "vllm_router_kv_actual_cached_tokens";
const CACHED_TOKEN_ABSOLUTE_ERROR: &str = "vllm_router_kv_cached_token_absolute_error";

pub(crate) fn describe_metrics() {
    describe_counter!(
        ROUTE_OUTCOMES,
        "KV-aware route predictions correlated with backend cache observations. SSE stream_error includes error envelopes, aborted choices, upstream body failures, and client cancellations before EOF"
    );
    describe_histogram!(
        PREDICTED_CACHED_TOKENS,
        "Predicted total cached prefix tokens on paired HTTP attempts"
    );
    describe_histogram!(
        ACTUAL_CACHED_TOKENS,
        "Engine-reported cached prompt tokens on paired HTTP attempts"
    );
    describe_histogram!(
        CACHED_TOKEN_ABSOLUTE_ERROR,
        "Absolute error between predicted and observed cached prompt tokens"
    );
}

pub(crate) fn set_token_buckets(
    mut builder: PrometheusBuilder,
    buckets: &[f64],
) -> PrometheusBuilder {
    for name in [
        PREDICTED_CACHED_TOKENS,
        ACTUAL_CACHED_TOKENS,
        CACHED_TOKEN_ABSOLUTE_ERROR,
    ] {
        builder = builder
            .set_buckets_for_metric(Matcher::Full(name.to_string()), buckets)
            .unwrap_or_else(|error| panic!("failed to set buckets for {name}: {error}"));
    }
    builder
}

pub(super) fn record_kv_route_outcome(
    status: &'static str,
    reason: &'static str,
    predicted_cached_tokens: Option<u64>,
    actual_cached_tokens: Option<u64>,
) {
    counter!(ROUTE_OUTCOMES,
        "status" => status,
        "reason" => reason)
    .increment(1);
    let (Some(predicted_cached_tokens), Some(actual_cached_tokens)) =
        (predicted_cached_tokens, actual_cached_tokens)
    else {
        return;
    };
    histogram!(PREDICTED_CACHED_TOKENS).record(predicted_cached_tokens as f64);
    histogram!(ACTUAL_CACHED_TOKENS).record(actual_cached_tokens as f64);
    let (direction, absolute_error) = if actual_cached_tokens > predicted_cached_tokens {
        (
            "underpredicted",
            actual_cached_tokens - predicted_cached_tokens,
        )
    } else if actual_cached_tokens < predicted_cached_tokens {
        (
            "overpredicted",
            predicted_cached_tokens - actual_cached_tokens,
        )
    } else {
        ("exact", 0)
    };
    histogram!(CACHED_TOKEN_ABSOLUTE_ERROR, "direction" => direction).record(absolute_error as f64);
}
