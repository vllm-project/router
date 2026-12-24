use metrics_exporter_prometheus::PrometheusHandle;
use std::time::Duration;
use vllm_router_rs::metrics::init_metrics;

pub struct Metrics(PrometheusHandle);

impl Metrics {
    pub fn scrape(&self) -> String {
        self.0.render()
    }

    pub async fn wait(&self, what: &str, cond: impl Fn(&str) -> bool) -> String {
        tokio::time::timeout(Duration::from_secs(5), async {
            loop {
                let scrape = self.scrape();
                if cond(&scrape) {
                    return scrape;
                }
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
        })
        .await
        .unwrap_or_else(|_| panic!("timed out waiting for {what}\n{}", self.scrape()))
    }
}

// Tokio's current-thread runtime keeps the router and its workers on the
// same thread as the test's local recorder.
pub async fn run_scenario(scenario: impl AsyncFnOnce(&Metrics)) {
    let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
    let _guard = metrics::set_default_local_recorder(&recorder);
    init_metrics();
    let metrics = Metrics(recorder.handle());
    tokio::time::timeout(Duration::from_secs(20), scenario(&metrics))
        .await
        .expect("HTTP metrics scenario timed out");
}

pub fn sample(scrape: &str, suffix: &str, labels: &[(&str, &str)]) -> f64 {
    let metric = format!("vllm_router_{suffix}");
    scrape
        .lines()
        .filter_map(|line| {
            let (key, value) = line.split_once(' ')?;
            if key.split('{').next() != Some(metric.as_str())
                || !labels
                    .iter()
                    .all(|(label, value)| key.contains(&format!("{label}=\"{value}\"")))
            {
                return None;
            }
            Some(value.parse::<f64>().unwrap())
        })
        .sum()
}
