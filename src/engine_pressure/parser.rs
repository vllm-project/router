use super::{store::SchedulerQueue, InvalidReason, MetricSelector, PressureMapping, PressureStage};
use crate::config::engine_pressure::{RUNNING, WAITING, WAITING_BY_REASON};
use std::{collections::BTreeMap, sync::Arc};

struct Point {
    labels: BTreeMap<String, String>,
    value: f64,
}

type Matches = BTreeMap<Vec<String>, Result<Option<Arc<Point>>, InvalidReason>>;

#[derive(Default)]
struct Family {
    // Group selectors by their label names; engine label values are direct lookups.
    shapes: BTreeMap<Vec<String>, Matches>,
    malformed: bool,
}

#[derive(Default)]
pub(super) struct SeriesIndex {
    families: BTreeMap<String, Family>,
}

fn queue_selector(mapping: &PressureMapping, name: &str, reason: Option<&str>) -> MetricSelector {
    let mut labels = mapping.usage.labels.clone();
    if let Some(reason) = reason {
        labels.insert("reason".into(), reason.into());
    }
    MetricSelector {
        name: name.into(),
        labels,
    }
}

impl SeriesIndex {
    pub(super) fn new<'a>(
        body: &str,
        mappings: impl IntoIterator<Item = &'a PressureMapping>,
        queue: bool,
    ) -> Self {
        let mut index = Self::default();
        for mapping in mappings {
            index.register(&mapping.usage);
            index.register(&mapping.identity);
            if queue {
                for (name, reason) in [
                    (RUNNING, None),
                    (WAITING, None),
                    (WAITING_BY_REASON, Some("capacity")),
                    (WAITING_BY_REASON, Some("deferred")),
                ] {
                    index.register(&queue_selector(mapping, name, reason));
                }
            }
        }
        for line in body
            .lines()
            .map(str::trim)
            .filter(|line| !line.is_empty() && !line.starts_with('#'))
        {
            let end = line
                .find(|c: char| c == '{' || c.is_whitespace())
                .unwrap_or(line.len());
            let Some(family) = index.families.get_mut(&line[..end]) else {
                continue;
            };
            let Ok(point) = parse_point(&line[end..]) else {
                family.malformed = true;
                continue;
            };
            let point = Arc::new(point);
            for (keys, matches) in &mut family.shapes {
                let values: Option<Vec<_>> = keys
                    .iter()
                    .map(|key| point.labels.get(key).cloned())
                    .collect();
                if let Some(slot) = values.and_then(|values| matches.get_mut(&values)) {
                    *slot = match slot {
                        Ok(None) => Ok(Some(point.clone())),
                        _ => Err(InvalidReason::AmbiguousSeries),
                    };
                }
            }
        }
        index
    }

    fn register(&mut self, selector: &MetricSelector) {
        self.families
            .entry(selector.name.clone())
            .or_default()
            .shapes
            .entry(selector.labels.keys().cloned().collect())
            .or_default()
            .entry(selector.labels.values().cloned().collect())
            .or_insert(Ok(None));
    }

    fn select(&self, selector: &MetricSelector) -> Result<&Point, InvalidReason> {
        let family = self
            .families
            .get(&selector.name)
            .ok_or(InvalidReason::MissingSeries)?;
        if family.malformed {
            return Err(InvalidReason::MalformedResponse);
        }
        let keys: Vec<_> = selector.labels.keys().cloned().collect();
        let values: Vec<_> = selector.labels.values().cloned().collect();
        family
            .shapes
            .get(&keys)
            .and_then(|matches| matches.get(&values))
            .ok_or(InvalidReason::MissingSeries)?
            .as_ref()
            .map_err(|reason| *reason)?
            .as_deref()
            .ok_or(InvalidReason::MissingSeries)
    }
    /// Join one usage series to one live identity series from the SAME response.
    /// The identity exporter must derive these labels from the actual engine, not
    /// simply repeat router configuration. Native vLLM does not supply this proof.
    pub(super) fn usage(
        &self,
        stage: PressureStage,
        mapping: &PressureMapping,
    ) -> Result<f64, InvalidReason> {
        let usage = self.select(&mapping.usage)?;
        let identity = self.select(&mapping.identity)?;
        // A mislabeled identity gauge (always 1) cannot also prove occupancy.
        if mapping.usage.name == mapping.identity.name && usage.labels == identity.labels {
            return Err(InvalidReason::IdentityMismatch);
        }
        if !usage.value.is_finite() || !(0.0..=1.0).contains(&usage.value) {
            return Err(InvalidReason::InvalidUsage);
        }
        if identity.value != 1.0 {
            return Err(InvalidReason::IdentityMismatch);
        }
        check_identity_labels(&identity.labels, stage, mapping, true)?;
        check_identity_labels(&usage.labels, stage, mapping, false)?;
        if mapping
            .usage
            .labels
            .iter()
            .any(|(key, value)| identity.labels.get(key) != Some(value))
        {
            return Err(InvalidReason::IdentityMismatch);
        }
        Ok(usage.value)
    }

    /// Use the same scrape and engine/model labels as the verified occupancy series.
    /// Waiting for remote KV or another dependency alone does not mean capacity wait.
    pub(super) fn queue(
        &self,
        stage: PressureStage,
        mapping: &PressureMapping,
    ) -> Result<SchedulerQueue, InvalidReason> {
        let count = |name: &str, reason: Option<&str>| {
            let point = self.select(&queue_selector(mapping, name, reason))?;
            check_identity_labels(&point.labels, stage, mapping, false)?;
            queue_count(point.value)
        };
        let deferred = match self.select_optional(&queue_selector(
            mapping,
            WAITING_BY_REASON,
            Some("deferred"),
        ))? {
            Some(point) => {
                check_identity_labels(&point.labels, stage, mapping, false)?;
                Some(queue_count(point.value)?)
            }
            None => None,
        };
        let queue = SchedulerQueue {
            running: count(RUNNING, None)?,
            waiting: count(WAITING, None)?,
            capacity_waiting: count(WAITING_BY_REASON, Some("capacity"))?,
        };
        if queue.capacity_waiting > queue.waiting
            || deferred.is_some_and(|n| queue.capacity_waiting.saturating_add(n) != queue.waiting)
        {
            return Err(InvalidReason::InvalidQueue);
        }
        Ok(queue)
    }

    fn select_optional(&self, selector: &MetricSelector) -> Result<Option<&Point>, InvalidReason> {
        match self.select(selector) {
            Ok(point) => Ok(Some(point)),
            Err(InvalidReason::MissingSeries) => Ok(None),
            Err(reason) => Err(reason),
        }
    }
}

fn queue_count(n: f64) -> Result<u64, InvalidReason> {
    if !(0.0..=9_007_199_254_740_991.0).contains(&n) || n.fract() != 0.0 {
        return Err(InvalidReason::InvalidQueue);
    }
    Ok(n as u64)
}

// The identity series supplies every field. Native gauges may omit them,
// but any field they do carry must agree with the same live binding.
fn check_identity_labels(
    labels: &BTreeMap<String, String>,
    stage: PressureStage,
    mapping: &PressureMapping,
    required: bool,
) -> Result<(), InvalidReason> {
    let rank = mapping
        .dp_rank
        .map_or_else(|| "aggregate".into(), |rank| rank.to_string());
    for (label, expected) in [
        ("stage", stage.as_str()),
        ("endpoint", mapping.inference_endpoint.as_str()),
        ("dp_rank", rank.as_str()),
        ("engine_id", mapping.expected_engine_id.as_str()),
        ("instance_epoch", mapping.expected_instance_epoch.as_str()),
        (
            "layout_fingerprint",
            mapping.expected_layout_fingerprint.as_str(),
        ),
    ] {
        if labels
            .get(label)
            .map_or(required, |actual| actual != expected)
        {
            return Err(InvalidReason::IdentityMismatch);
        }
    }
    Ok(())
}

fn parse_point(rest: &str) -> Result<Point, InvalidReason> {
    let mut rest = rest.trim_start();
    let mut labels = BTreeMap::new();
    if rest.starts_with('{') {
        let mut quoted = false;
        let mut escaped = false;
        let mut close = None;
        for (offset, c) in rest.char_indices().skip(1) {
            if escaped {
                escaped = false;
                continue;
            }
            if quoted && c == '\\' {
                escaped = true;
                continue;
            }
            if c == '"' {
                quoted = !quoted;
            }
            if !quoted && c == '}' {
                close = Some(offset);
                break;
            }
        }
        let close = close.ok_or(InvalidReason::MalformedResponse)?;
        let mut chars = rest[1..close].chars().peekable();
        loop {
            while chars.peek().is_some_and(|c| c.is_whitespace()) {
                chars.next();
            }
            if chars.peek().is_none() {
                break;
            }
            let mut key = String::new();
            while chars
                .peek()
                .is_some_and(|c| c.is_ascii_alphanumeric() || *c == '_')
            {
                key.push(chars.next().unwrap());
            }
            while chars.peek().is_some_and(|c| c.is_whitespace()) {
                chars.next();
            }
            if !crate::config::engine_pressure::label_name(&key) || chars.next() != Some('=') {
                return Err(InvalidReason::MalformedResponse);
            }
            while chars.peek().is_some_and(|c| c.is_whitespace()) {
                chars.next();
            }
            if chars.next() != Some('"') {
                return Err(InvalidReason::MalformedResponse);
            }
            let mut value = String::new();
            loop {
                match chars.next() {
                    Some('"') => break,
                    Some('\\') => value.push(match chars.next() {
                        Some('n') => '\n',
                        Some('\\') => '\\',
                        Some('"') => '"',
                        _ => return Err(InvalidReason::MalformedResponse),
                    }),
                    Some(c) => value.push(c),
                    None => return Err(InvalidReason::MalformedResponse),
                }
            }
            if labels.insert(key, value).is_some() {
                return Err(InvalidReason::MalformedResponse);
            }
            while chars.peek().is_some_and(|c| c.is_whitespace()) {
                chars.next();
            }
            match chars.next() {
                Some(',') => {}
                None => break,
                _ => return Err(InvalidReason::MalformedResponse),
            }
        }
        rest = &rest[close + 1..];
    }
    let mut fields = rest.split_whitespace();
    let value = fields
        .next()
        .ok_or(InvalidReason::MalformedResponse)?
        .parse::<f64>()
        .map_err(|_| InvalidReason::MalformedResponse)?;
    if let Some(timestamp) = fields.next() {
        if timestamp.parse::<i64>().is_err() || fields.next().is_some() {
            return Err(InvalidReason::MalformedResponse);
        }
    }
    // Exposition timestamps are not proof of scheduler refresh time. Keep
    // source_sample_time=None until an independently verified clock exists.
    Ok(Point { labels, value })
}
