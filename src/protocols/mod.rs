// Protocol definitions and validation for various LLM APIs
// This module provides a structured approach to handling different API protocols

pub mod anthropic;

pub(crate) mod prometheus_text {
    //! Minimal Prometheus text-format parsing.
    //!
    //! Scheduling observations and cache-metadata discovery read samples of
    //! the form `name{labels} value`. Worker load reporting also needs to
    //! distinguish a timestamp from the value and detect repeated labels.
    //! Use [`samples`] when those distinctions matter.

    use smallvec::SmallVec;
    use std::collections::HashMap;

    type Labels<'a> = SmallVec<[(&'a str, &'a str); 4]>;

    pub(crate) struct Sample<'a> {
        pub(crate) name: &'a str,
        pub(crate) labels: Labels<'a>,
        pub(crate) value: Option<&'a str>,
        pub(crate) timestamp: Option<&'a str>,
    }

    /// Read samples with the requested metric names, preserving label order
    /// and duplicates. Label values keep their original escapes.
    ///
    /// A matching line with malformed labels yields `None`. A line with
    /// readable labels but missing or extra value fields still yields a
    /// sample with `value` set to `None`. The value and optional timestamp
    /// are returned as text, without numeric validation.
    pub(crate) fn samples<'a>(
        text: &'a str,
        names: &'a [&'a str],
    ) -> impl Iterator<Item = Option<Sample<'a>>> + 'a {
        text.lines().map(str::trim).filter_map(move |line| {
            let (name, tail) = split_name(line);
            names.contains(&name).then(|| {
                let (labels, tail) = sample_labels(tail)?;
                let mut fields = tail.split_ascii_whitespace();
                let value = fields.next();
                let timestamp = fields.next();
                let value = if tail.starts_with([' ', '\t']) && fields.next().is_none() {
                    value
                } else {
                    None
                };
                Some(Sample {
                    name,
                    labels,
                    value,
                    timestamp,
                })
            })
        })
    }

    fn split_name(line: &str) -> (&str, &str) {
        let end = line
            .find(|c: char| c == '{' || c.is_ascii_whitespace())
            .unwrap_or(line.len());
        line.split_at(end)
    }

    fn sample_labels(tail: &str) -> Option<(Labels<'_>, &str)> {
        let mut labels = SmallVec::new();
        let Some(mut rest) = tail.strip_prefix('{') else {
            return Some((labels, tail));
        };
        let tail = loop {
            rest = rest.trim_start();
            if let Some(tail) = rest.strip_prefix('}') {
                break tail;
            }
            let end = find_unquoted(rest, ",}")?;
            let (key, value) = rest[..end].split_once('=')?;
            let key = key.trim_end_matches([' ', '\t']);
            let value = value.trim_start_matches([' ', '\t']).trim_end();
            let mut key_bytes = key.bytes();
            if !matches!(key_bytes.next(), Some(b'a'..=b'z' | b'A'..=b'Z' | b'_'))
                || !key_bytes.all(|byte| byte.is_ascii_alphanumeric() || byte == b'_')
            {
                return None;
            }
            let value = value.strip_prefix('"')?.strip_suffix('"')?;
            let mut bytes = value.bytes();
            while let Some(byte) = bytes.next() {
                match byte {
                    b'\\' if matches!(bytes.next(), Some(b'"' | b'\\' | b'n')) => {}
                    b'\\' | b'"' => return None,
                    _ => {}
                }
            }
            labels.push((key, value));
            if rest.as_bytes()[end] == b'}' {
                break &rest[end + 1..];
            }
            rest = &rest[end + 1..];
        };
        Some((labels, tail))
    }

    /// Split one sample line into its series and its value at the last
    /// whitespace. Returns `None` if there is no separator. Use [`samples`]
    /// for lines that may include a timestamp.
    pub(crate) fn split_series_value(line: &str) -> Option<(&str, &str)> {
        let split = line.rfind(char::is_whitespace)?;
        Some((line[..split].trim(), line[split..].trim()))
    }

    /// Split `name{k="v",...}` into the metric name and its labels.
    /// Fields without `=` are skipped; for repeated keys, the last value wins.
    pub(crate) fn parse_series(series: &str) -> (&str, HashMap<String, String>) {
        let Some(open) = series.find('{') else {
            return (series, HashMap::new());
        };
        let name = &series[..open];
        let mut labels = HashMap::new();
        if let Some(mut rest) = series.strip_suffix('}').map(|series| &series[open + 1..]) {
            loop {
                let end = find_unquoted(rest, ",");
                let field = &rest[..end.unwrap_or(rest.len())];
                if let Some((key, value)) = field.split_once('=') {
                    let value = value.trim().trim_matches('"').replace("\\\"", "\"");
                    labels.insert(key.trim().to_string(), value);
                }
                let Some(end) = end else { break };
                rest = &rest[end + 1..];
            }
        }
        (name, labels)
    }

    /// Find the first delimiter outside quoted label values.
    fn find_unquoted(text: &str, delimiters: &str) -> Option<usize> {
        let mut quoted = false;
        let mut chars = text.char_indices();
        while let Some((index, ch)) = chars.next() {
            match ch {
                '\\' if quoted => {
                    chars.next();
                }
                '"' => quoted = !quoted,
                _ if !quoted && delimiters.contains(ch) => return Some(index),
                _ => {}
            }
        }
        None
    }

    /// Visit every sample in a text-format scrape, skipping comments and blanks.
    pub(crate) fn for_each_sample<'a>(
        text: &'a str,
        mut visit: impl FnMut(&'a str, &HashMap<String, String>, &'a str),
    ) {
        for line in text.lines() {
            let line = line.trim();
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            let Some((series, value)) = split_series_value(line) else {
                continue;
            };
            let (name, labels) = parse_series(series);
            visit(name, &labels, value);
        }
    }

    #[cfg(all(test, feature = "cpu", feature = "ready"))]
    #[cfg_attr(coverage_nightly, coverage(off))]
    mod tests {
        use super::*;

        #[test]
        fn legacy_labels_keep_tolerant_syntax() {
            let (name, labels) = parse_series(r#"m{a="x,y",b="say \"hi\" now",c=,ignored}"#);
            assert_eq!(name, "m");
            assert_eq!(labels["a"], "x,y");
            assert_eq!(labels["b"], "say \"hi\" now");
            assert_eq!(labels["c"], "");
        }

        #[test]
        fn samples_preserve_duplicate_labels_and_separate_the_timestamp() {
            let text = "m{engine=\"1\",zone=\"a,b\",engine=\"0\"} 5 1234\nother{broken} 6";
            let mut matching = samples(text, &["m"]);
            let sample = matching.next().unwrap().unwrap();
            assert_eq!(
                sample.labels.as_slice(),
                &[("engine", "1"), ("zone", "a,b"), ("engine", "0")]
            );
            assert_eq!(sample.value, Some("5"));
            assert_eq!(sample.timestamp, Some("1234"));
            assert!(matching.next().is_none());
        }

        #[test]
        fn visits_samples_only() {
            let text = "# HELP m help\n\nm{a=\"1\"} 2\nother 3\n";
            let mut seen = Vec::new();
            for_each_sample(text, |name, labels, value| {
                seen.push(format!(
                    "{name}:{}={value}",
                    labels.get("a").cloned().unwrap_or_default()
                ));
            });
            assert_eq!(seen, ["m:1=2", "other:=3"]);
        }
    }
}

pub mod media;
pub mod spec;
pub mod validation;
pub mod worker_spec;
