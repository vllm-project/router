//! Wire format of the Mooncake Conductor HTTP channel.
//!
//! Conductor speaks MessagePack only — request bodies, success responses and
//! error envelopes are all msgpack maps (`application/msgpack`). There is no
//! JSON path. This module owns the byte-level contract and nothing else: no
//! network, no policy.
//!
//! Two asymmetries are easy to get wrong and are pinned by tests:
//!
//! * `/query` requests use lower-case keys and carry `token_ids` as a binary
//!   blob of little-endian `int32` (the compact form Conductor prefers); an
//!   integer array is also accepted by Conductor, so decoding is lenient.
//! * `GET /services` answers in PascalCase (`Endpoint`, `InstanceID`,
//!   `DPRank`, …) while `/query` answers in snake_case. Reading `/services`
//!   with the `/query` key style silently yields "no services registered",
//!   which is why registration reconciliation has its own parser and tests.

use std::collections::BTreeMap;
use std::fmt;

use rmpv::Value;

/// Prefix Conductor puts on `token_ids` when sending the compact form.
const TOKEN_WIDTH: usize = 4;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum WireError {
    /// The body is not one msgpack value.
    NotMsgpack(String),
    /// The value has the right shape but a field is missing or mistyped.
    Field(String),
}

impl fmt::Display for WireError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NotMsgpack(detail) => write!(f, "invalid msgpack body: {detail}"),
            Self::Field(detail) => write!(f, "{detail}"),
        }
    }
}

/// One `/query` request.
#[derive(Debug, Clone)]
pub struct QueryRequest<'a> {
    pub model: &'a str,
    pub block_size: u32,
    pub token_ids: &'a [u32],
    pub tenant_id: &'a str,
    pub lora_name: Option<&'a str>,
    pub cache_salt: Option<&'a str>,
}

/// Encode a `/query` body.
///
/// `token_ids` goes as a binary blob of little-endian `int32`, four bytes per
/// token. The array form Conductor also accepts would cost a msgpack integer
/// per token, which matters at 100k-token prompts.
pub fn encode_query(request: &QueryRequest<'_>) -> Result<Vec<u8>, WireError> {
    let mut tokens = Vec::with_capacity(request.token_ids.len() * TOKEN_WIDTH);
    for token in request.token_ids {
        let token = i32::try_from(*token).map_err(|_| {
            WireError::Field(format!(
                "token id {token} does not fit the int32 Conductor expects"
            ))
        })?;
        tokens.extend_from_slice(&token.to_le_bytes());
    }
    let mut fields = vec![
        (Value::from("model"), Value::from(request.model)),
        (Value::from("block_size"), Value::from(request.block_size)),
        (Value::from("token_ids"), Value::Binary(tokens)),
        (Value::from("tenant_id"), Value::from(request.tenant_id)),
    ];
    if let Some(lora) = request.lora_name {
        fields.push((Value::from("lora_name"), Value::from(lora)));
    }
    if let Some(salt) = request.cache_salt {
        fields.push((Value::from("cache_salt"), Value::from(salt)));
    }
    Ok(encode(&Value::Map(fields)))
}

/// One `/register` request, i.e. one `(instance, dp_rank, tenant)` source.
#[derive(Debug, Clone)]
pub struct RegisterRequest<'a> {
    pub endpoint: &'a str,
    pub replay_endpoint: Option<&'a str>,
    /// `vLLM`, `SGLang` or `Mooncake` — case sensitive on the wire.
    pub publisher: &'a str,
    pub model: &'a str,
    pub instance_id: &'a str,
    pub block_size: u32,
    pub dp_rank: u32,
    pub tenant_id: &'a str,
    pub hash: HashProfile,
}

/// The hash contract Conductor must reproduce. `root_digest` is an output, not
/// an input: Conductor derives it from `python_hash_seed`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HashProfile {
    pub strategy: String,
    pub algorithm: String,
    pub index_projection: String,
    pub python_hash_seed: String,
}

impl HashProfile {
    /// The vLLM v1 recipe this build implements.
    pub fn vllm_v1(seed: impl Into<String>) -> Self {
        Self::vllm_v1_with(seed, "sha256_cbor")
    }

    /// Same recipe with the algorithm the engine actually uses. This string is
    /// what the Conductor hashes its side with, so it must match the engine's
    /// `--prefix-caching-hash-algo` exactly.
    pub fn vllm_v1_with(seed: impl Into<String>, algorithm: impl Into<String>) -> Self {
        Self {
            strategy: "vllm_v1".to_string(),
            algorithm: algorithm.into(),
            index_projection: "low64_be".to_string(),
            python_hash_seed: seed.into(),
        }
    }
}

/// Encode a `/register` body.
pub fn encode_register(request: &RegisterRequest<'_>) -> Vec<u8> {
    let mut fields = vec![
        (Value::from("endpoint"), Value::from(request.endpoint)),
        (Value::from("type"), Value::from(request.publisher)),
        (Value::from("modelname"), Value::from(request.model)),
        (Value::from("instance_id"), Value::from(request.instance_id)),
        (Value::from("block_size"), Value::from(request.block_size)),
        (Value::from("dp_rank"), Value::from(request.dp_rank)),
        (Value::from("tenant_id"), Value::from(request.tenant_id)),
        (
            Value::from("hash_profile"),
            Value::Map(vec![
                (
                    Value::from("strategy"),
                    Value::from(request.hash.strategy.as_str()),
                ),
                (
                    Value::from("algorithm"),
                    Value::from(request.hash.algorithm.as_str()),
                ),
                (
                    Value::from("index_projection"),
                    Value::from(request.hash.index_projection.as_str()),
                ),
                (
                    Value::from("python_hash_seed"),
                    Value::from(request.hash.python_hash_seed.as_str()),
                ),
            ]),
        ),
    ];
    if let Some(replay) = request.replay_endpoint {
        fields.insert(1, (Value::from("replay_endpoint"), Value::from(replay)));
    }
    encode(&Value::Map(fields))
}

/// Encode a `/unregister` body. Conductor requires all three fields.
pub fn encode_unregister(instance_id: &str, tenant_id: &str, dp_rank: u32) -> Vec<u8> {
    encode(&Value::Map(vec![
        (Value::from("instance_id"), Value::from(instance_id)),
        (Value::from("tenant_id"), Value::from(tenant_id)),
        (Value::from("dp_rank"), Value::from(dp_rank)),
    ]))
}

fn encode(value: &Value) -> Vec<u8> {
    let mut body = Vec::new();
    rmpv::encode::write_value(&mut body, value).expect("msgpack encoding of owned values");
    body
}

/// Per-rank tier ceilings, in tokens. Conductor reports cumulative ceilings:
/// `device <= cpu_local <= cpu_share <= disk`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct RankHit {
    pub device: i64,
    pub cpu_local: i64,
    pub cpu_share: i64,
    pub disk: i64,
}

impl RankHit {
    /// The four ceilings in the documented monotonic order.
    pub fn ceilings(&self) -> [i64; 4] {
        [self.device, self.cpu_local, self.cpu_share, self.disk]
    }
}

/// One instance's answer.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct InstanceHit {
    pub longest_matched: i64,
    /// `rank -> device tokens`. Present on every response.
    pub dp: BTreeMap<i64, i64>,
    /// `rank -> per-tier ceilings`. Present on every response this build
    /// accepts; the legacy fallback below requires it.
    pub rank_matches: BTreeMap<i64, RankHit>,
    pub device: i64,
    pub cpu_local: i64,
    pub cpu_share: i64,
    pub disk: i64,
}

impl InstanceHit {
    /// Cross-rank maxima, as reported by the top-level fields. Never use these
    /// to credit a specific rank: they are the maximum over ranks, not a sum
    /// and not a per-rank value.
    pub fn aggregate(&self) -> RankHit {
        RankHit {
            device: self.device,
            cpu_local: self.cpu_local,
            cpu_share: self.cpu_share,
            disk: self.disk,
        }
    }
}

/// Decode a `/query` response body.
pub fn decode_query_response(body: &[u8]) -> Result<BTreeMap<String, InstanceHit>, WireError> {
    let root = decode(body)?;
    let instances = map_field(&root, "instances")
        .ok_or_else(|| WireError::Field("response has no \"instances\" map".to_string()))?;
    let entries = instances
        .as_map()
        .ok_or_else(|| WireError::Field("\"instances\" is not a map".to_string()))?;
    let mut out = BTreeMap::new();
    for (key, value) in entries {
        let instance_id = key
            .as_str()
            .ok_or_else(|| WireError::Field("instance key is not a string".to_string()))?
            .to_string();
        out.insert(instance_id, decode_instance(value)?);
    }
    Ok(out)
}

fn decode_instance(value: &Value) -> Result<InstanceHit, WireError> {
    let aggregate = decode_rank_hit(value)?;
    let mut hit = InstanceHit {
        longest_matched: int_field(value, "longest_matched").unwrap_or(aggregate.disk),
        device: aggregate.device,
        cpu_local: aggregate.cpu_local,
        cpu_share: aggregate.cpu_share,
        disk: aggregate.disk,
        ..InstanceHit::default()
    };
    if let Some(dp) = map_field(value, "dp") {
        for (rank, tokens) in dp
            .as_map()
            .ok_or_else(|| WireError::Field("\"dp\" is not a map".to_string()))?
        {
            let rank = rank_key(rank)?;
            let tokens = tokens
                .as_i64()
                .ok_or_else(|| WireError::Field(format!("dp[{rank}] is not an integer")))?;
            hit.dp.insert(rank, tokens);
        }
    }
    if let Some(matches) = map_field(value, "rank_matches") {
        for (rank, entry) in matches
            .as_map()
            .ok_or_else(|| WireError::Field("\"rank_matches\" is not a map".to_string()))?
        {
            let rank = rank_key(rank)?;
            hit.rank_matches.insert(rank, decode_rank_hit(entry)?);
        }
    } else if !hit.dp.is_empty() {
        // Without per-rank tier detail there is no rank that can be credited
        // correctly: attributing the aggregate to rank 0 would hand one rank's
        // residency to another. Reject the instance instead of guessing.
        return Err(WireError::Field(
            "response has \"dp\" but no \"rank_matches\"".to_string(),
        ));
    }
    Ok(hit)
}

fn decode_rank_hit(value: &Value) -> Result<RankHit, WireError> {
    if !value.is_map() {
        return Err(WireError::Field("tier ceilings are not a map".to_string()));
    }
    let mut hit = RankHit::default();
    for (name, slot) in [
        ("device", &mut hit.device),
        ("cpu_local", &mut hit.cpu_local),
        ("cpu_share", &mut hit.cpu_share),
        ("disk", &mut hit.disk),
    ] {
        if let Some(value) = map_field(value, name) {
            *slot = value
                .as_i64()
                .ok_or_else(|| WireError::Field(format!("{name} is not an integer")))?;
        }
    }
    Ok(hit)
}

/// Rank keys arrive as decimal strings; accept an integer too so a schema
/// variant cannot silently drop every rank.
fn rank_key(value: &Value) -> Result<i64, WireError> {
    if let Some(rank) = value.as_i64() {
        return Ok(rank);
    }
    value
        .as_str()
        .and_then(|text| text.parse::<i64>().ok())
        .ok_or_else(|| WireError::Field(format!("rank key {value:?} is not an integer")))
}

fn int_field(value: &Value, name: &str) -> Option<i64> {
    map_field(value, name).and_then(Value::as_i64)
}

fn map_field<'a>(value: &'a Value, name: &str) -> Option<&'a Value> {
    value
        .as_map()?
        .iter()
        .find(|(key, _)| key.as_str() == Some(name))
        .map(|(_, value)| value)
}

fn decode(body: &[u8]) -> Result<Value, WireError> {
    let mut cursor = std::io::Cursor::new(body);
    rmpv::decode::read_value(&mut cursor).map_err(|error| WireError::NotMsgpack(error.to_string()))
}

/// One entry of `GET /services`, parsed from its PascalCase wire form.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ServiceEntry {
    pub endpoint: String,
    pub instance_id: String,
    pub dp_rank: i64,
    pub tenant_id: String,
}

/// Decode `GET /services`.
///
/// Conductor serializes `common::ServiceConfig` field names verbatim, so the
/// keys are `Endpoint`, `InstanceID`, `DPRank`, `TenantID`. Parsing them as
/// snake_case yields an empty list, which reconciliation would read as "every
/// source vanished" and re-register everything on every heartbeat.
pub fn decode_services(body: &[u8]) -> Result<Vec<ServiceEntry>, WireError> {
    let root = decode(body)?;
    let services = map_field(&root, "services")
        .ok_or_else(|| WireError::Field("response has no \"services\" array".to_string()))?;
    let entries = services
        .as_array()
        .ok_or_else(|| WireError::Field("\"services\" is not an array".to_string()))?;
    let mut out = Vec::with_capacity(entries.len());
    for entry in entries {
        let mut service = ServiceEntry {
            endpoint: String::new(),
            instance_id: String::new(),
            dp_rank: 0,
            tenant_id: String::new(),
        };
        for (name, slot) in [
            ("Endpoint", &mut service.endpoint),
            ("InstanceID", &mut service.instance_id),
            ("TenantID", &mut service.tenant_id),
        ] {
            if let Some(value) = map_field(entry, name).and_then(Value::as_str) {
                *slot = value.to_string();
            }
        }
        if let Some(rank) = map_field(entry, "DPRank").and_then(Value::as_i64) {
            service.dp_rank = rank;
        }
        if service.instance_id.is_empty() {
            continue;
        }
        out.push(service);
    }
    Ok(out)
}

#[cfg(all(test, feature = "cpu", feature = "ready"))]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    use super::*;

    fn query() -> QueryRequest<'static> {
        QueryRequest {
            model: "m",
            block_size: 16,
            token_ids: &[1, 2, 3],
            tenant_id: "default",
            lora_name: None,
            cache_salt: None,
        }
    }

    /// TC-007: `token_ids` must be a binary blob of little-endian int32, and
    /// the key names must match Conductor's parser exactly.
    #[test]
    fn query_token_ids_are_a_little_endian_int32_blob() {
        let body = encode_query(&query()).unwrap();
        let value = decode(&body).unwrap();
        assert_eq!(
            map_field(&value, "model").and_then(Value::as_str),
            Some("m")
        );
        assert_eq!(
            map_field(&value, "block_size").and_then(Value::as_i64),
            Some(16)
        );
        let tokens = map_field(&value, "token_ids")
            .and_then(Value::as_slice)
            .unwrap();
        assert_eq!(tokens, &[1, 0, 0, 0, 2, 0, 0, 0, 3, 0, 0, 0]);
        // The scalar fields must not be nested under a "context" key: Conductor
        // parses a flat map.
        assert!(map_field(&value, "context").is_none());
    }

    #[test]
    fn optional_query_fields_are_omitted_when_absent() {
        let body = encode_query(&query()).unwrap();
        let value = decode(&body).unwrap();
        assert!(map_field(&value, "lora_name").is_none());
        assert!(map_field(&value, "cache_salt").is_none());

        let mut with = query();
        with.lora_name = Some("adapter");
        with.cache_salt = Some("salt");
        let value = decode(&encode_query(&with).unwrap()).unwrap();
        assert_eq!(
            map_field(&value, "lora_name").and_then(Value::as_str),
            Some("adapter")
        );
        assert_eq!(
            map_field(&value, "cache_salt").and_then(Value::as_str),
            Some("salt")
        );
    }

    #[test]
    fn token_ids_beyond_int32_are_rejected_instead_of_truncated() {
        let mut request = query();
        let huge = [u32::MAX];
        request.token_ids = &huge;
        assert!(encode_query(&request).is_err());
    }

    fn response_body(instances: Value) -> Vec<u8> {
        encode(&Value::Map(vec![(Value::from("instances"), instances)]))
    }

    fn ranked(device: i64, cpu_local: i64, cpu_share: i64, disk: i64) -> Value {
        Value::Map(vec![
            (Value::from("device"), Value::from(device)),
            (Value::from("cpu_local"), Value::from(cpu_local)),
            (Value::from("cpu_share"), Value::from(cpu_share)),
            (Value::from("disk"), Value::from(disk)),
        ])
    }

    #[test]
    fn a_full_response_round_trips_into_typed_hits() {
        let body = response_body(Value::Map(vec![(
            Value::from("inst-a"),
            Value::Map(vec![
                (Value::from("longest_matched"), Value::from(4096)),
                (
                    Value::from("dp"),
                    Value::Map(vec![(Value::from("0"), Value::from(512))]),
                ),
                (
                    Value::from("rank_matches"),
                    Value::Map(vec![(Value::from("0"), ranked(512, 1024, 2048, 4096))]),
                ),
                (Value::from("device"), Value::from(512)),
                (Value::from("cpu_local"), Value::from(1024)),
                (Value::from("cpu_share"), Value::from(2048)),
                (Value::from("disk"), Value::from(4096)),
            ]),
        )]));
        let hits = decode_query_response(&body).unwrap();
        let hit = &hits["inst-a"];
        assert_eq!(hit.longest_matched, 4096);
        assert_eq!(hit.dp[&0], 512);
        assert_eq!(
            hit.rank_matches[&0],
            RankHit {
                device: 512,
                cpu_local: 1024,
                cpu_share: 2048,
                disk: 4096
            }
        );
    }

    /// TC-004 (wire half): `dp` without `rank_matches` must not be silently
    /// attributed to rank 0. Conductor always sends both, so this is a corrupt
    /// or downgraded response and the instance is dropped.
    #[test]
    fn dp_without_rank_matches_is_rejected() {
        let body = response_body(Value::Map(vec![(
            Value::from("inst-a"),
            Value::Map(vec![
                (
                    Value::from("dp"),
                    Value::Map(vec![(Value::from("1"), Value::from(512))]),
                ),
                (Value::from("device"), Value::from(512)),
                (Value::from("disk"), Value::from(512)),
            ]),
        )]));
        let error = decode_query_response(&body).unwrap_err();
        assert!(error.to_string().contains("rank_matches"), "{error}");
    }

    #[test]
    fn an_empty_instances_map_is_a_valid_miss() {
        let hits = decode_query_response(&response_body(Value::Map(vec![]))).unwrap();
        assert!(hits.is_empty());
    }

    #[test]
    fn a_body_that_is_not_msgpack_or_lacks_instances_is_an_error() {
        // 0xc1 is the one byte msgpack never assigns, so this fails to parse
        // rather than decoding to a scalar.
        // fixmap(1) + key "instances" with no value: a truncated body.
        let truncated = decode_query_response(b"\x81\xa9instances").unwrap_err();
        assert!(
            matches!(truncated, WireError::NotMsgpack(_)),
            "{truncated:?}"
        );
        // A scalar parses as msgpack but is not a response map.
        let scalar = decode_query_response(b"not msgpack").unwrap_err();
        assert!(matches!(scalar, WireError::Field(_)), "{scalar:?}");
        let body = encode(&Value::Map(vec![(Value::from("other"), Value::from(1))]));
        assert!(decode_query_response(&body).is_err());
    }

    /// TC-024 (wire half): `/register` carries exactly the fields Conductor's
    /// parser whitelists, with `hash_profile` nested and `root_digest` absent.
    #[test]
    fn register_carries_the_whitelisted_fields_only() {
        let body = encode_register(&RegisterRequest {
            endpoint: "tcp://127.0.0.1:5557",
            replay_endpoint: Some("tcp://127.0.0.1:5558"),
            publisher: "vLLM",
            model: "m",
            instance_id: "inst-a",
            block_size: 16,
            dp_rank: 3,
            tenant_id: "default",
            hash: HashProfile::vllm_v1("0"),
        });
        let value = decode(&body).unwrap();
        for name in [
            "endpoint",
            "replay_endpoint",
            "type",
            "modelname",
            "instance_id",
            "block_size",
            "dp_rank",
            "tenant_id",
            "hash_profile",
        ] {
            assert!(map_field(&value, name).is_some(), "{name} missing");
        }
        // `model` is not a register key: Conductor reads `modelname`.
        assert!(map_field(&value, "model").is_none());
        let profile = map_field(&value, "hash_profile").unwrap();
        assert_eq!(
            mem::profile_keys(profile),
            vec![
                "algorithm",
                "index_projection",
                "python_hash_seed",
                "strategy"
            ]
        );
        assert!(map_field(profile, "root_digest").is_none());
    }

    /// TC-024 (wire half): `/services` is PascalCase. Parsing it as snake_case
    /// would report zero services and make reconciliation re-register
    /// everything on every heartbeat.
    #[test]
    fn services_are_parsed_from_pascal_case() {
        let body = encode(&Value::Map(vec![
            (Value::from("count"), Value::from(1)),
            (
                Value::from("services"),
                Value::Array(vec![Value::Map(vec![
                    (Value::from("Endpoint"), Value::from("tcp://h:1")),
                    (Value::from("InstanceID"), Value::from("inst-a")),
                    (Value::from("DPRank"), Value::from(2)),
                    (Value::from("TenantID"), Value::from("default")),
                ])]),
            ),
        ]));
        let services = decode_services(&body).unwrap();
        assert_eq!(services.len(), 1);
        assert_eq!(services[0].instance_id, "inst-a");
        assert_eq!(services[0].dp_rank, 2);
        assert_eq!(services[0].endpoint, "tcp://h:1");
    }

    #[test]
    fn unregister_names_the_exact_rank() {
        let body = encode_unregister("inst-a", "default", 5);
        let value = decode(&body).unwrap();
        assert_eq!(
            map_field(&value, "instance_id").and_then(Value::as_str),
            Some("inst-a")
        );
        assert_eq!(
            map_field(&value, "tenant_id").and_then(Value::as_str),
            Some("default")
        );
        assert_eq!(
            map_field(&value, "dp_rank").and_then(Value::as_i64),
            Some(5)
        );
    }

    mod mem {
        use rmpv::Value;

        pub fn profile_keys(profile: &Value) -> Vec<&str> {
            let mut keys: Vec<&str> = profile
                .as_map()
                .unwrap()
                .iter()
                .filter_map(|(key, _)| key.as_str())
                .collect();
            keys.sort_unstable();
            keys
        }
    }
}
