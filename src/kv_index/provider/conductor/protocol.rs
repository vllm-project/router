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
use serde::Serialize;

/// Prefix Conductor puts on `token_ids` when sending the compact form.
const TOKEN_WIDTH: usize = 4;

fn serialize_token_ids<S>(tokens: &[u32], serializer: S) -> Result<S::Ok, S::Error>
where
    S: serde::Serializer,
{
    let mut bytes = Vec::with_capacity(tokens.len() * TOKEN_WIDTH);
    for token in tokens {
        let token = i32::try_from(*token).map_err(|_| {
            serde::ser::Error::custom(format!(
                "token id {token} does not fit the int32 Conductor expects"
            ))
        })?;
        bytes.extend_from_slice(&token.to_le_bytes());
    }
    serializer.serialize_bytes(&bytes)
}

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
}

#[derive(Serialize)]
struct QueryWire<'a> {
    model: &'a str,
    block_size: u32,
    #[serde(serialize_with = "serialize_token_ids")]
    token_ids: &'a [u32],
    tenant_id: &'a str,
    #[serde(skip_serializing_if = "Option::is_none")]
    lora_name: Option<&'a str>,
}

/// Encode a `/query` body.
///
/// `token_ids` goes as a binary blob of little-endian `int32`, four bytes per
/// token. The array form Conductor also accepts would cost a msgpack integer
/// per token, which matters at 100k-token prompts.
pub fn encode_query(request: &QueryRequest<'_>) -> Result<Vec<u8>, WireError> {
    let wire = QueryWire {
        model: request.model,
        block_size: request.block_size,
        token_ids: request.token_ids,
        tenant_id: request.tenant_id,
        lora_name: request.lora_name,
    };
    rmp_serde::to_vec_named(&wire).map_err(|error| WireError::Field(error.to_string()))
}

/// One `/register` request, i.e. one `(instance, dp_rank, tenant)` source.
#[derive(Debug, Clone, Serialize)]
pub struct RegisterRequest<'a> {
    pub endpoint: &'a str,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub replay_endpoint: Option<&'a str>,
    /// `vLLM` or `Mooncake` — case sensitive on the wire.
    #[serde(rename = "type")]
    pub publisher: &'a str,
    #[serde(rename = "modelname")]
    pub model: &'a str,
    pub instance_id: &'a str,
    pub block_size: u32,
    pub dp_rank: u32,
    pub tenant_id: &'a str,
    #[serde(rename = "hash_profile")]
    pub hash: HashProfile,
}

/// The hash contract Conductor must reproduce. `root_digest` is an output, not
/// an input: Conductor derives it from `python_hash_seed`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct HashProfile {
    pub strategy: String,
    pub algorithm: String,
    pub index_projection: String,
    pub python_hash_seed: String,
}

impl HashProfile {
    /// The vLLM v1 recipe this build implements. The algorithm is fixed to
    /// `sha256_cbor`, the only block chain the router can reproduce.
    pub fn vllm_v1(seed: impl Into<String>) -> Self {
        Self {
            strategy: "vllm_v1".to_string(),
            algorithm: "sha256_cbor".to_string(),
            index_projection: "low64_be".to_string(),
            python_hash_seed: seed.into(),
        }
    }
}

/// Encode a `/register` body.
pub fn encode_register(request: &RegisterRequest<'_>) -> Vec<u8> {
    rmp_serde::to_vec_named(request).expect("msgpack encoding of owned values")
}

/// Encode a `/unregister` body. Conductor requires all three fields.
#[derive(Serialize)]
struct UnregisterWire<'a> {
    instance_id: &'a str,
    tenant_id: &'a str,
    dp_rank: u32,
}

pub fn encode_unregister(instance_id: &str, tenant_id: &str, dp_rank: u32) -> Vec<u8> {
    rmp_serde::to_vec_named(&UnregisterWire {
        instance_id,
        tenant_id,
        dp_rank,
    })
    .expect("msgpack encoding of owned values")
}

#[cfg(test)]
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
///
/// Only the per-rank ceilings are kept: the router credits a specific rank and
/// `rank_matches` is the only field that carries per-rank fact. Aggregate
/// fields are the maximum over ranks and must never be credited to a rank.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct InstanceHit {
    /// `rank -> per-tier ceilings`.
    pub rank_matches: BTreeMap<i64, RankHit>,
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
    let mut hit = InstanceHit::default();
    let Some(matches) = map_field(value, "rank_matches") else {
        // A response without per-rank detail cannot be credited to a rank.
        // Treat it as a miss for this instance instead of failing the whole
        // answer or guessing a rank.
        return Ok(hit);
    };
    for (rank, entry) in matches
        .as_map()
        .ok_or_else(|| WireError::Field("\"rank_matches\" is not a map".to_string()))?
    {
        let rank = rank_key(rank)?;
        hit.rank_matches.insert(rank, decode_rank_hit(entry)?);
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
///
/// Entries are parsed independently: one malformed entry must not hide the
/// healthy services and force a full re-registration on every heartbeat.
pub fn decode_services(body: &[u8]) -> Result<Vec<ServiceEntry>, WireError> {
    let root = decode(body)?;
    let services = map_field(&root, "services")
        .ok_or_else(|| WireError::Field("services response has no \"services\" array".to_string()))?;
    let entries = services
        .as_array()
        .ok_or_else(|| WireError::Field("\"services\" is not an array".to_string()))?;
    let mut out = Vec::new();
    for entry in entries {
        if !entry.is_map() {
            tracing::warn!("skipping malformed /services entry: not a map");
            continue;
        }
        let Some(instance_id) = map_field(entry, "InstanceID").and_then(Value::as_str) else {
            tracing::warn!("skipping /services entry without a string InstanceID");
            continue;
        };
        if instance_id.is_empty() {
            continue;
        }
        let Some(dp_rank) = map_field(entry, "DPRank").and_then(Value::as_i64) else {
            tracing::warn!(instance_id, "skipping /services entry without an integer DPRank");
            continue;
        };
        let endpoint = map_field(entry, "Endpoint")
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_string();
        let tenant_id = map_field(entry, "TenantID")
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_string();
        out.push(ServiceEntry {
            endpoint,
            instance_id: instance_id.to_string(),
            dp_rank,
            tenant_id,
        });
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
        }
    }

    /// `token_ids` must be a binary blob of little-endian int32, and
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

        let mut with = query();
        with.lora_name = Some("adapter");
        let value = decode(&encode_query(&with).unwrap()).unwrap();
        assert_eq!(
            map_field(&value, "lora_name").and_then(Value::as_str),
            Some("adapter")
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

    /// (wire half): per-rank detail is the only credit source. An
    /// answer without `rank_matches` is a miss for that instance, not an error
    /// and never credited to rank 0.
    #[test]
    fn dp_without_rank_matches_is_a_miss() {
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
        let hits = decode_query_response(&body).unwrap();
        assert!(hits["inst-a"].rank_matches.is_empty());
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

    /// (wire half): `/register` carries exactly the fields Conductor's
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

    /// (wire half): `/services` is PascalCase. Parsing it as snake_case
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
    fn malformed_services_entries_are_skipped_individually() {
        let body = encode(&Value::Map(vec![(
            Value::from("services"),
            Value::Array(vec![
                Value::from("not-a-map"),
                Value::Map(vec![
                    (Value::from("Endpoint"), Value::from("tcp://bad:1")),
                    (Value::from("InstanceID"), Value::from("bad-rank")),
                    (Value::from("DPRank"), Value::from("not-an-int")),
                    (Value::from("TenantID"), Value::from("default")),
                ]),
                Value::Map(vec![
                    (Value::from("Endpoint"), Value::from("tcp://good:1")),
                    (Value::from("InstanceID"), Value::from("good")),
                    (Value::from("DPRank"), Value::from(1)),
                    (Value::from("TenantID"), Value::from("default")),
                ]),
            ]),
        )]));
        let services = decode_services(&body).unwrap();
        assert_eq!(services.len(), 1);
        assert_eq!(services[0].instance_id, "good");
        assert_eq!(services[0].dp_rank, 1);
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
