use super::{
    ConfigError, ConfigResult, DiscoveryConfig, MetricsConfig, PolicyConfig, RouterConfig,
    StaticKvEventSources,
};
use serde::de::{self, Deserializer};
use serde::Deserialize;
use std::collections::HashMap;
use std::path::Path;

const CLI_DEFAULT_PORT: u16 = 30000;
const CLI_DEFAULT_LOG_LEVEL: &str = "info";

/// Placeholder that consumes any YAML/JSON value during strict tagged-enum field validation.
#[derive(Default)]
struct AnyValue;

impl<'de> Deserialize<'de> for AnyValue {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        serde::de::IgnoredAny::deserialize(deserializer)?;
        Ok(Self)
    }
}

/// Validates `static_kv_event_sources` entries (and nested `hybrid` layouts) under `StrictDeserializer`
/// while leaving library `Deserialize` compatibility on `StaticKvEventSources` untouched.
#[derive(Default)]
struct StrictStaticKvSourcesProbe;

impl<'de> Deserialize<'de> for StrictStaticKvSourcesProbe {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        let _ = HashMap::<String, StaticKvEventSources>::deserialize(
            StrictDeserializer::with_path(deserializer, "static_kv_event_sources"),
        )?;
        Ok(Self)
    }
}

#[allow(dead_code)]
#[derive(Deserialize)]
#[serde(tag = "type", deny_unknown_fields)]
enum StrictConnectionModeProbe {
    #[serde(rename = "http")]
    Http {},
    #[serde(rename = "grpc")]
    Grpc {},
}

#[allow(dead_code)]
#[derive(Deserialize)]
#[serde(tag = "type", deny_unknown_fields)]
enum StrictRoutingModeProbe {
    #[serde(rename = "regular")]
    Regular {
        #[serde(default)]
        worker_urls: AnyValue,
    },
    #[serde(rename = "openai")]
    OpenAI {
        #[serde(default)]
        worker_urls: AnyValue,
    },
    #[serde(rename = "vllm_prefill_decode")]
    VllmPrefillDecode {
        #[serde(default)]
        prefill_urls: AnyValue,
        #[serde(default)]
        decode_urls: AnyValue,
        #[serde(default)]
        prefill_policy: Option<StrictPolicyProbe>,
        #[serde(default)]
        decode_policy: Option<StrictPolicyProbe>,
        #[serde(default)]
        discovery_address: AnyValue,
    },
}

#[allow(dead_code)]
#[derive(Deserialize)]
#[serde(tag = "type", deny_unknown_fields)]
enum StrictPolicyProbe {
    #[serde(rename = "random")]
    Random {},
    #[serde(rename = "round_robin")]
    RoundRobin {},
    #[serde(rename = "cache_aware")]
    CacheAware {
        #[serde(default)]
        cache_threshold: AnyValue,
        #[serde(default)]
        balance_abs_threshold: AnyValue,
        #[serde(default)]
        balance_rel_threshold: AnyValue,
        #[serde(default)]
        eviction_interval_secs: AnyValue,
        #[serde(default)]
        max_tree_size: AnyValue,
    },
    #[serde(rename = "kv_aware")]
    KvAware {
        #[serde(default)]
        router_temperature: AnyValue,
        #[serde(default)]
        kv_penalty_host: AnyValue,
        #[serde(default)]
        kv_penalty_external: AnyValue,
        #[serde(default)]
        kv_penalty_disk: AnyValue,
        #[serde(default)]
        static_kv_event_sources: StrictStaticKvSourcesProbe,
    },
    #[serde(rename = "power_of_two")]
    PowerOfTwo {
        #[serde(default)]
        load_check_interval_secs: AnyValue,
    },
    #[serde(rename = "consistent_hash")]
    ConsistentHash {
        #[serde(default)]
        virtual_nodes: AnyValue,
    },
    #[serde(rename = "sticky_least_loaded")]
    StickyLeastLoaded {},
    #[serde(rename = "least_load")]
    LeastLoad {},
    #[serde(rename = "rendezvous_hash")]
    RendezvousHash {},
}

/// Validates internally-tagged enum sections (`mode`, `policy`, `connection_mode`) against
/// unknown keys and records whether keys with distinct CLI defaults were explicitly set.
#[derive(Default, Deserialize)]
#[serde(default)]
struct ConfigFileProbe {
    #[serde(default, deserialize_with = "deserialize_present")]
    port: bool,
    #[allow(dead_code)]
    #[serde(default)]
    mode: Option<StrictRoutingModeProbe>,
    #[serde(default)]
    policy: Option<StrictPolicyProbe>,
    #[allow(dead_code)]
    #[serde(default)]
    connection_mode: Option<StrictConnectionModeProbe>,
    #[serde(default, deserialize_with = "deserialize_present")]
    log_level: bool,
    #[serde(default, deserialize_with = "deserialize_present")]
    metrics: bool,
    #[serde(default)]
    discovery: Option<DiscoveryPresenceProbe>,
}

#[derive(Default, Deserialize)]
#[serde(default)]
struct DiscoveryPresenceProbe {
    #[serde(default, deserialize_with = "deserialize_present")]
    port: bool,
    #[serde(default, deserialize_with = "deserialize_present")]
    check_interval_secs: bool,
}

fn deserialize_present<'de, D>(deserializer: D) -> Result<bool, D::Error>
where
    D: Deserializer<'de>,
{
    serde::de::IgnoredAny::deserialize(deserializer)?;
    Ok(true)
}

/// Wraps a serde `Deserializer` to reject any unknown struct field (`deserialize_ignored_any`)
/// with its full dotted path, without modifying library `Deserialize` implementations.
struct StrictDeserializer<D> {
    inner: D,
    path: String,
}

impl<D> StrictDeserializer<D> {
    fn new(inner: D) -> Self {
        Self {
            inner,
            path: String::new(),
        }
    }

    fn with_path(inner: D, path: impl Into<String>) -> Self {
        Self {
            inner,
            path: path.into(),
        }
    }
}

macro_rules! impl_deserializer_forwarding {
    ($de:lifetime, $visitor:ident, $field:ident) => {
        impl_deserializer_forwarding!(@zero $de, $visitor, $field;
            deserialize_any,
            deserialize_bool,
            deserialize_i8,
            deserialize_i16,
            deserialize_i32,
            deserialize_i64,
            deserialize_i128,
            deserialize_u8,
            deserialize_u16,
            deserialize_u32,
            deserialize_u64,
            deserialize_u128,
            deserialize_f32,
            deserialize_f64,
            deserialize_char,
            deserialize_str,
            deserialize_string,
            deserialize_bytes,
            deserialize_byte_buf,
            deserialize_option,
            deserialize_unit,
            deserialize_seq,
            deserialize_map,
            deserialize_identifier,
        );

        fn deserialize_unit_struct<V>(
            self,
            name: &'static str,
            visitor: V,
        ) -> Result<V::Value, Self::Error>
        where
            V: de::Visitor<$de>,
        {
            self.inner.deserialize_unit_struct(
                name,
                $visitor {
                    inner: visitor,
                    $field: self.$field,
                },
            )
        }

        fn deserialize_newtype_struct<V>(
            self,
            name: &'static str,
            visitor: V,
        ) -> Result<V::Value, Self::Error>
        where
            V: de::Visitor<$de>,
        {
            self.inner.deserialize_newtype_struct(
                name,
                $visitor {
                    inner: visitor,
                    $field: self.$field,
                },
            )
        }

        fn deserialize_tuple<V>(self, len: usize, visitor: V) -> Result<V::Value, Self::Error>
        where
            V: de::Visitor<$de>,
        {
            self.inner.deserialize_tuple(
                len,
                $visitor {
                    inner: visitor,
                    $field: self.$field,
                },
            )
        }

        fn deserialize_tuple_struct<V>(
            self,
            name: &'static str,
            len: usize,
            visitor: V,
        ) -> Result<V::Value, Self::Error>
        where
            V: de::Visitor<$de>,
        {
            self.inner.deserialize_tuple_struct(
                name,
                len,
                $visitor {
                    inner: visitor,
                    $field: self.$field,
                },
            )
        }

        fn deserialize_struct<V>(
            self,
            name: &'static str,
            fields: &'static [&'static str],
            visitor: V,
        ) -> Result<V::Value, Self::Error>
        where
            V: de::Visitor<$de>,
        {
            self.inner.deserialize_struct(
                name,
                fields,
                $visitor {
                    inner: visitor,
                    $field: self.$field,
                },
            )
        }

        fn deserialize_enum<V>(
            self,
            name: &'static str,
            variants: &'static [&'static str],
            visitor: V,
        ) -> Result<V::Value, Self::Error>
        where
            V: de::Visitor<$de>,
        {
            self.inner.deserialize_enum(
                name,
                variants,
                $visitor {
                    inner: visitor,
                    $field: self.$field,
                },
            )
        }

        fn is_human_readable(&self) -> bool {
            self.inner.is_human_readable()
        }
    };
    (@zero $de:lifetime, $visitor:ident, $field:ident; $($method:ident),* $(,)?) => {
        $(
            fn $method<V>(self, visitor: V) -> Result<V::Value, Self::Error>
            where
                V: de::Visitor<$de>,
            {
                self.inner.$method($visitor {
                    inner: visitor,
                    $field: self.$field,
                })
            }
        )*
    };
}

impl<'de, D> Deserializer<'de> for StrictDeserializer<D>
where
    D: Deserializer<'de>,
{
    type Error = D::Error;

    impl_deserializer_forwarding!('de, StrictVisitor, path);

    fn deserialize_ignored_any<V>(self, _visitor: V) -> Result<V::Value, Self::Error>
    where
        V: de::Visitor<'de>,
    {
        if self.path.is_empty() {
            Err(de::Error::custom("unknown field"))
        } else {
            Err(de::Error::custom(format!("unknown field `{}`", self.path)))
        }
    }
}

struct StrictVisitor<V> {
    inner: V,
    path: String,
}

macro_rules! forward_visitor_values {
    ($($method:ident($ty:ty)),* $(,)?) => {
        $(
            fn $method<E>(self, v: $ty) -> Result<Self::Value, E>
            where
                E: de::Error,
            {
                self.inner.$method(v)
            }
        )*
    };
}

impl<'de, V> de::Visitor<'de> for StrictVisitor<V>
where
    V: de::Visitor<'de>,
{
    type Value = V::Value;

    fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.inner.expecting(formatter)
    }

    forward_visitor_values!(
        visit_bool(bool),
        visit_i8(i8),
        visit_i16(i16),
        visit_i32(i32),
        visit_i64(i64),
        visit_i128(i128),
        visit_u8(u8),
        visit_u16(u16),
        visit_u32(u32),
        visit_u64(u64),
        visit_u128(u128),
        visit_f32(f32),
        visit_f64(f64),
        visit_char(char),
        visit_str(&str),
        visit_borrowed_str(&'de str),
        visit_string(String),
        visit_bytes(&[u8]),
        visit_borrowed_bytes(&'de [u8]),
        visit_byte_buf(Vec<u8>),
    );

    fn visit_none<E>(self) -> Result<Self::Value, E>
    where
        E: de::Error,
    {
        self.inner.visit_none()
    }

    fn visit_unit<E>(self) -> Result<Self::Value, E>
    where
        E: de::Error,
    {
        self.inner.visit_unit()
    }

    fn visit_some<D>(self, deserializer: D) -> Result<Self::Value, D::Error>
    where
        D: Deserializer<'de>,
    {
        self.inner.visit_some(StrictDeserializer {
            inner: deserializer,
            path: self.path,
        })
    }

    fn visit_newtype_struct<D>(self, deserializer: D) -> Result<Self::Value, D::Error>
    where
        D: Deserializer<'de>,
    {
        self.inner.visit_newtype_struct(StrictDeserializer {
            inner: deserializer,
            path: self.path,
        })
    }

    fn visit_seq<A>(self, seq: A) -> Result<Self::Value, A::Error>
    where
        A: de::SeqAccess<'de>,
    {
        self.inner.visit_seq(StrictSeqAccess {
            inner: seq,
            path: self.path,
            index: 0,
        })
    }

    fn visit_map<A>(self, map: A) -> Result<Self::Value, A::Error>
    where
        A: de::MapAccess<'de>,
    {
        self.inner.visit_map(StrictMapAccess {
            inner: map,
            path: self.path,
            current_key: None,
        })
    }

    fn visit_enum<A>(self, data: A) -> Result<Self::Value, A::Error>
    where
        A: de::EnumAccess<'de>,
    {
        self.inner.visit_enum(StrictEnumAccess {
            inner: data,
            path: self.path,
        })
    }
}

struct StrictSeed<S> {
    seed: S,
    path: String,
}

impl<'de, S> de::DeserializeSeed<'de> for StrictSeed<S>
where
    S: de::DeserializeSeed<'de>,
{
    type Value = S::Value;

    fn deserialize<D>(self, deserializer: D) -> Result<Self::Value, D::Error>
    where
        D: Deserializer<'de>,
    {
        self.seed.deserialize(StrictDeserializer {
            inner: deserializer,
            path: self.path,
        })
    }
}

struct StrictSeqAccess<A> {
    inner: A,
    path: String,
    index: usize,
}

impl<'de, A> de::SeqAccess<'de> for StrictSeqAccess<A>
where
    A: de::SeqAccess<'de>,
{
    type Error = A::Error;

    fn next_element_seed<T>(&mut self, seed: T) -> Result<Option<T::Value>, Self::Error>
    where
        T: de::DeserializeSeed<'de>,
    {
        let idx = self.index;
        self.index += 1;
        let child_path = format!("{}[{idx}]", self.path);
        self.inner.next_element_seed(StrictSeed {
            seed,
            path: child_path,
        })
    }

    fn size_hint(&self) -> Option<usize> {
        self.inner.size_hint()
    }
}

struct StrictMapAccess<A> {
    inner: A,
    path: String,
    current_key: Option<String>,
}

impl<'de, A> de::MapAccess<'de> for StrictMapAccess<A>
where
    A: de::MapAccess<'de>,
{
    type Error = A::Error;

    fn next_key_seed<K>(&mut self, seed: K) -> Result<Option<K::Value>, Self::Error>
    where
        K: de::DeserializeSeed<'de>,
    {
        self.current_key = None;
        self.inner.next_key_seed(CaptureKeySeed {
            seed,
            key: &mut self.current_key,
        })
    }

    fn next_value_seed<V>(&mut self, seed: V) -> Result<V::Value, Self::Error>
    where
        V: de::DeserializeSeed<'de>,
    {
        let child_path = match self.current_key.take() {
            Some(key) if self.path.is_empty() => key,
            Some(key) => format!("{}.{key}", self.path),
            None => self.path.clone(),
        };
        self.inner.next_value_seed(StrictSeed {
            seed,
            path: child_path,
        })
    }

    fn size_hint(&self) -> Option<usize> {
        self.inner.size_hint()
    }
}

struct StrictEnumAccess<A> {
    inner: A,
    path: String,
}

impl<'de, A> de::EnumAccess<'de> for StrictEnumAccess<A>
where
    A: de::EnumAccess<'de>,
{
    type Error = A::Error;
    type Variant = StrictVariantAccess<A::Variant>;

    fn variant_seed<V>(self, seed: V) -> Result<(V::Value, Self::Variant), Self::Error>
    where
        V: de::DeserializeSeed<'de>,
    {
        let (val, variant) = self.inner.variant_seed(seed)?;
        Ok((
            val,
            StrictVariantAccess {
                inner: variant,
                path: self.path,
            },
        ))
    }
}

struct StrictVariantAccess<A> {
    inner: A,
    path: String,
}

impl<'de, A> de::VariantAccess<'de> for StrictVariantAccess<A>
where
    A: de::VariantAccess<'de>,
{
    type Error = A::Error;

    fn unit_variant(self) -> Result<(), Self::Error> {
        self.inner.unit_variant()
    }

    fn newtype_variant_seed<T>(self, seed: T) -> Result<T::Value, Self::Error>
    where
        T: de::DeserializeSeed<'de>,
    {
        self.inner.newtype_variant_seed(StrictSeed {
            seed,
            path: self.path,
        })
    }

    fn tuple_variant<V>(self, len: usize, visitor: V) -> Result<V::Value, Self::Error>
    where
        V: de::Visitor<'de>,
    {
        self.inner.tuple_variant(
            len,
            StrictVisitor {
                inner: visitor,
                path: self.path,
            },
        )
    }

    fn struct_variant<V>(
        self,
        fields: &'static [&'static str],
        visitor: V,
    ) -> Result<V::Value, Self::Error>
    where
        V: de::Visitor<'de>,
    {
        self.inner.struct_variant(
            fields,
            StrictVisitor {
                inner: visitor,
                path: self.path,
            },
        )
    }
}

struct CaptureKeySeed<'a, S> {
    seed: S,
    key: &'a mut Option<String>,
}

impl<'de, S> de::DeserializeSeed<'de> for CaptureKeySeed<'_, S>
where
    S: de::DeserializeSeed<'de>,
{
    type Value = S::Value;

    fn deserialize<D>(self, deserializer: D) -> Result<Self::Value, D::Error>
    where
        D: Deserializer<'de>,
    {
        self.seed.deserialize(CaptureKeyDeserializer {
            inner: deserializer,
            key: self.key,
        })
    }
}

struct CaptureKeyDeserializer<'a, D> {
    inner: D,
    key: &'a mut Option<String>,
}

impl<'de, D> Deserializer<'de> for CaptureKeyDeserializer<'_, D>
where
    D: Deserializer<'de>,
{
    type Error = D::Error;

    impl_deserializer_forwarding!('de, CaptureKeyVisitor, key);

    fn deserialize_ignored_any<V>(self, visitor: V) -> Result<V::Value, Self::Error>
    where
        V: de::Visitor<'de>,
    {
        self.inner.deserialize_ignored_any(CaptureKeyVisitor {
            inner: visitor,
            key: self.key,
        })
    }
}

struct CaptureKeyVisitor<'a, V> {
    inner: V,
    key: &'a mut Option<String>,
}

macro_rules! capture_display_key {
    ($($method:ident($ty:ty)),* $(,)?) => {
        $(
            fn $method<E>(self, v: $ty) -> Result<Self::Value, E>
            where
                E: de::Error,
            {
                *self.key = Some(v.to_string());
                self.inner.$method(v)
            }
        )*
    };
}

impl<'de, V> de::Visitor<'de> for CaptureKeyVisitor<'_, V>
where
    V: de::Visitor<'de>,
{
    type Value = V::Value;

    fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.inner.expecting(formatter)
    }

    capture_display_key!(
        visit_bool(bool),
        visit_i8(i8),
        visit_i16(i16),
        visit_i32(i32),
        visit_i64(i64),
        visit_i128(i128),
        visit_u8(u8),
        visit_u16(u16),
        visit_u32(u32),
        visit_u64(u64),
        visit_u128(u128),
        visit_f32(f32),
        visit_f64(f64),
        visit_char(char),
    );

    fn visit_str<E>(self, v: &str) -> Result<Self::Value, E>
    where
        E: de::Error,
    {
        *self.key = Some(v.to_owned());
        self.inner.visit_str(v)
    }

    fn visit_borrowed_str<E>(self, v: &'de str) -> Result<Self::Value, E>
    where
        E: de::Error,
    {
        *self.key = Some(v.to_owned());
        self.inner.visit_borrowed_str(v)
    }

    fn visit_string<E>(self, v: String) -> Result<Self::Value, E>
    where
        E: de::Error,
    {
        *self.key = Some(v.clone());
        self.inner.visit_string(v)
    }

    fn visit_bytes<E>(self, v: &[u8]) -> Result<Self::Value, E>
    where
        E: de::Error,
    {
        if let Ok(s) = std::str::from_utf8(v) {
            *self.key = Some(s.to_owned());
        }
        self.inner.visit_bytes(v)
    }

    fn visit_borrowed_bytes<E>(self, v: &'de [u8]) -> Result<Self::Value, E>
    where
        E: de::Error,
    {
        if let Ok(s) = std::str::from_utf8(v) {
            *self.key = Some(s.to_owned());
        }
        self.inner.visit_borrowed_bytes(v)
    }

    fn visit_byte_buf<E>(self, v: Vec<u8>) -> Result<Self::Value, E>
    where
        E: de::Error,
    {
        if let Ok(s) = std::str::from_utf8(&v) {
            *self.key = Some(s.to_owned());
        }
        self.inner.visit_byte_buf(v)
    }

    fn visit_none<E>(self) -> Result<Self::Value, E>
    where
        E: de::Error,
    {
        self.inner.visit_none()
    }

    fn visit_unit<E>(self) -> Result<Self::Value, E>
    where
        E: de::Error,
    {
        self.inner.visit_unit()
    }

    fn visit_some<D>(self, deserializer: D) -> Result<Self::Value, D::Error>
    where
        D: Deserializer<'de>,
    {
        self.inner.visit_some(CaptureKeyDeserializer {
            inner: deserializer,
            key: self.key,
        })
    }

    fn visit_newtype_struct<D>(self, deserializer: D) -> Result<Self::Value, D::Error>
    where
        D: Deserializer<'de>,
    {
        self.inner.visit_newtype_struct(CaptureKeyDeserializer {
            inner: deserializer,
            key: self.key,
        })
    }

    fn visit_seq<A>(self, seq: A) -> Result<Self::Value, A::Error>
    where
        A: de::SeqAccess<'de>,
    {
        self.inner.visit_seq(seq)
    }

    fn visit_map<A>(self, map: A) -> Result<Self::Value, A::Error>
    where
        A: de::MapAccess<'de>,
    {
        self.inner.visit_map(map)
    }

    fn visit_enum<A>(self, data: A) -> Result<Self::Value, A::Error>
    where
        A: de::EnumAccess<'de>,
    {
        self.inner.visit_enum(data)
    }
}

fn apply_cli_defaults(config: &mut RouterConfig, probe: &ConfigFileProbe) {
    if !probe.port {
        config.port = CLI_DEFAULT_PORT;
    }
    if probe.policy.is_none() {
        config.policy = PolicyConfig::cli_default();
    }
    if !probe.log_level {
        config.log_level = Some(CLI_DEFAULT_LOG_LEVEL.to_string());
    }
    if !probe.metrics {
        config.metrics = Some(MetricsConfig::default());
    }
    if let (Some(discovery), Some(discovery_probe)) =
        (config.discovery.as_mut(), probe.discovery.as_ref())
    {
        let cli_discovery = DiscoveryConfig::cli_default();
        if !discovery_probe.port {
            discovery.port = cli_discovery.port;
        }
        if !discovery_probe.check_interval_secs {
            discovery.check_interval_secs = cli_discovery.check_interval_secs;
        }
    }
}

impl RouterConfig {
    /// Load router configuration from a JSON or YAML file using `RouterConfig::default()` for omitted fields.
    ///
    /// Format selection follows the file extension (`.yaml`/`.yml` -> YAML,
    /// `.json` -> JSON). Extensionless or unrecognized filenames try JSON first
    /// and fall back to YAML so Kubernetes ConfigMap mounts work transparently.
    pub fn from_file(path: impl AsRef<Path>) -> ConfigResult<Self> {
        Self::from_file_inner(path.as_ref(), false)
    }

    /// Load router configuration from a JSON or YAML file, retaining CLI defaults for omitted fields.
    pub fn from_file_with_cli_defaults(path: impl AsRef<Path>) -> ConfigResult<Self> {
        Self::from_file_inner(path.as_ref(), true)
    }

    fn from_file_inner(path: &Path, use_cli_defaults: bool) -> ConfigResult<Self> {
        let content =
            std::fs::read_to_string(path).map_err(|error| ConfigError::ValidationFailed {
                reason: format!("Failed to read config file '{}': {error}", path.display()),
            })?;
        if content.trim().is_empty() {
            return Err(ConfigError::ValidationFailed {
                reason: format!("Config file '{}' is empty", path.display()),
            });
        }

        let ext = path
            .extension()
            .and_then(|s| s.to_str())
            .map(|s| s.to_ascii_lowercase());

        match ext.as_deref() {
            Some("yaml" | "yml") => Self::parse_yaml_with_defaults(&content, use_cli_defaults)
                .map_err(|err| Self::with_file_context(path, err)),
            Some("json") => Self::parse_json_with_defaults(&content, use_cli_defaults)
                .map_err(|err| Self::with_file_context(path, err)),
            _ => Self::parse_json_with_defaults(&content, use_cli_defaults)
                .or_else(|_| Self::parse_yaml_with_defaults(&content, use_cli_defaults))
                .map_err(|err| Self::with_file_context(path, err)),
        }
    }

    /// Parse router configuration from a YAML string.
    pub fn from_yaml_str(content: &str) -> ConfigResult<Self> {
        Self::parse_yaml_with_defaults(content, false)
    }

    /// Parse router configuration from a YAML string, retaining CLI defaults for omitted fields.
    pub fn from_yaml_str_with_cli_defaults(content: &str) -> ConfigResult<Self> {
        Self::parse_yaml_with_defaults(content, true)
    }

    /// Parse router configuration from a JSON string.
    pub fn from_json_str(content: &str) -> ConfigResult<Self> {
        Self::parse_json_with_defaults(content, false)
    }

    /// Parse router configuration from a JSON string, retaining CLI defaults for omitted fields.
    pub fn from_json_str_with_cli_defaults(content: &str) -> ConfigResult<Self> {
        Self::parse_json_with_defaults(content, true)
    }

    fn parse_yaml_with_defaults(content: &str, use_cli_defaults: bool) -> ConfigResult<Self> {
        if content.trim().is_empty() {
            return Err(ConfigError::ValidationFailed {
                reason: "YAML config is empty".to_string(),
            });
        }
        let de = serde_yaml::Deserializer::from_str(content);
        let mut config = Self::deserialize(StrictDeserializer::new(de)).map_err(|error| {
            ConfigError::ValidationFailed {
                reason: format!("Failed to parse YAML config: {error}"),
            }
        })?;
        let probe: ConfigFileProbe =
            serde_yaml::from_str(content).map_err(|error| ConfigError::ValidationFailed {
                reason: format!("Failed to parse YAML config: {error}"),
            })?;
        if use_cli_defaults {
            apply_cli_defaults(&mut config, &probe);
        }
        Ok(config)
    }

    fn parse_json_with_defaults(content: &str, use_cli_defaults: bool) -> ConfigResult<Self> {
        if content.trim().is_empty() {
            return Err(ConfigError::ValidationFailed {
                reason: "JSON config is empty".to_string(),
            });
        }
        let mut de = serde_json::Deserializer::from_str(content);
        let mut config = Self::deserialize(StrictDeserializer::new(&mut de)).map_err(|error| {
            ConfigError::ValidationFailed {
                reason: format!("Failed to parse JSON config: {error}"),
            }
        })?;
        de.end().map_err(|error| ConfigError::ValidationFailed {
            reason: format!("Failed to parse JSON config: {error}"),
        })?;
        let probe: ConfigFileProbe =
            serde_json::from_str(content).map_err(|error| ConfigError::ValidationFailed {
                reason: format!("Failed to parse JSON config: {error}"),
            })?;
        if use_cli_defaults {
            apply_cli_defaults(&mut config, &probe);
        }
        Ok(config)
    }

    fn with_file_context(path: &Path, err: ConfigError) -> ConfigError {
        match err {
            ConfigError::ValidationFailed { reason } => ConfigError::ValidationFailed {
                reason: format!("Config file '{}': {reason}", path.display()),
            },
            other => other,
        }
    }
}
