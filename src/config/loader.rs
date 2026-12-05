use super::{
    ConfigError, ConfigResult, DiscoveryConfig, MetricsConfig, PolicyConfig, RouterConfig,
};
use serde::{Deserialize, Deserializer};
use std::path::Path;

const CLI_DEFAULT_PORT: u16 = 30000;
const CLI_DEFAULT_LOG_LEVEL: &str = "info";

/// Tracks whether config keys with distinct CLI defaults were explicitly set in the file.
#[derive(Default, Deserialize)]
#[serde(default)]
struct ConfigPresenceProbe {
    #[serde(default, deserialize_with = "deserialize_present")]
    port: bool,
    #[serde(default, deserialize_with = "deserialize_present")]
    policy: bool,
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

fn apply_cli_defaults(config: &mut RouterConfig, probe: &ConfigPresenceProbe) {
    if !probe.port {
        config.port = CLI_DEFAULT_PORT;
    }
    if !probe.policy {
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
        let mut config: Self =
            serde_yaml::from_str(content).map_err(|error| ConfigError::ValidationFailed {
                reason: format!("Failed to parse YAML config: {error}"),
            })?;
        if use_cli_defaults {
            let probe: ConfigPresenceProbe =
                serde_yaml::from_str(content).map_err(|error| ConfigError::ValidationFailed {
                    reason: format!("Failed to parse YAML config: {error}"),
                })?;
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
        let mut config: Self =
            serde_json::from_str(content).map_err(|error| ConfigError::ValidationFailed {
                reason: format!("Failed to parse JSON config: {error}"),
            })?;
        if use_cli_defaults {
            let probe: ConfigPresenceProbe =
                serde_json::from_str(content).map_err(|error| ConfigError::ValidationFailed {
                    reason: format!("Failed to parse JSON config: {error}"),
                })?;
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
