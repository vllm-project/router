//! Resolves the `--session-affinity` flags into one setting per P/D stage.

use super::{RouterConfig, SessionAffinityMode};

/// Mode and idle TTL of one session pin.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PinSetting {
    pub mode: SessionAffinityMode,
    pub ttl_secs: u64,
}

/// A stage flag that has no effect on this launch line.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StageFlagWarning {
    /// Stage pins exist only in P/D.
    OutsidePd { flag: &'static str },
    /// The TTL belongs to a stage whose pin is off.
    TtlWhileOff { flag: &'static str },
}

impl std::fmt::Display for StageFlagWarning {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::OutsidePd { flag } => {
                write!(
                    f,
                    "ignoring {flag} without --vllm-pd-disaggregation or --enable-igw"
                )
            }
            Self::TtlWhileOff { flag } => {
                write!(f, "ignoring {flag} while that stage's pin is off")
            }
        }
    }
}

/// The two stage pins after inheritance. Validation and startup both read this.
///
/// An unset stage flag inherits `--session-affinity` and its TTL, the way SMG's
/// `--sticky-sessions` covers every worker role and Dynamo's prefill hop takes
/// the decode router's session settings. A stage flag overrides its own stage.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StageSessionAffinity {
    pub prefill: PinSetting,
    pub decode: PinSetting,
    pub warnings: Vec<StageFlagWarning>,
}

impl StageSessionAffinity {
    pub fn resolve(config: &RouterConfig) -> Self {
        let stages = [
            (
                "--prefill-session-affinity",
                config.prefill_session_affinity,
                "--prefill-session-affinity-ttl-secs",
                config.prefill_session_affinity_ttl_secs,
            ),
            (
                "--decode-session-affinity",
                config.decode_session_affinity,
                "--decode-session-affinity-ttl-secs",
                config.decode_session_affinity_ttl_secs,
            ),
        ];
        let pd = config.has_pd_stages();
        let mut warnings = Vec::new();
        let [prefill, decode] = stages.map(|(mode_flag, mode, ttl_flag, ttl_secs)| {
            let setting = PinSetting {
                mode: if pd {
                    mode.unwrap_or(config.session_affinity)
                } else {
                    SessionAffinityMode::Off
                },
                ttl_secs: ttl_secs.unwrap_or(config.session_affinity_ttl_secs),
            };
            if !pd {
                let set = [(mode_flag, mode.is_some()), (ttl_flag, ttl_secs.is_some())];
                warnings.extend(
                    set.into_iter()
                        .filter(|(_, set)| *set)
                        .map(|(flag, _)| StageFlagWarning::OutsidePd { flag }),
                );
            } else if setting.mode == SessionAffinityMode::Off && ttl_secs.is_some() {
                warnings.push(StageFlagWarning::TtlWhileOff { flag: ttl_flag });
            }
            setting
        });
        Self {
            prefill,
            decode,
            warnings,
        }
    }
}

#[cfg(all(test, feature = "cpu", feature = "ready"))]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    use super::*;
    use crate::config::{PolicyConfig, RoutingMode};
    use SessionAffinityMode::{Hard, Off, Soft};

    fn pd_config() -> RouterConfig {
        RouterConfig {
            mode: RoutingMode::VllmPrefillDecode {
                prefill_urls: vec![],
                decode_urls: vec![],
                prefill_policy: None,
                decode_policy: None,
                discovery_address: None,
            },
            session_affinity_ttl_secs: 900,
            ..RouterConfig::default()
        }
    }

    fn pin(mode: SessionAffinityMode, ttl_secs: u64) -> PinSetting {
        PinSetting { mode, ttl_secs }
    }

    #[test]
    fn stages_inherit_the_mode_and_ttl() {
        let mut config = pd_config();
        let resolved = StageSessionAffinity::resolve(&config);
        assert_eq!(
            (resolved.prefill, resolved.decode),
            (pin(Off, 900), pin(Off, 900))
        );

        config.session_affinity = Hard;
        config.decode_session_affinity_ttl_secs = Some(60);
        let resolved = StageSessionAffinity::resolve(&config);
        assert_eq!(
            (resolved.prefill, resolved.decode),
            (pin(Hard, 900), pin(Hard, 60))
        );
        assert!(resolved.warnings.is_empty());

        config.session_affinity = Soft;
        config.decode_session_affinity = Some(Off);
        let resolved = StageSessionAffinity::resolve(&config);
        assert_eq!((resolved.prefill.mode, resolved.decode.mode), (Soft, Off));
    }

    #[test]
    fn explicit_stage_off_overrides_the_inherited_pin() {
        let mut config = pd_config();
        config.session_affinity = Hard;
        config.prefill_session_affinity = Some(Off);
        config.prefill_session_affinity_ttl_secs = Some(60);
        let resolved = StageSessionAffinity::resolve(&config);
        assert_eq!((resolved.prefill.mode, resolved.decode.mode), (Off, Hard));
        assert_eq!(
            resolved.warnings,
            [StageFlagWarning::TtlWhileOff {
                flag: "--prefill-session-affinity-ttl-secs"
            }]
        );
    }

    /// IGW serves P/D behind a placeholder regular mode.
    #[test]
    fn igw_resolves_stage_pins_and_stage_policies() {
        let config = RouterConfig {
            enable_igw: true,
            session_affinity: Hard,
            session_affinity_ttl_secs: 900,
            decode_session_affinity: Some(Off),
            policy: PolicyConfig::RoundRobin,
            prefill_policy: Some(PolicyConfig::LeastLoad),
            ..RouterConfig::default()
        };
        assert!(!config.mode.is_pd_mode());
        let resolved = StageSessionAffinity::resolve(&config);
        assert_eq!(resolved.prefill, pin(Hard, 900));
        assert_eq!(resolved.decode.mode, Off);
        assert!(resolved.warnings.is_empty());
        let (prefill, decode) = config.stage_policies();
        assert_eq!(
            (prefill.name(), decode.name()),
            ("least_load", "round_robin")
        );
    }

    #[test]
    fn stage_flags_outside_pd_warn_and_stay_off() {
        let config = RouterConfig {
            session_affinity: Hard,
            prefill_session_affinity: Some(Hard),
            decode_session_affinity_ttl_secs: Some(60),
            ..RouterConfig::default()
        };
        let resolved = StageSessionAffinity::resolve(&config);
        assert_eq!((resolved.prefill.mode, resolved.decode.mode), (Off, Off));
        assert_eq!(
            resolved.warnings,
            [
                StageFlagWarning::OutsidePd {
                    flag: "--prefill-session-affinity"
                },
                StageFlagWarning::OutsidePd {
                    flag: "--decode-session-affinity-ttl-secs"
                },
            ]
        );
    }
}
