//! Request-sized capacity estimate for homogeneous Decode engines.

use serde::{Deserialize, Serialize};
use std::num::NonZeroUsize;

/// Effective scheduler dimensions for one Decode engine, in KV blocks and sequences.
///
/// The utilization gauge gives an estimate, not an exact free-block count.
/// Matching request counts do not prove the sample is current: a request may
/// finish and a larger one may be dispatched between scrapes, leaving the same
/// count with a different KV footprint. Treat this as a point-in-time estimate,
/// not a guarantee that the next request will fit.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DecodeFit {
    pub block_size: NonZeroUsize,
    pub usable_blocks: NonZeroUsize,
    pub max_sequences: NonZeroUsize,
}

impl DecodeFit {
    /// Reserve room for the full prompt and the first output token.
    /// A missing or empty tokenization provides no admission estimate.
    pub fn required_blocks(&self, prompt_tokens: Option<usize>) -> Option<usize> {
        let tokens = prompt_tokens.filter(|&n| n > 0)?;
        (tokens / self.block_size.get()).checked_add(1)
    }

    /// Estimate the free-block count by rounding the fractional utilization gauge.
    /// Floating-point rounding can differ from the engine's exact count by a block.
    pub fn has_space(&self, required_blocks: usize, usage: f64) -> bool {
        // Beyond this limit a fractional f64 gauge cannot resolve individual blocks.
        let total = self.usable_blocks.get();
        if total as u128 > (1_u128 << f64::MANTISSA_DIGITS)
            || required_blocks == 0
            || !(0.0..=1.0).contains(&usage)
        {
            return false;
        }
        let free_blocks = ((1.0 - usage) * total as f64).round() as usize;
        required_blocks <= free_blocks
    }

    /// Admit a peer only when there is a sequence slot and room for this prompt.
    /// A local dispatch absent from the engine snapshot makes its estimate stale.
    pub fn peer_can_admit(
        &self,
        required_blocks: usize,
        usage: f64,
        running: u64,
        waiting: u64,
        router_in_flight: Option<usize>,
    ) -> bool {
        let Ok(running) = usize::try_from(running) else {
            return false;
        };
        waiting == 0
            && running < self.max_sequences.get()
            && router_in_flight == Some(running)
            && self.has_space(required_blocks, usage)
    }
}

#[cfg(all(test, feature = "cpu", feature = "ready"))]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    use super::*;

    fn layout() -> DecodeFit {
        serde_json::from_str(r#"{"block_size":16,"usable_blocks":10,"max_sequences":2}"#).unwrap()
    }

    #[test]
    fn includes_first_output_token_at_block_boundaries() {
        let layout = layout();
        assert_eq!(layout.required_blocks(None), None);
        assert_eq!(layout.required_blocks(Some(0)), None);
        assert_eq!(layout.required_blocks(Some(15)), Some(1));
        assert_eq!(layout.required_blocks(Some(16)), Some(2));
        assert_eq!(layout.required_blocks(Some(32)), Some(3));
        let single = DecodeFit {
            block_size: NonZeroUsize::MIN,
            ..layout
        };
        assert_eq!(single.required_blocks(Some(usize::MAX)), None);
    }

    #[test]
    fn equal_request_counts_can_leave_different_room() {
        let layout = layout();
        let blocks = layout.required_blocks(Some(24)).unwrap();
        assert!(!layout.peer_can_admit(blocks, 0.9, 1, 0, Some(1)));
        assert!(layout.peer_can_admit(blocks, 0.8, 1, 0, Some(1)));
        assert!(!layout.peer_can_admit(blocks, 0.8, 1, 1, Some(1)));
        assert!(!layout.peer_can_admit(blocks, 0.8, 2, 0, Some(2)));
        assert!(!layout.peer_can_admit(blocks, 0.8, 1, 0, Some(2)));
        assert!(!layout.peer_can_admit(blocks, 0.8, 1, 0, None));
    }

    #[test]
    fn invalid_usage_or_dimensions_cannot_admit() {
        let layout = layout();
        for usage in [f64::NAN, f64::INFINITY, -0.1, 1.1] {
            assert!(!layout.has_space(1, usage));
        }
        assert!(!layout.has_space(0, 0.0));
        if let Ok(huge) = usize::try_from(9_007_199_254_740_995_u64) {
            let oversized = DecodeFit {
                usable_blocks: NonZeroUsize::new(huge).unwrap(),
                ..layout.clone()
            };
            assert!(!oversized.has_space(huge + 1, 0.0));
        }
        for field in ["block_size", "usable_blocks", "max_sequences"] {
            let mut json = serde_json::to_value(&layout).unwrap();
            json[field] = 0.into();
            assert!(serde_json::from_value::<DecodeFit>(json).is_err());
        }
    }
}
