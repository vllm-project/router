//! Prompt sizing for a P/D prefill stage that ranks by in-flight prompt tokens
//! (`least_load` with `--least-load-signal tokens`).
//!
//! The stage ranks each prefill candidate by the prompt tokens P/D admission
//! has charged to requests still in prefill there, plus
//! [`PREFILL_REQUEST_TOKEN_EQUIVALENT`] per such request. While any eligible
//! candidate holds a request of unknown size, the whole stage compares request
//! counts instead, as Decode does for unknown prompt lengths.
//!
//! Each pick is charged its prompt work ([`PrefillCharge`]). The size is the
//! rendered prompt when P/D admission rendered it, else an estimate from the
//! request body (4 bytes a token):
//! - A placement (a new or re-placed session, a request without a session, or
//!   a retry that bypassed its pin) is charged its whole prompt.
//! - A sticky hit (the session pin kept the request on its worker) is charged
//!   only what its prompt grew by since the session's previous request there,
//!   and the rest is credited as cached.
//!
//! Staying on the same worker does not make the previous prompt a prefix-cache
//! hit: a session may change its context anywhere, for example by compacting
//! it or by putting a new system message first, and the worker's prefix cache
//! then holds only what comes before the change. A sticky hit is therefore
//! credited only the prefix its body verifiably shares with the session's
//! previous body. The session pin keeps chained hashes of that body's 1 KiB
//! blocks from its start ([`PrefixFingerprint`], 8 bytes per KiB); the leading
//! blocks the new body matches are credited, and an identical body is
//! credited whole. A turn added to the message list is thus charged its growth
//! plus up to one block before it and whatever follows the message list in the
//! body, and a change earlier in the body is charged from the block it is in.
//! With a rendered prompt, that body-estimated growth is capped at the
//! rendered length and the rest of the rendered prompt is credited.
//!
//! A request that skips the prefix cache (`skip_reading_prefix_cache`, or
//! prompt scoring such as prompt logprobs) has the worker compute its whole
//! prompt, so it is charged all of it, sticky hit or not. Its session still
//! records it, since the worker caches the prompt it computes.
//!
//! The router keeps the request's key order, and clients commonly send fields
//! such as `tools` after `messages` (the OpenAI Python SDK and aiperf do), so
//! those fields are charged again on every sticky hit: a conservative
//! over-estimate by their size. The body estimate counts the whole request
//! body, so inline images or audio, tool schemas and sampling fields count as
//! prompt.

use std::hash::{DefaultHasher, Hasher};

/// Request body bytes per estimated prompt token, the router's default
/// tokens-per-byte ratio (0.25) when it does not tokenize.
const BYTES_PER_TOKEN: u64 = 4;

/// Block size of a session's body fingerprint.
const FINGERPRINT_BLOCK_BYTES: usize = 1024;

/// Prefill tokens one in-flight prefill request weighs on top of its charged
/// prompt tokens, so equal token backlogs still prefer fewer requests and a
/// fully cached prompt is not free.
pub(crate) const PREFILL_REQUEST_TOKEN_EQUIVALENT: u64 = 512;

/// Prompt work a P/D prefill pick adds to its worker.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PrefillCharge {
    /// Prompt tokens the worker has to compute.
    pub new_tokens: u64,
    /// Prompt tokens the worker is expected to hold already.
    pub cached_tokens: u64,
}

impl PrefillCharge {
    /// A prompt that nothing is cached for.
    pub fn whole(prompt_tokens: u64) -> Self {
        Self {
            new_tokens: prompt_tokens,
            cached_tokens: 0,
        }
    }
}

/// The load a token-ranking prefill stage compares: charged prompt tokens of
/// requests still in prefill, plus [`PREFILL_REQUEST_TOKEN_EQUIVALENT`] per
/// such request.
pub(crate) fn prefill_token_load(prompt_tokens: u64, requests: usize) -> usize {
    let load = prompt_tokens
        .saturating_add(PREFILL_REQUEST_TOKEN_EQUIVALENT.saturating_mul(requests as u64));
    usize::try_from(load).unwrap_or(usize::MAX)
}

/// Estimated prompt tokens of `bytes` bytes of request body.
fn tokens_of_bytes(bytes: usize) -> u64 {
    (bytes as u64).div_ceil(BYTES_PER_TOKEN)
}

/// Chained hashes of a request body's blocks from its start, to tell how much
/// of it a later body starts with (see the module docs).
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct PrefixFingerprint {
    len: usize,
    /// `blocks[i]` hashes the body's first `i + 1` blocks; the last block may
    /// be partial.
    blocks: Vec<u64>,
}

impl PrefixFingerprint {
    fn of(text: &str) -> Self {
        let bytes = text.as_bytes();
        let mut hasher = DefaultHasher::new();
        Self {
            len: bytes.len(),
            blocks: bytes
                .chunks(FINGERPRINT_BLOCK_BYTES)
                .map(|block| {
                    hasher.write(block);
                    hasher.finish()
                })
                .collect(),
        }
    }

    /// Bytes of this body that `next` verifiably starts with: the leading
    /// blocks that match, in whole blocks unless the two bodies are equal.
    fn common_prefix_bytes(&self, next: &Self) -> usize {
        let matching = self
            .blocks
            .iter()
            .zip(&next.blocks)
            .take_while(|(ours, theirs)| ours == theirs)
            .count();
        (matching * FINGERPRINT_BLOCK_BYTES).min(self.len)
    }
}

/// A prefill request body as the stage sizes it. A session pin keeps the last
/// one, so the next sticky hit can be credited what it verifiably shares.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct SizedPrompt {
    tokens: u64,
    fingerprint: PrefixFingerprint,
}

impl SizedPrompt {
    pub(crate) fn of(request_text: &str) -> Self {
        Self {
            tokens: tokens_of_bytes(request_text.len()),
            fingerprint: PrefixFingerprint::of(request_text),
        }
    }
}

/// Work of a sticky hit: the prefix its body verifiably shares with the
/// session's previous body is credited as cached, at most the previous prompt,
/// and the rest of the prompt is charged. A session without a recorded prompt
/// is charged the whole prompt.
fn hit_charge(prompt: &SizedPrompt, previous: Option<&SizedPrompt>) -> PrefillCharge {
    let cached_tokens = previous.map_or(0, |previous| {
        let shared = previous
            .fingerprint
            .common_prefix_bytes(&prompt.fingerprint);
        tokens_of_bytes(shared).min(previous.tokens)
    });
    PrefillCharge {
        new_tokens: prompt.tokens.saturating_sub(cached_tokens),
        cached_tokens,
    }
}

/// How the stage placed the request, as far as the charge is concerned.
pub(crate) enum Placement<'a> {
    /// Placed by load: a new or re-placed session, a request without a
    /// session, or a retry that bypassed its pin.
    Placed,
    /// Kept on its session's worker; `previous` is the session's last prompt
    /// there, if one was recorded.
    StickyHit { previous: Option<&'a SizedPrompt> },
}

/// Prompt work of one pick. `rendered` is the rendered prompt length, if P/D
/// admission rendered it; `prompt` sizes the request body. `None` when the
/// request has neither, so P/D admission counts it as a request of unknown
/// size.
pub(crate) fn charge(
    rendered: Option<u64>,
    prompt: Option<&SizedPrompt>,
    placement: Placement<'_>,
    skips_prefix_cache: bool,
) -> Option<PrefillCharge> {
    let whole = rendered.or(prompt.map(|prompt| prompt.tokens))?;
    let hit = match (placement, prompt) {
        (Placement::StickyHit { previous }, Some(prompt)) if !skips_prefix_cache => {
            hit_charge(prompt, previous)
        }
        _ => return Some(PrefillCharge::whole(whole)),
    };
    Some(match rendered {
        None => hit,
        Some(total) => {
            let new_tokens = hit.new_tokens.min(total);
            PrefillCharge {
                new_tokens,
                cached_tokens: total - new_tokens,
            }
        }
    })
}

/// Whether the backend computes the request's whole prompt without reading
/// its prefix cache: `skip_reading_prefix_cache`, or prompt scoring (prompt
/// logprobs, or `echo` with logprobs), at the top level or in `extra_body` /
/// `sampling_params`. A value the router cannot read counts as well.
///
/// A bounded scoring request (`prompt_logprob_start` with
/// `skip_reading_prefix_cache: false`) may read the rows before its start; it
/// counts here too, a conservative over-estimate.
pub(crate) fn skips_prefix_cache_read(body: &serde_json::Value) -> bool {
    fn skips(
        fields: &serde_json::Map<String, serde_json::Value>,
        echo: &mut bool,
        logprobs: &mut bool,
    ) -> bool {
        let set = |name: &str| {
            fields.get(name).is_some_and(|value| {
                !matches!(
                    value,
                    serde_json::Value::Null | serde_json::Value::Bool(false)
                )
            })
        };
        if set("skip_reading_prefix_cache")
            || set("prompt_logprobs")
            || ["prompt_logprob_token_ids", "prompt_logprob_start"]
                .iter()
                .any(|name| fields.get(*name).is_some_and(|value| !value.is_null()))
        {
            return true;
        }
        *echo |= set("echo");
        *logprobs |= set("logprobs") || set("top_logprobs");
        ["extra_body", "sampling_params", "sampling_parameters"]
            .iter()
            .any(|name| match fields.get(*name) {
                None | Some(serde_json::Value::Null) => false,
                Some(serde_json::Value::Object(fields)) => skips(fields, echo, logprobs),
                Some(_) => true,
            })
    }
    let (mut echo, mut logprobs) = (false, false);
    body.as_object()
        .is_some_and(|fields| skips(fields, &mut echo, &mut logprobs) || (echo && logprobs))
}

/// [`skips_prefix_cache_read`] on a serialized request body. The body is
/// parsed only if it names one of the fields involved.
pub(crate) fn text_skips_prefix_cache_read(request_text: &str) -> bool {
    const FIELDS: [&str; 5] = [
        "skip_reading_prefix_cache",
        "prompt_logprob",
        "\"echo\"",
        "extra_body",
        "sampling_param",
    ];
    FIELDS.iter().any(|field| request_text.contains(field))
        && serde_json::from_str::<serde_json::Value>(request_text)
            .is_ok_and(|body| skips_prefix_cache_read(&body))
}

#[cfg(all(test, feature = "cpu", feature = "ready"))]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    use super::*;
    use serde_json::json;

    fn body(blocks: &[char], tail: &str) -> String {
        let mut text: String = blocks
            .iter()
            .map(|c| c.to_string().repeat(FINGERPRINT_BLOCK_BYTES))
            .collect();
        text.push_str(tail);
        text
    }

    #[test]
    fn prefix_fingerprint_matches_whole_blocks_from_the_start() {
        let first = PrefixFingerprint::of(&body(&['a', 'b'], "xyz"));
        // The same first two blocks, a different partial third one.
        let grown = PrefixFingerprint::of(&body(&['a', 'b'], "uvwxyz"));
        assert_eq!(
            first.common_prefix_bytes(&grown),
            2 * FINGERPRINT_BLOCK_BYTES
        );
        // An identical body is shared whole, partial last block included.
        assert_eq!(first.common_prefix_bytes(&first), first.len);
        // A change in the first block shares nothing after it.
        let changed = PrefixFingerprint::of(&body(&['c', 'b'], "xyz"));
        assert_eq!(first.common_prefix_bytes(&changed), 0);
    }

    #[test]
    fn a_placement_is_charged_its_whole_prompt() {
        let prompt = SizedPrompt::of(&body(&['a'], ""));
        let whole = tokens_of_bytes(FINGERPRINT_BLOCK_BYTES);
        assert_eq!(
            charge(None, Some(&prompt), Placement::Placed, false),
            Some(PrefillCharge::whole(whole))
        );
        // The rendered length replaces the estimate.
        assert_eq!(
            charge(Some(77), Some(&prompt), Placement::Placed, false),
            Some(PrefillCharge::whole(77))
        );
        assert_eq!(
            charge(Some(77), None, Placement::Placed, false),
            Some(PrefillCharge::whole(77))
        );
        // Nothing to size it by: a request of unknown size.
        assert_eq!(charge(None, None, Placement::Placed, false), None);
    }

    #[test]
    fn a_sticky_hit_is_charged_its_growth() {
        let previous = SizedPrompt::of(&body(&['a', 'b'], ""));
        let grown = SizedPrompt::of(&body(&['a', 'b', 'c'], ""));
        let block = tokens_of_bytes(FINGERPRINT_BLOCK_BYTES);
        let hit = Placement::StickyHit {
            previous: Some(&previous),
        };
        assert_eq!(
            charge(None, Some(&grown), hit, false),
            Some(PrefillCharge {
                new_tokens: block,
                cached_tokens: 2 * block,
            })
        );
        // No recorded prompt: the whole prompt.
        let unrecorded = Placement::StickyHit { previous: None };
        assert_eq!(
            charge(None, Some(&grown), unrecorded, false),
            Some(PrefillCharge::whole(3 * block))
        );
    }

    #[test]
    fn a_sticky_hit_is_credited_only_the_common_prefix() {
        let previous = SizedPrompt::of(&body(&['a', 'b', 'c'], ""));
        // The session rewrote its second block: only the first is credited.
        let rewritten = SizedPrompt::of(&body(&['a', 'x', 'c', 'd'], ""));
        let block = tokens_of_bytes(FINGERPRINT_BLOCK_BYTES);
        let hit = Placement::StickyHit {
            previous: Some(&previous),
        };
        assert_eq!(
            charge(None, Some(&rewritten), hit, false),
            Some(PrefillCharge {
                new_tokens: 3 * block,
                cached_tokens: block,
            })
        );
        // A shorter body is credited at most what it shares.
        let compacted = SizedPrompt::of(&body(&['x'], ""));
        let hit = Placement::StickyHit {
            previous: Some(&previous),
        };
        assert_eq!(
            charge(None, Some(&compacted), hit, false),
            Some(PrefillCharge::whole(block))
        );
    }

    #[test]
    fn a_rendered_sticky_hit_caps_the_growth_at_the_rendered_prompt() {
        let previous = SizedPrompt::of(&body(&['a', 'b'], ""));
        let grown = SizedPrompt::of(&body(&['a', 'b', 'c'], ""));
        let block = tokens_of_bytes(FINGERPRINT_BLOCK_BYTES);
        let hit = || Placement::StickyHit {
            previous: Some(&previous),
        };
        assert_eq!(
            charge(Some(1000), Some(&grown), hit(), false),
            Some(PrefillCharge {
                new_tokens: block,
                cached_tokens: 1000 - block,
            })
        );
        assert_eq!(
            charge(Some(10), Some(&grown), hit(), false),
            Some(PrefillCharge::whole(10))
        );
    }

    #[test]
    fn a_request_that_skips_the_prefix_cache_is_charged_whole() {
        let previous = SizedPrompt::of(&body(&['a', 'b'], ""));
        let same = SizedPrompt::of(&body(&['a', 'b'], ""));
        let hit = Placement::StickyHit {
            previous: Some(&previous),
        };
        assert_eq!(
            charge(None, Some(&same), hit, true),
            Some(PrefillCharge::whole(same.tokens))
        );
    }

    #[test]
    fn token_load_adds_a_request_equivalent() {
        assert_eq!(prefill_token_load(0, 0), 0);
        assert_eq!(
            prefill_token_load(100, 2),
            100 + 2 * PREFILL_REQUEST_TOKEN_EQUIVALENT as usize
        );
        assert_eq!(prefill_token_load(u64::MAX, 3), usize::MAX);
    }

    /// Every field that makes the backend skip its prefix cache counts.
    #[test]
    fn skips_prefix_cache_read_checks_every_field() {
        for (body, expected) in [
            (json!({"prompt":[1,2]}), false),
            (json!({"skip_reading_prefix_cache":false}), false),
            (json!({"skip_reading_prefix_cache":null}), false),
            (json!({"skip_reading_prefix_cache":true}), true),
            (json!({"skip_reading_prefix_cache":"false"}), true),
            (
                json!({"extra_body":{"skip_reading_prefix_cache":true}}),
                true,
            ),
            (json!({"prompt_logprobs":0}), true),
            (json!({"prompt_logprobs":false}), false),
            (
                json!({"sampling_params":{"prompt_logprob_token_ids":[[1]]}}),
                true,
            ),
            (
                json!({"prompt_logprob_start":32,"skip_reading_prefix_cache":false}),
                true,
            ),
            (json!({"echo":true,"logprobs":1}), true),
            (json!({"echo":true,"extra_body":{"top_logprobs":2}}), true),
            (json!({"echo":false,"logprobs":1}), false),
            (json!({"echo":true,"logprobs":false}), false),
            (json!({"extra_body":"skip"}), true),
            (
                json!({"cache_salt":"tenant","echo":true,"logprobs":1}),
                true,
            ),
            (
                json!({"skip_reading_external_kv":true,"prompt_logprobs":0}),
                true,
            ),
            // These still read the local prefix cache.
            (json!({"skip_reading_external_kv":true}), false),
            (json!({"cache_salt":"tenant"}), false),
            (json!(["not", "an", "object"]), false),
        ] {
            assert_eq!(skips_prefix_cache_read(&body), expected, "{body}");
            assert_eq!(
                text_skips_prefix_cache_read(&body.to_string()),
                expected,
                "{body}"
            );
        }
        // A prompt that only mentions a field is parsed and does not count.
        let mention = json!({"prompt":"what does skip_reading_prefix_cache do?"});
        assert!(!text_skips_prefix_cache_read(&mention.to_string()));
        // Not JSON: nothing to read.
        assert!(!text_skips_prefix_cache_read("skip_reading_prefix_cache"));
    }
}
