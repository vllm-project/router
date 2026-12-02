//! Engine-compatible `sha256_cbor` prefix chains for token and named-LoRA inputs.
//!
//! Use the verified engine root or its exact resolved seed. The numeric seed
//! constructor validates the Python range; `from_seed` also supports vLLM's
//! verified fixed default. Unsupported extra-key contracts remain uncredited.

use sha2::{Digest, Sha256};
use smallvec::SmallVec;

/// Full 32-byte, engine-compatible `sha256_cbor` sequence digest.
///
/// The decoder preserves the publisher's bytes. This module generates the
/// corresponding request chain for the supported `sha256_cbor` contracts.
pub type SequenceHash = [u8; 32];

/// Worker-rendered identity for one image placeholder in a chat prompt.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ImageFeature {
    hash: String,
    offset: usize,
    end: usize,
}

impl ImageFeature {
    pub(crate) fn new(hash: &str, offset: usize, length: usize, tokens: usize) -> Option<Self> {
        let end = offset.checked_add(length)?;
        (length != 0 && end <= tokens && is_image_hash(hash)).then(|| Self {
            hash: hash.to_owned(),
            offset,
            end,
        })
    }

    fn key(&self, start: usize, end: usize) -> Option<(&str, i64)> {
        (start < self.end && self.offset < end)
            .then_some((self.hash.as_str(), self.offset as i64 - start as i64))
    }
}

/// Ordered, validated image features rendered for one prompt.
///
/// vLLM's `_gen_mm_extra_hash_keys` assumes `mm_features` is sorted by
/// `mm_position.offset` and includes every feature intersecting the block.
/// This collection enforces the same non-overlapping positional order before
/// any hash is credited. An empty collection is not a valid image identity;
/// text-only prompts carry `None` instead.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ImageFeatures {
    features: Vec<ImageFeature>,
}

impl ImageFeatures {
    pub(crate) fn new(features: Vec<ImageFeature>) -> Option<Self> {
        if features.is_empty() {
            return None;
        }
        // Sorted offsets plus `next.offset >= previous.end` rejects both
        // out-of-order and overlapping geometry.
        if features.windows(2).any(|pair| pair[1].offset < pair[0].end) {
            return None;
        }
        Some(Self { features })
    }

    #[cfg_attr(coverage_nightly, coverage(off))]
    #[cfg(test)]
    pub(crate) fn single(hash: &str, offset: usize, length: usize, tokens: usize) -> Option<Self> {
        Self::new(vec![ImageFeature::new(hash, offset, length, tokens)?])
    }

    #[cfg_attr(coverage_nightly, coverage(off))]
    #[cfg(test)]
    pub(crate) fn is_empty(&self) -> bool {
        self.features.is_empty()
    }

    #[cfg_attr(coverage_nightly, coverage(off))]
    #[cfg(test)]
    pub(crate) fn len(&self) -> usize {
        self.features.len()
    }

    /// Every feature intersecting `[start, end)`, in positional order, as the
    /// `("mm", identifier, relative_offset)` keys vLLM hashes for this block.
    ///
    /// Validation makes both window predicates monotonic over the vector:
    /// offsets are strictly increasing, and `next.offset >= previous.end`
    /// with `length != 0` makes ends strictly increasing too. So
    /// `feature.end <= start` holds up to the first feature that reaches into
    /// the window and fails from there on, and `feature.offset < end` holds
    /// until the first feature that starts at or after the window.
    /// `partition_point` therefore skips the already-ended features in
    /// O(log n), `take_while` stops after the intersecting run, and `key`
    /// keeps exactly the k features vLLM hashes — O(log n + k) per block
    /// instead of scanning every image for every block.
    pub(crate) fn keys(&self, start: usize, end: usize) -> SmallVec<[(&str, i64); 4]> {
        let first = self
            .features
            .partition_point(|feature| feature.end <= start);
        self.features[first..]
            .iter()
            .take_while(|feature| feature.offset < end)
            .filter_map(|feature| feature.key(start, end))
            .collect()
    }
}

pub(crate) fn is_image_hash(hash: &str) -> bool {
    let digest = hash.strip_prefix("content:").unwrap_or(hash);
    digest.len() == 64 && digest.bytes().all(|byte| byte.is_ascii_hexdigit())
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BlockKeyGenerator {
    block_size: usize,
    none_hash: SequenceHash,
    lookahead_tokens: usize,
}

impl BlockKeyGenerator {
    /// Require a positive block size and a canonical numeric Python hash seed.
    /// Panics if the block size is zero or the seed exceeds `u32::MAX`.
    pub fn new(block_size: usize, hash_seed: u64) -> Self {
        assert!(block_size > 0, "block_size must be greater than zero");
        assert!(
            hash_seed <= u64::from(u32::MAX),
            "hash_seed must fit PYTHONHASHSEED"
        );
        let seed = hash_seed.to_string();
        Self::from_seed(block_size, &seed)
    }

    /// Derive the root from vLLM's resolved seed string, including the fixed
    /// `vllm-none-hash` seed when the worker uses it.
    pub fn from_seed(block_size: usize, seed: &str) -> Self {
        assert!(block_size > 0 && !seed.is_empty(), "invalid hash contract");
        let mut encoded = Vec::with_capacity(seed.len() + 9);
        encode_text(&mut encoded, seed);
        Self {
            block_size,
            none_hash: digest(&encoded),
            lookahead_tokens: 0,
        }
    }

    pub(crate) fn root_hash(&self) -> SequenceHash {
        self.none_hash
    }

    /// Use the engine's authenticated root digest without exposing its seed.
    pub fn from_root_hash(block_size: usize, root_hash: SequenceHash) -> Self {
        assert!(block_size > 0, "block_size must be greater than zero");
        Self {
            block_size,
            none_hash: root_hash,
            lookahead_tokens: 0,
        }
    }

    /// Apply the verified engine's future-token hash contract.
    pub(crate) fn with_lookahead(mut self, tokens: u32) -> Self {
        self.lookahead_tokens = tokens as usize;
        self
    }

    pub(crate) fn lookahead_tokens(&self) -> usize {
        self.lookahead_tokens
    }

    pub fn block_size(&self) -> usize {
        self.block_size
    }

    /// Return one key per complete block followed by its required lookahead.
    pub fn generate_block_keys(&self, token_ids: &[u32]) -> Vec<SequenceHash> {
        self.keys_after_with_extra(self.none_hash, token_ids, None, None)
    }

    pub(crate) fn generate_block_keys_for_images(
        &self,
        token_ids: &[u32],
        images: &ImageFeatures,
    ) -> Vec<SequenceHash> {
        if self.lookahead_tokens != 0 {
            return Vec::new();
        }
        self.keys_after_with_extra(self.none_hash, token_ids, None, Some(images))
    }

    /// Recompute a plain first block with the same encoding as request lookup.
    pub(crate) fn plain_root_block(&self, token_ids: &[u32]) -> Option<SequenceHash> {
        self.root_block(token_ids, &[])
    }

    pub(crate) fn root_block(
        &self,
        token_ids: &[u32],
        image_keys: &[(&str, i64)],
    ) -> Option<SequenceHash> {
        if self.lookahead_tokens != 0 {
            return None;
        }
        let block = token_ids.get(..self.block_size)?;
        Some(hash_block(
            &mut Vec::new(),
            &self.none_hash,
            block,
            None,
            image_keys,
            &[],
        ))
    }

    /// The same chain for one LoRA adapter. vLLM hashes each adapter block with
    /// `[["lora", name, path]]` as extra keys, where `path` is the string the
    /// engine was launched with, so this reproduces the adapter's chain instead
    /// of the base chain.
    pub fn generate_block_keys_for_adapter(
        &self,
        token_ids: &[u32],
        name: &str,
        path: &str,
    ) -> Vec<SequenceHash> {
        self.keys_after_with_extra(self.none_hash, token_ids, Some((name, path)), None)
    }

    /// The same chain for one LoRA adapter over a multimodal prompt. vLLM
    /// hashes each such block with `[["lora", name, path], ...image keys]` —
    /// the adapter key first, then every image key in positional order — so
    /// this reproduces the combined chain instead of either single-extra-key
    /// chain. Like the image-only chain, a lookahead contract stays
    /// uncredited and returns an empty chain.
    pub(crate) fn generate_block_keys_for_adapter_and_images(
        &self,
        token_ids: &[u32],
        name: &str,
        path: &str,
        images: &ImageFeatures,
    ) -> Vec<SequenceHash> {
        if self.lookahead_tokens != 0 {
            return Vec::new();
        }
        self.keys_after_with_extra(self.none_hash, token_ids, Some((name, path)), Some(images))
    }

    fn keys_after_with_extra(
        &self,
        parent: SequenceHash,
        token_ids: &[u32],
        adapter: Option<(&str, &str)>,
        images: Option<&ImageFeatures>,
    ) -> Vec<SequenceHash> {
        let mut parent = parent;
        let mut encoded = Vec::new();
        let hashable_tokens = token_ids.len().saturating_sub(self.lookahead_tokens);
        token_ids[..hashable_tokens]
            .chunks_exact(self.block_size)
            .enumerate()
            .map(|(index, tokens)| {
                let end = (index + 1) * self.block_size;
                let start = end - self.block_size;
                let lookahead = &token_ids[end..end + self.lookahead_tokens];
                let image_keys: SmallVec<[(&str, i64); 4]> =
                    images.map_or_else(SmallVec::new, |images| images.keys(start, end));
                parent = hash_block(
                    &mut encoded,
                    &parent,
                    tokens,
                    adapter,
                    image_keys.as_slice(),
                    lookahead,
                );
                parent
            })
            .collect()
    }
}

fn hash_block(
    encoded: &mut Vec<u8>,
    parent: &SequenceHash,
    token_ids: &[u32],
    adapter: Option<(&str, &str)>,
    image_keys: &[(&str, i64)],
    lookahead: &[u32],
) -> SequenceHash {
    encoded.clear();
    encoded.reserve(40 + token_ids.len() * 3);

    // Canonical CBOR for [parent_hash, token_ids, extra_keys].
    encode_major(encoded, 4, 3);
    encode_major(encoded, 2, parent.len() as u64);
    encoded.extend_from_slice(parent);
    encode_major(encoded, 4, token_ids.len() as u64);
    for &token_id in token_ids {
        encode_major(encoded, 0, u64::from(token_id));
    }
    if !lookahead.is_empty() {
        // vLLM wraps the original extra keys and appends the lookahead IDs.
        encode_major(encoded, 4, 1 + lookahead.len() as u64);
    }
    if adapter.is_none() && image_keys.is_empty() {
        encoded.push(0xf6);
    } else {
        encode_major(
            encoded,
            4,
            image_keys.len() as u64 + u64::from(adapter.is_some()),
        );
        if let Some((name, path)) = adapter {
            encode_major(encoded, 4, 3);
            encode_text(encoded, "lora");
            encode_text(encoded, name);
            encode_text(encoded, path);
        }
        for &(hash, offset) in image_keys {
            encode_major(encoded, 4, 3);
            encode_text(encoded, "mm");
            encode_text(encoded, hash);
            if offset < 0 {
                encode_major(encoded, 1, (!offset) as u64);
            } else {
                encode_major(encoded, 0, offset as u64);
            }
        }
    }
    for &token_id in lookahead {
        encode_major(encoded, 0, u64::from(token_id));
    }

    digest(encoded)
}

fn encode_text(output: &mut Vec<u8>, value: &str) {
    encode_major(output, 3, value.len() as u64);
    output.extend_from_slice(value.as_bytes());
}

fn encode_major(output: &mut Vec<u8>, major: u8, value: u64) {
    debug_assert!(major <= 7);
    let prefix = major << 5;
    match value {
        0..=23 => output.push(prefix | value as u8),
        24..=0xff => {
            output.push(prefix | 24);
            output.push(value as u8);
        }
        0x100..=0xffff => {
            output.push(prefix | 25);
            output.extend_from_slice(&(value as u16).to_be_bytes());
        }
        0x1_0000..=0xffff_ffff => {
            output.push(prefix | 26);
            output.extend_from_slice(&(value as u32).to_be_bytes());
        }
        _ => {
            output.push(prefix | 27);
            output.extend_from_slice(&value.to_be_bytes());
        }
    }
}

fn digest(bytes: &[u8]) -> SequenceHash {
    Sha256::digest(bytes).into()
}

#[cfg(all(test, feature = "cpu", feature = "ready"))]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    use super::*;

    fn from_hex(value: &str) -> SequenceHash {
        assert_eq!(value.len(), 64);
        let mut output = [0_u8; 32];
        for (index, byte) in output.iter_mut().enumerate() {
            *byte = u8::from_str_radix(&value[index * 2..index * 2 + 2], 16).unwrap();
        }
        output
    }

    #[test]
    fn default_seed_matches_vllm_033() {
        assert_eq!(
            BlockKeyGenerator::from_seed(16, "vllm-none-hash").root_hash(),
            from_hex("9bd96a485ad84efdafb72ee48a1d7a69bcead0f8f0433173941b276b9581eef0")
        );
    }

    #[test]
    fn sha256_cbor_matches_independent_vllm_goldens() {
        let generator = BlockKeyGenerator::new(128, 0);
        assert_eq!(
            generator.root_hash(),
            from_hex("4e1195df020de59e0d65a33a4279f1183e7ae4e5d980e309f8b55adff2e61c3e")
        );

        let tokens: Vec<u32> = (0..256).collect();
        assert_eq!(
            generator.generate_block_keys(&tokens),
            vec![
                from_hex("41b04e727e2efe6a5e35a707a47e3e11872b3215e1056d068d9bde11d7e22ce7"),
                from_hex("ad8f0385e9091ed10027f18191a8d1e7935ed4a2bf1768f047380def604d3987"),
            ]
        );
    }

    #[test]
    fn adapter_chain_matches_vllm_sha256_cbor() {
        // Generated with vLLM 0.33's LoRA extra keys and hash_block_tokens.
        let generator = BlockKeyGenerator::from_root_hash(4, std::array::from_fn(|i| i as u8));
        let tokens = [1, 23, 24, 256, 2, 255, 65536, 3];
        assert_eq!(
            generator.generate_block_keys_for_adapter(&tokens, "adapter-a", "/models/适配"),
            [
                from_hex("d7660db4552cadaf15169e06db24842cebb24c34973a48ac614a9b14801cab54"),
                from_hex("67998e38bee1644dfa2edf152c70f8d512209d8b4802ae1e704c80136b5a89eb"),
            ]
        );
    }

    #[test]
    fn lookahead_chains_match_vllm_sha256_cbor() {
        // Python hashlib over canonical CBOR for the vLLM 0.33 hash layout.
        let generator = BlockKeyGenerator::from_root_hash(2, std::array::from_fn(|i| i as u8));
        let lookahead = generator.clone().with_lookahead(1);
        let image = ImageFeatures::single(
            crate::kv_index::source::test_support::TEST_IMAGE_HASH,
            0,
            2,
            5,
        )
        .unwrap();
        assert!(image.keys(2, 4).is_empty());
        assert!(lookahead
            .generate_block_keys_for_images(&[1, 2, 3, 4, 5], &image)
            .is_empty());
        let hashes = lookahead.generate_block_keys(&[1, 2, 3, 4, 5]);
        assert_eq!(
            hashes,
            [
                from_hex("965f0a94f2a1c261565764dd67239779cb02a723253fcd6168feb4a6f1a5e75d"),
                from_hex("11ce81d6c93598c4a80f87fde74bc9a75235fc0bfc158f50a63c05969c8934c9"),
            ]
        );
        assert_eq!(lookahead.generate_block_keys(&[1, 2, 3, 4]), &hashes[..1]);
        let changed = lookahead.generate_block_keys(&[1, 2, 3, 4, 6]);
        assert_eq!(changed[0], hashes[0]);
        assert_ne!(changed[1], hashes[1]);
        assert_eq!(
            generator.with_lookahead(2).generate_block_keys_for_adapter(
                &[1, 2, 3, 4],
                "a",
                "/lora"
            ),
            [from_hex(
                "64def2c18e799b00f00514594e50aee78e32625338d10b3ff5e92445e8fc03b9"
            )]
        );
    }

    #[test]
    fn sha256_cbor_matches_python_integer_boundaries_and_seeds() {
        #[derive(serde::Deserialize)]
        struct OracleCase {
            seed: u64,
            none_hash: String,
            block_hashes: Vec<String>,
        }
        #[derive(serde::Deserialize)]
        struct Oracle {
            algorithm: String,
            cbor2_version: String,
            block_size: usize,
            token_ids: Vec<u32>,
            trailing_partial_tokens: usize,
            cases: Vec<OracleCase>,
        }

        // Python hashlib + cbor2 5.6.5 oracle, independent of this encoder.
        // Synthetic inputs: Apache-2.0; serialization cases, not inference
        // requests. Contract: vLLM v0.29.0 vllm/utils/hashing.py
        // (sha256_cbor) and vllm/v1/core/kv_cache_utils.py
        // (init_none_hash / hash_block_tokens). No engine run is implied.
        // Canonical-CBOR inputs are retained for representation review.
        let oracle: Oracle = serde_json::from_str(include_str!(
            "../../tests/rust/fixtures/kv_cbor/python_oracle.json"
        ))
        .unwrap();
        assert_eq!(oracle.algorithm, "sha256_cbor");
        assert_eq!(oracle.cbor2_version, "5.6.5");
        assert_eq!(oracle.block_size, 16);
        assert_eq!(oracle.token_ids.len(), 35);
        assert_eq!(oracle.trailing_partial_tokens, 3);
        assert_eq!(
            oracle
                .cases
                .iter()
                .map(|case| case.seed)
                .collect::<Vec<_>>(),
            [0, 42]
        );
        for case in oracle.cases {
            let generator = BlockKeyGenerator::new(oracle.block_size, case.seed);
            assert_eq!(generator.root_hash(), from_hex(&case.none_hash));
            let expected: Vec<_> = case
                .block_hashes
                .iter()
                .map(|hash| from_hex(hash))
                .collect();
            assert_eq!(expected.len(), 2);
            assert_eq!(
                generator.generate_block_keys(&oracle.token_ids),
                expected,
                "canonical-CBOR boundaries and hash chain for seed {}",
                case.seed
            );
            assert_eq!(
                generator.generate_block_keys(&oracle.token_ids[..32]),
                expected,
                "trailing partial tokens must not alter complete block hashes"
            );
        }
    }

    #[test]
    fn mm_extra_keys_match_installed_vllm_multi_image_oracle() {
        #[derive(serde::Deserialize)]
        struct OracleFeature {
            identifier: String,
            offset: usize,
            length: usize,
        }
        #[derive(serde::Deserialize)]
        struct OracleCase {
            name: String,
            none_hash: String,
            block_size: usize,
            token_ids: Vec<u32>,
            features: Vec<OracleFeature>,
            block_extra_keys: Vec<Option<Vec<(String, String, i64)>>>,
            block_hashes: Vec<String>,
        }
        #[derive(serde::Deserialize)]
        struct Oracle {
            schema_version: u32,
            algorithm: String,
            vllm_version: String,
            kv_cache_utils_sha256: String,
            mm_extra_keys_sha256: String,
            cases: Vec<OracleCase>,
        }

        // Frozen from the installed vLLM 0.34.1rc1.dev173 owner by
        // tests/rust/fixtures/kv_cbor/generate_mm_extra_keys_oracle.py. The
        // vectors are the engine's own _gen_mm_extra_hash_keys and
        // hash_block_tokens output, not a Rust reimplementation.
        let oracle: Oracle = serde_json::from_str(include_str!(
            "../../tests/rust/fixtures/kv_cbor/mm_extra_keys_oracle.json"
        ))
        .unwrap();
        assert_eq!(oracle.schema_version, 1);
        assert_eq!(oracle.algorithm, "sha256_cbor");
        assert_eq!(oracle.vllm_version, "0.34.1rc1.dev173+g5aea30579");
        assert_eq!(
            oracle.kv_cache_utils_sha256,
            "ffac984988ac0d2d250d4536c01bf4344c193130ad702ff2c0f34fde4907a88d"
        );
        assert_eq!(
            oracle.mm_extra_keys_sha256,
            "b7886f59849b49dedef0b7c3489d5b1fe6a67059eb1abb52a5d1b8fa162b417a"
        );
        assert_eq!(oracle.cases.len(), 11);

        for case in oracle.cases {
            let generator =
                BlockKeyGenerator::from_root_hash(case.block_size, from_hex(&case.none_hash));
            let expected: Vec<_> = case
                .block_hashes
                .iter()
                .map(|hash| from_hex(hash))
                .collect();
            assert!(!expected.is_empty(), "{}", case.name);
            if case.features.is_empty() {
                // Zero-image prompts stay on the plain text chain.
                assert_eq!(
                    generator.generate_block_keys(&case.token_ids),
                    expected,
                    "{}",
                    case.name
                );
                assert!(
                    case.block_extra_keys.iter().all(|keys| keys.is_none()),
                    "{}",
                    case.name
                );
                continue;
            }
            let features = case
                .features
                .iter()
                .map(|feature| {
                    ImageFeature::new(
                        &feature.identifier,
                        feature.offset,
                        feature.length,
                        case.token_ids.len(),
                    )
                })
                .collect::<Option<Vec<_>>>()
                .unwrap();
            let images = ImageFeatures::new(features).unwrap();
            assert_eq!(
                generator.generate_block_keys_for_images(&case.token_ids, &images),
                expected,
                "{}",
                case.name
            );
            assert_eq!(case.block_extra_keys.len(), expected.len());
            for (index, expected_keys) in case.block_extra_keys.iter().enumerate() {
                let start = index * case.block_size;
                let actual: Vec<(String, i64)> = images
                    .keys(start, start + case.block_size)
                    .into_iter()
                    .map(|(hash, offset)| (hash.to_owned(), offset))
                    .collect();
                let expected_keys: Vec<(String, i64)> = expected_keys
                    .as_ref()
                    .map(|keys| {
                        keys.iter()
                            .map(|(tag, hash, offset)| {
                                assert_eq!(tag, "mm", "{}", case.name);
                                (hash.clone(), *offset)
                            })
                            .collect()
                    })
                    .unwrap_or_default();
                assert_eq!(
                    actual, expected_keys,
                    "{} block {} extra keys",
                    case.name, index
                );
            }
        }
    }

    #[test]
    fn existing_single_image_vectors_remain_byte_identical() {
        use crate::kv_index::source::test_support::TEST_IMAGE_HASH;

        let generator = BlockKeyGenerator::new(64, 0);
        let tokens: Vec<u32> = (0..128).collect();
        for (identifier, expected) in [
            (
                TEST_IMAGE_HASH.to_owned(),
                [
                    "702e3c6a2d000b3eb7efba64ac0d2faecbc18c68da6e7b43bbf3a61dfcc4d110",
                    "0ade0d242ddfcfc955a0bdc7a83168cf2cce2c9b3543a93320e976c369e01ca7",
                ],
            ),
            (
                format!("content:{TEST_IMAGE_HASH}"),
                [
                    "6521a2f6cff15637a5767844512eb22531d85a1834d4ad81fa398c5d601895f7",
                    "8e23a619de5fe86153b8ed771642bd6ad6e326a11ff920a45c889d9617411d76",
                ],
            ),
        ] {
            let images = ImageFeatures::single(&identifier, 60, 8, tokens.len()).unwrap();
            assert_eq!(
                generator.generate_block_keys_for_images(&tokens, &images),
                expected.map(from_hex).to_vec()
            );
            assert_eq!(images.keys(0, 64).to_vec(), vec![(identifier.as_str(), 60)]);
            assert_eq!(
                images.keys(64, 128).to_vec(),
                vec![(identifier.as_str(), -4)]
            );
        }
    }

    #[test]
    fn image_features_reject_ambiguous_geometry() {
        let hash = "a".repeat(64);
        let other = "b".repeat(64);
        let feature = |hash: &str, offset, length| ImageFeature::new(hash, offset, length, 32);
        assert!(ImageFeatures::new(Vec::new()).is_none());
        assert!(ImageFeatures::single(&hash, 0, 0, 32).is_none());
        assert!(ImageFeatures::single(&hash, 31, 2, 32).is_none());
        assert!(ImageFeatures::single("uuid:client-image", 0, 1, 32).is_none());
        assert!(ImageFeatures::single(&hash[..63], 0, 1, 32).is_none());

        let out_of_order = vec![
            feature(&hash, 10, 2).unwrap(),
            feature(&other, 2, 2).unwrap(),
        ];
        assert!(ImageFeatures::new(out_of_order).is_none());
        let overlap = vec![
            feature(&hash, 2, 4).unwrap(),
            feature(&other, 4, 2).unwrap(),
        ];
        assert!(ImageFeatures::new(overlap).is_none());
        let same_offset = vec![
            feature(&hash, 2, 2).unwrap(),
            feature(&other, 2, 2).unwrap(),
        ];
        assert!(ImageFeatures::new(same_offset).is_none());

        let valid = ImageFeatures::new(vec![
            feature(&hash, 2, 2).unwrap(),
            feature(&other, 4, 3).unwrap(),
            feature(&hash, 20, 2).unwrap(),
        ])
        .unwrap();
        assert_eq!(valid.len(), 3);
        assert!(!valid.is_empty());
        assert_eq!(
            valid.keys(0, 8).to_vec(),
            vec![(hash.as_str(), 2), (other.as_str(), 4)]
        );
    }

    #[test]
    fn image_keys_bounded_scan_matches_full_scan() {
        // The replaced implementation, kept verbatim as the reference: the
        // old full scan of every feature for every window.
        fn reference(images: &ImageFeatures, start: usize, end: usize) -> Vec<(&str, i64)> {
            images
                .features
                .iter()
                .filter_map(|feature| feature.key(start, end))
                .collect()
        }
        fn check(images: &ImageFeatures, windows: &[(usize, usize)]) {
            for &(start, end) in windows {
                assert_eq!(
                    images.keys(start, end).to_vec(),
                    reference(images, start, end),
                    "window [{start}, {end}) over {} features",
                    images.len()
                );
            }
        }

        let hash = |index: usize| format!("{index:064x}");
        let feature = |hash: &str, offset: usize, length: usize, tokens: usize| {
            ImageFeature::new(hash, offset, length, tokens).unwrap()
        };

        // One image: every ordered window inside the prompt, plus windows at
        // and past the text, covers the prefix before the image, the text
        // suffix after it, and exact block boundaries.
        let single_hash = hash(1);
        let single = ImageFeatures::new(vec![feature(&single_hash, 60, 8, 128)]).unwrap();
        let windows: Vec<(usize, usize)> = (0..=128)
            .flat_map(|start| (start..=128).map(move |end| (start, end)))
            .collect();
        check(&single, &windows);
        check(&single, &[(128, 128), (128, 129), (129, 192), (192, 200)]);

        // Gaps, adjacency, exact block boundaries, two images sharing one
        // block, and an image spanning a boundary, each named and then swept
        // over every window.
        let hashes: [String; 6] = std::array::from_fn(|index| hash(index + 2));
        let mixed = ImageFeatures::new(vec![
            feature(&hashes[0], 4, 5, 64),
            feature(&hashes[1], 10, 3, 64), // adjacent to the first, same block
            feature(&hashes[2], 16, 4, 64), // starts exactly on the block boundary
            feature(&hashes[3], 30, 6, 64), // spans the block-32 boundary
            feature(&hashes[4], 48, 2, 64), // gap before it
            feature(&hashes[5], 60, 4, 64), // ends exactly with the prompt
        ])
        .unwrap();
        assert!(mixed.keys(0, 4).is_empty()); // before the first image
        assert!(mixed.keys(50, 60).is_empty()); // text suffix after the last image
        assert_eq!(
            mixed.keys(0, 16).to_vec(),
            vec![(hashes[0].as_str(), 4), (hashes[1].as_str(), 10)]
        );
        assert_eq!(
            mixed.keys(16, 32).to_vec(),
            vec![(hashes[2].as_str(), 0), (hashes[3].as_str(), 14)]
        );
        assert_eq!(mixed.keys(32, 48).to_vec(), vec![(hashes[3].as_str(), -2)]);
        assert_eq!(
            mixed.keys(48, 64).to_vec(),
            vec![(hashes[4].as_str(), 0), (hashes[5].as_str(), 12)]
        );
        let windows: Vec<(usize, usize)> = (0..=64)
            .flat_map(|start| (start..=64).map(move |end| (start, end)))
            .collect();
        check(&mixed, &windows);
        check(&mixed, &[(64, 64), (64, 80), (65, 96)]);

        // A larger set so the binary search skips a real prefix and the
        // intersecting run stays short next to n: block-aligned windows plus
        // sliding windows of varied spans from every offset.
        let mut positions: Vec<(usize, usize)> = Vec::new();
        let mut offset = 0;
        for index in 0..300 {
            offset += (index % 7) + 1;
            let length = (index % 5) + 1;
            positions.push((offset, length));
            offset += length;
        }
        let large_tokens = offset;
        let large = ImageFeatures::new(
            positions
                .iter()
                .enumerate()
                .map(|(index, &(offset, length))| {
                    feature(&hash(index), offset, length, large_tokens)
                })
                .collect(),
        )
        .unwrap();
        let mut windows: Vec<(usize, usize)> = (0..=large_tokens / 16 + 2)
            .map(|block| (block * 16, block * 16 + 16))
            .collect();
        for span in [1usize, 2, 3, 7, 16, 33, 64] {
            windows.extend((0..=large_tokens).map(|start| (start, start + span)));
        }
        check(&large, &windows);
    }

    #[test]
    fn adapter_and_images_chain_matches_the_manual_hash_block_chain() {
        let generator = BlockKeyGenerator::new(16, 42);
        let tokens: Vec<u32> = (0..64).collect();
        let first_hash = "a".repeat(64);
        let second_hash = "b".repeat(64);
        let images = ImageFeatures::new(vec![
            ImageFeature::new(&first_hash, 5, 6, tokens.len()).unwrap(),
            ImageFeature::new(&second_hash, 30, 9, tokens.len()).unwrap(),
        ])
        .unwrap();

        // The manual chain hashes every complete block with the LoRA key
        // first and then the image keys in positional order, parenting each
        // block on the previous hash — exactly vLLM's combined extra keys.
        // The old literal full scan keeps the image keys independent of the
        // optimized `keys` under test above.
        let mut parent = generator.root_hash();
        let mut manual = Vec::new();
        let mut encoded = Vec::new();
        for (index, block) in tokens.chunks_exact(16).enumerate() {
            let end = (index + 1) * 16;
            let start = end - 16;
            let image_keys: Vec<(&str, i64)> = images
                .features
                .iter()
                .filter_map(|feature| feature.key(start, end))
                .collect();
            parent = hash_block(
                &mut encoded,
                &parent,
                block,
                Some(("lora-a", "/models/lora-a")),
                &image_keys,
                &[],
            );
            manual.push(parent);
        }

        let combined = generator.generate_block_keys_for_adapter_and_images(
            &tokens,
            "lora-a",
            "/models/lora-a",
            &images,
        );
        assert_eq!(combined, manual);
        // Neither single-extra-key chain may stand in for the combined one.
        assert_ne!(
            combined,
            generator.generate_block_keys_for_adapter(&tokens, "lora-a", "/models/lora-a")
        );
        assert_ne!(
            combined,
            generator.generate_block_keys_for_images(&tokens, &images)
        );
    }

    #[test]
    fn combined_chain_matches_the_engine_cbor_order_golden() {
        // Independent canonical-CBOR vector for the combined LoRA+mm layout.
        // The layout is cross-validated against every engine golden already
        // pinned in this module (plain seed-0 chain, LoRA-only chain,
        // single-image chain in both identifier namespaces); the key order
        // follows the pinned vLLM owner (kv_cache_utils.py sha256
        // ffac9849...), whose generate_block_hash_extra_keys concatenates
        // lora_extra_keys + mm_extra_keys. Same geometry as the manual-chain
        // test above, so a swapped adapter/image order fails here even though
        // that test shares hash_block with production.
        let generator = BlockKeyGenerator::new(16, 42);
        let tokens: Vec<u32> = (0..64).collect();
        let first_hash = "a".repeat(64);
        let second_hash = "b".repeat(64);
        let images = ImageFeatures::new(vec![
            ImageFeature::new(&first_hash, 5, 6, tokens.len()).unwrap(),
            ImageFeature::new(&second_hash, 30, 9, tokens.len()).unwrap(),
        ])
        .unwrap();
        assert_eq!(
            generator.generate_block_keys_for_adapter_and_images(
                &tokens,
                "lora-a",
                "/models/lora-a",
                &images,
            ),
            [
                from_hex("67c49c358cc4d85bd01a7b6ae89078411070a5dfb02f4f31941b83915500cb0e"),
                from_hex("161765afe7c8f1856287bbc588da48da4d339e6138324527f1f82d455f7321ac"),
                from_hex("dac33f5b0c91f3c6e41b6aac20c30028829beefe03d6bf5bb474195b46e29069"),
                from_hex("d5a68b7ab4bbb2ed0132b14e3394eabf8bb6e519bdbf5ac6f5748bf3b361a26e"),
            ]
        );
    }

    #[test]
    fn adapter_and_images_chain_refuses_lookahead() {
        let hash = "c".repeat(64);
        let images = ImageFeatures::single(&hash, 0, 2, 5).unwrap();
        let lookahead = BlockKeyGenerator::new(4, 0).with_lookahead(1);
        assert!(lookahead
            .generate_block_keys_for_adapter_and_images(
                &[1, 2, 3, 4, 5],
                "lora-a",
                "/lora",
                &images
            )
            .is_empty());
    }

    #[test]
    fn identical_suffix_tokens_with_different_prefixes_have_distinct_sequence_hashes() {
        let generator = BlockKeyGenerator::new(2, 0);
        let first = generator.generate_block_keys(&[1, 2, 5, 6]);
        let second = generator.generate_block_keys(&[3, 4, 5, 6]);
        assert_ne!(first[1], second[1]);
    }

    #[test]
    fn maximum_python_seed_matches_canonical_cbor() {
        // Independent SHA-256 of CBOR text 0x6a || "4294967295".
        assert_eq!(
            BlockKeyGenerator::new(16, u64::from(u32::MAX)).root_hash(),
            from_hex("177f280a5695322a18f16c96a26dc99d9c03f905940103dfe24a9c646fe446a8")
        );
    }

    #[test]
    #[should_panic(expected = "hash_seed must fit PYTHONHASHSEED")]
    fn seed_above_python_range_is_rejected() {
        BlockKeyGenerator::new(16, u64::from(u32::MAX) + 1);
    }

    #[test]
    fn trailing_partial_block_is_not_hashed() {
        let generator = BlockKeyGenerator::new(16, 0);
        assert!(generator.generate_block_keys(&[1; 15]).is_empty());
        assert_eq!(generator.generate_block_keys(&[1; 31]).len(), 1);
    }
}
