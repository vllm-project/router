//! Shared event fixtures; callers set model and residency-specific fields.

use std::sync::Arc;

use super::events::mooncake_store::PoolSource;
use super::events::wire::{BlockRemoved, BlockStored, ExternalBlockHash, KVEvent, KVEventBatch};
use crate::kv_index::storage::source_transaction::StreamPhase;
use crate::kv_index::{
    CacheGroup, GroupRule, PoolAccess, PoolGroup, RoutableTarget, SourceBinding,
};
use crate::policies::RegistrationCurrent;

/// A live single-rank owner for fixtures with no supervisor lifecycle.
pub(crate) fn current_registration() -> Arc<dyn RegistrationCurrent> {
    struct Current;

    impl RegistrationCurrent for Current {
        fn current(&self, rank: u32) -> bool {
            rank == 0
        }
    }

    Arc::new(Current)
}

impl SourceBinding {
    pub(in crate::kv_index) fn with_pool_access(mut self, source: Arc<PoolSource>) -> Self {
        assert!(self.accepts_pool(&source.access));
        self.pool_access
            .get_or_insert_with(Default::default)
            .get_mut()
            .push(source);
        self
    }
}

pub(in crate::kv_index) fn full_attention_pool(
    master: &str,
    tenant: &str,
    group_idx: u32,
    chunk_tokens: u32,
) -> PoolAccess {
    PoolAccess {
        data_master: master.into(),
        backend_id: master.into(),
        tenant_id: tenant.into(),
        allow_mixed_media: false,
        groups: vec![PoolGroup {
            group_idx,
            chunk_tokens,
            object_prefixes: vec!["model@".into()],
        }],
    }
}

pub(crate) fn full_binding(target: RoutableTarget, block_size: u32) -> SourceBinding {
    SourceBinding::new(
        target,
        vec![CacheGroup {
            group_idx: 0,
            block_size,
            kind: GroupRule::FullAttention,
        }],
        block_size,
        0,
        10_000,
    )
    .unwrap()
}

/// Continuous replay needs no cache reset, but must retire the old snapshot.
pub(crate) fn replay_same_stream(binding: &SourceBinding) {
    let generation = binding.control.generation();
    assert_ne!(generation, 0);
    let source_version = || {
        binding
            .index
            .with_source_snapshot(&binding.target, |view| view.source_version())
            .unwrap()
    };
    let version = source_version();
    assert!(version.is_current());

    let next_seq = binding.with_stream_batch(|state, tx| {
        assert!(state.visible() && state.phase == StreamPhase::Live);
        tx.suspend_source(&binding.target.instance_id, binding.target.dp_rank);
        state.hide();
        state.phase = StreamPhase::Replaying;
        state.next_seq.unwrap()
    });
    binding.finish_replay(next_seq).unwrap();
    assert_eq!(binding.control.generation(), generation);
    assert!(!version.is_current());
    assert!(source_version().is_current());
}

pub(crate) fn full_binding_with_adapter(
    target: RoutableTarget,
    block_size: u32,
    name: &str,
    path: &str,
) -> SourceBinding {
    full_binding(target, block_size).with_adapters(vec![(name.into(), path.into())])
}

pub(crate) fn full_store(
    tokens: &[u32],
    block_size: u32,
    adapter: Option<(&str, &str)>,
) -> BlockStored {
    let keys = crate::kv_index::request_hash::BlockKeyGenerator::new(block_size as usize, 0);
    let hashes = match adapter {
        Some((name, path)) => keys.generate_block_keys_for_adapter(tokens, name, path),
        None => keys.generate_block_keys(tokens),
    };
    let mut store = stored_block(
        hashes
            .into_iter()
            .map(|hash| ExternalBlockHash::Bytes(hash.to_vec()))
            .collect(),
        tokens.to_vec(),
        block_size,
    );
    store.group_idx = Some(0);
    store.kv_cache_spec_kind = Some("full_attention".into());
    store.lora_name = adapter.map(|(name, _)| name.to_owned());
    store
}

pub(crate) fn warm_full(binding: &SourceBinding, seq: u64, tokens: &[u32]) {
    let mut batch = event_batch(vec![KVEvent::BlockStored(full_store(
        tokens,
        binding.keys.block_size() as u32,
        None,
    ))]);
    batch.data_parallel_rank = Some(binding.target.dp_rank);
    binding.apply_batch(seq, &batch).unwrap();
}

pub(crate) const TEST_IMAGE_HASH: &str =
    "4de7f18a2817e217a8658d9ebb2b92460614615a862572c4c162f9f822393993";

pub(crate) const TEST_IMAGE_BLOCK_HASHES: [&str; 2] = [
    "702e3c6a2d000b3eb7efba64ac0d2faecbc18c68da6e7b43bbf3a61dfcc4d110",
    "0ade0d242ddfcfc955a0bdc7a83168cf2cce2c9b3543a93320e976c369e01ca7",
];

pub(crate) fn warm_test_image(binding: &SourceBinding) {
    let store = image_store(TEST_IMAGE_HASH, TEST_IMAGE_BLOCK_HASHES);
    binding
        .apply_batch(0, &event_batch(vec![KVEvent::BlockStored(store)]))
        .unwrap();
}

/// Independent vLLM hashes for tokens 0..128, with the image spanning 60..68.
pub(crate) fn image_store(hash: &str, blocks: [&str; 2]) -> BlockStored {
    let mut store = full_store(&(0..128).collect::<Vec<_>>(), 64, None);
    store.block_hashes = blocks
        .map(|hash| {
            ExternalBlockHash::Bytes(
                (0..hash.len())
                    .step_by(2)
                    .map(|i| u8::from_str_radix(&hash[i..i + 2], 16).unwrap())
                    .collect(),
            )
        })
        .into();
    store.extra_keys = Some(
        [60, -4]
            .map(|offset| {
                rmpv::Value::Array(vec![rmpv::Value::Array(vec![hash.into(), offset.into()])])
            })
            .into(),
    );
    store
}

pub(crate) fn stored_block(
    block_hashes: Vec<ExternalBlockHash>,
    token_ids: Vec<u32>,
    block_size: u32,
) -> BlockStored {
    BlockStored {
        block_hashes,
        parent_block_hash: None,
        token_ids,
        block_size,
        medium: Some("GPU".into()),
        extra_keys: None,
        lora_id: None,
        lora_name: None,
        group_idx: None,
        kv_cache_spec_kind: None,
        kv_cache_spec_sliding_window: None,
        locality: None,
        ownership: None,
        lookahead_token_ids: None,
    }
}

pub(crate) fn event_batch(events: Vec<KVEvent>) -> KVEventBatch {
    KVEventBatch {
        events,
        data_parallel_rank: Some(0),
    }
}

pub(crate) fn gpu_remove(group_idx: Option<u32>, block_hashes: Vec<ExternalBlockHash>) -> KVEvent {
    KVEvent::BlockRemoved(BlockRemoved {
        block_hashes,
        medium: Some("GPU".into()),
        group_idx,
        locality: None,
        ownership: None,
    })
}

pub(crate) fn event_payload(ts: f64, events: &[KVEvent], rank: Option<u32>) -> Vec<u8> {
    rmp_serde::to_vec_named(&(ts, events, rank)).unwrap()
}
