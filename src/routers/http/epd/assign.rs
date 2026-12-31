//! Which encoder encodes which media item. HTTP and gRPC EPD share it, so a
//! change to the rule reaches both transports.

use crate::protocols::media::MediaModality;
use std::collections::HashMap;
use std::sync::atomic::{AtomicUsize, Ordering};

/// Items one encoder call takes, as indices into the request's items.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct EncoderGroup {
    /// Index into the encoder URLs.
    pub(super) encoder: usize,
    pub(super) items: Vec<usize>,
}

/// How a request's items are spread over the encoders.
pub(super) trait EncoderPolicy: Send + Sync + std::fmt::Debug {
    /// One group per call; `items` gives each item's modality, in request
    /// order. `encoders` is at least one.
    fn assign(&self, items: &[MediaModality], encoders: usize) -> Vec<EncoderGroup>;
}

/// Per-item round-robin across requests. The images of one request that land
/// on the same encoder share a call, like the Python EPD proxy; audio and
/// video stay singleton.
#[derive(Debug, Default)]
pub(super) struct RoundRobin {
    next: AtomicUsize,
}

impl EncoderPolicy for RoundRobin {
    fn assign(&self, items: &[MediaModality], encoders: usize) -> Vec<EncoderGroup> {
        let start = self.next.fetch_add(items.len(), Ordering::Relaxed);
        round_robin_from(items, encoders, start)
    }
}

fn round_robin_from(items: &[MediaModality], encoders: usize, start: usize) -> Vec<EncoderGroup> {
    let mut groups: Vec<EncoderGroup> = Vec::new();
    let mut image_group_of: HashMap<usize, usize> = HashMap::new();
    for (index, modality) in items.iter().enumerate() {
        let encoder = start.wrapping_add(index) % encoders;
        if *modality == MediaModality::Image {
            if let Some(&group) = image_group_of.get(&encoder) {
                groups[group].items.push(index);
                continue;
            }
            image_group_of.insert(encoder, groups.len());
        }
        groups.push(EncoderGroup {
            encoder,
            items: vec![index],
        });
    }
    groups
}

#[cfg(all(test, feature = "cpu", feature = "ready"))]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    use super::*;
    use MediaModality::{Audio, Image, Video};

    fn groups(items: &[MediaModality], encoders: usize, start: usize) -> Vec<(usize, Vec<usize>)> {
        round_robin_from(items, encoders, start)
            .into_iter()
            .map(|group| (group.encoder, group.items))
            .collect()
    }

    #[test]
    fn images_batch_per_encoder_and_audio_video_stay_singleton() {
        let items = [Image, Image, Video, Image, Audio];
        assert_eq!(
            groups(&items, 2, 0),
            [(0, vec![0]), (1, vec![1, 3]), (0, vec![2]), (0, vec![4])]
        );
        assert_eq!(
            groups(&items, 1, 7),
            [(0, vec![0, 1, 3]), (0, vec![2]), (0, vec![4])]
        );
    }

    #[test]
    fn round_robin_continues_across_requests() {
        let policy = RoundRobin::default();
        let first = policy.assign(&[Image, Image], 3);
        let second = policy.assign(&[Audio], 3);
        assert_eq!(
            first.iter().map(|group| group.encoder).collect::<Vec<_>>(),
            [0, 1]
        );
        assert_eq!(second[0].encoder, 2);
    }
}
