#![cfg(all(feature = "cpu", feature = "ready"))]

use super::{pressure_candidates, DecodeFitRequest};
use crate::config::StagePressureConfig;
use crate::engine_pressure::{
    EngineSample, InvalidReason, PressureSample, SchedulerQueue, StageSnapshot,
};
use std::time::{Duration, Instant};

fn sample(
    worker_index: usize,
    queue: Result<SchedulerQueue, InvalidReason>,
    usage: f64,
) -> PressureSample {
    let now = Instant::now();
    sample_at(worker_index, queue, usage, now)
}

fn sample_at(
    worker_index: usize,
    queue: Result<SchedulerQueue, InvalidReason>,
    usage: f64,
    started_at: Instant,
) -> PressureSample {
    PressureSample {
        worker_index,
        observation: EngineSample {
            queue,
            usage,
            scrape_started_at: started_at,
            scrape_completed_at: started_at,
            source_sample_time: None,
            binding_generation: 1,
            layout_fingerprint: "layout".into(),
        },
    }
}

fn queue(
    running: u64,
    waiting: u64,
    capacity_waiting: u64,
) -> Result<SchedulerQueue, InvalidReason> {
    Ok(SchedulerQueue {
        running,
        waiting,
        capacity_waiting,
    })
}

#[test]
fn idle_peer_requires_scrape_after_cancelled_decode_dispatch() {
    let config = StagePressureConfig {
        queue_routing: true,
        ..Default::default()
    };
    let dispatched = Instant::now();
    let snapshot = StageSnapshot {
        samples: vec![
            sample(4, queue(3, 1, 1), 0.9),
            sample_at(
                8,
                queue(0, 0, 0),
                0.1,
                dispatched - Duration::from_millis(1),
            ),
        ],
    };
    let request = DecodeFitRequest {
        prompt_tokens: Some(1280),
        single_sequence: true,
    };
    let state = |i| Some((0, (i == 1).then_some(dispatched)));
    assert_eq!(
        pressure_candidates(&config, &snapshot, 0, &[0, 1], request, state),
        Err("no_idle_peer")
    );
    let fresh = StageSnapshot {
        samples: vec![
            sample(4, queue(3, 1, 1), 0.9),
            sample_at(
                8,
                queue(0, 0, 0),
                0.1,
                dispatched + Duration::from_millis(1),
            ),
        ],
    };
    assert_eq!(
        pressure_candidates(&config, &fresh, 0, &[0, 1], request, state),
        Ok(vec![1])
    );
}

#[test]
fn require_capacity_wait_and_idle_engine_and_local_ledger() {
    let config = StagePressureConfig {
        queue_routing: true,
        ..Default::default()
    };
    for (original, peer, booked, expected) in [
        (queue(3, 2, 0), queue(0, 0, 0), 0, Err("no_capacity_wait")),
        (queue(3, 2, 1), queue(0, 0, 0), 0, Ok(vec![1])),
        (queue(3, 2, 1), queue(1, 0, 0), 0, Err("no_idle_peer")),
        (queue(3, 2, 1), queue(0, 1, 0), 0, Err("no_idle_peer")),
        (queue(3, 2, 1), queue(0, 0, 0), 1, Err("no_idle_peer")),
        (
            queue(3, 2, 1),
            Err(InvalidReason::MissingSeries),
            0,
            Err("missing_series"),
        ),
    ] {
        // Original IDs 4 and 8 deliberately differ from projection indices.
        let snapshot = StageSnapshot {
            samples: vec![sample(4, original, 0.25), sample(8, peer, 0.96)],
        };
        assert_eq!(
            pressure_candidates(
                &config,
                &snapshot,
                0,
                &[0, 1],
                DecodeFitRequest {
                    prompt_tokens: None,
                    single_sequence: true,
                },
                |i| Some((if i == 0 { 1 } else { booked }, None))
            ),
            expected
        );
    }
}

#[test]
fn request_sized_decode_fit_guards() {
    let config: StagePressureConfig = serde_json::from_value(serde_json::json!({
        "queue_routing": true,
        "decode_fit": {"usable_blocks": 35, "block_size": 128, "max_sequences": 32}
    }))
    .unwrap();
    // The first capacity waiter has not appeared in the scrape yet.
    for (running, expected) in [
        (31, Err("original_fits")),
        (32, Ok(vec![1])),
        (33, Ok(vec![1])),
    ] {
        let snapshot = StageSnapshot {
            samples: vec![
                sample(4, queue(running, 0, 0), 0.2),
                sample(8, queue(0, 0, 0), 0.2),
            ],
        };
        assert_eq!(
            pressure_candidates(
                &config,
                &snapshot,
                0,
                &[0, 1],
                DecodeFitRequest {
                    prompt_tokens: Some(1280),
                    single_sequence: true,
                },
                |_| Some((0, None))
            ),
            expected
        );
    }
    let snapshot = StageSnapshot {
        samples: vec![
            sample(4, queue(31, 0, 0), 0.2),
            sample(8, queue(0, 0, 0), 0.2),
        ],
    };
    assert_eq!(
        pressure_candidates(
            &config,
            &snapshot,
            0,
            &[0, 1],
            DecodeFitRequest {
                prompt_tokens: Some(1280),
                single_sequence: true,
            },
            |i| Some((if i == 0 { 32 } else { 0 }, None)),
        ),
        Ok(vec![1]),
        "31 sampled plus one local reservation already consumes 32 sequence slots"
    );
    assert_eq!(
        pressure_candidates(
            &config,
            &snapshot,
            0,
            &[0, 1],
            DecodeFitRequest {
                prompt_tokens: Some(1280),
                single_sequence: false,
            },
            |i| Some((if i == 0 { 31 } else { 0 }, None)),
        ),
        Err("unsupported_sequence_count"),
        "the one-sequence estimate must not admit n>1 or best_of>1 requests"
    );
    for (length, original, peer, running, waiting, booked, expected) in [
        (Some(1280), 35, 7, 3, 0, 3, Ok(vec![1])),
        (Some(1280), 24, 7, 3, 0, 3, Err("original_fits")),
        (Some(1280), 25, 24, 3, 0, 3, Ok(vec![1])),
        (Some(1280), 25, 25, 3, 0, 3, Err("no_fitting_peer")),
        (Some(1280), 35, 7, 3, 1, 3, Err("no_fitting_peer")),
        (Some(1280), 35, 7, 3, 0, 4, Err("no_fitting_peer")),
        (Some(1280), 35, 7, 32, 0, 32, Err("no_fitting_peer")),
        (None, 35, 7, 3, 0, 3, Err("unknown_prompt_size")),
    ] {
        let snapshot = StageSnapshot {
            samples: vec![
                sample(4, queue(3, 0, 0), f64::from(original) / 35.0),
                sample(8, queue(running, waiting, 0), f64::from(peer) / 35.0),
            ],
        };
        assert_eq!(
            pressure_candidates(
                &config,
                &snapshot,
                0,
                &[0, 1],
                DecodeFitRequest {
                    prompt_tokens: length,
                    single_sequence: true,
                },
                |_| Some((booked, None))
            ),
            expected
        );
    }

    let dispatch_at = Instant::now() - Duration::from_millis(1);
    let stale_peer = StageSnapshot {
        samples: vec![
            sample(4, queue(32, 0, 0), 0.95),
            sample_at(
                8,
                queue(1, 0, 0),
                0.2,
                dispatch_at - Duration::from_millis(1),
            ),
        ],
    };
    let local_state = |i| Some((if i == 0 { 32 } else { 1 }, (i == 1).then_some(dispatch_at)));
    assert_eq!(
        pressure_candidates(
            &config,
            &stale_peer,
            0,
            &[0, 1],
            DecodeFitRequest {
                prompt_tokens: Some(1280),
                single_sequence: true,
            },
            local_state,
        ),
        Err("no_fitting_peer"),
        "a 1->0->1 replacement keeps the count but invalidates the old capacity sample"
    );
    let fresh_peer = StageSnapshot {
        samples: vec![
            sample(4, queue(32, 0, 0), 0.95),
            sample_at(8, queue(1, 0, 0), 0.2, Instant::now()),
        ],
    };
    assert_eq!(
        pressure_candidates(
            &config,
            &fresh_peer,
            0,
            &[0, 1],
            DecodeFitRequest {
                prompt_tokens: Some(1280),
                single_sequence: true,
            },
            local_state,
        ),
        Ok(vec![1]),
        "a scrape started after the replacement dispatch restores the peer candidate"
    );
}
