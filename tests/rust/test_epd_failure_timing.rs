#![cfg(all(feature = "cpu", feature = "ready"))]

//! E/P/D failure, cancellation and cleanup ownership: timing tests.

#[path = "common/epd/rig.rs"]
mod epd;

use axum::http::StatusCode;
use epd::*;
use serde_json::Value;

/// The EC consumer sends 2xx headers, then its body stalls or is invalid.
mod consumer_2xx_with_stalled_or_invalid_body {
    use super::*;
    use axum::response::Response;
    use tokio::task::JoinHandle;

    /// Sends a request with P in `mode`. Returns while P's body stalls: P has
    /// sent its headers and first part, the client waits, and the armed guard
    /// sends nothing.
    async fn p_body_stalled(path: Path, mode: Mode) -> (Rig, JoinHandle<Response>) {
        let mut rig = Rig::new(path).await;
        rig.consumer.set_mode(mode);
        let mut client = rig.send(two_images());
        rig.consumer.wait_stalls(1).await;
        expect_waiting(&mut client).await;
        rig.expect_no_cancel().await;
        (rig, client)
    }

    /// E+PD hands off at PD's 2xx headers, so a stalled or invalid body comes
    /// after the handoff.
    #[tokio::test]
    async fn regular_e_pd() {
        // The body completes, but it is not JSON.
        {
            let mut rig = Rig::new(Path::CombinedPd).await;
            rig.consumer.set_mode(Mode::StallBodyInvalidJson);
            let response = answer(rig.send(two_images())).await;
            assert_eq!(
                response.status(),
                StatusCode::OK,
                "[client] the 2xx headers come through at once"
            );
            let mut body = response.into_body().into_data_stream();
            let first = next_chunk(&mut body).await;
            assert_eq!(first, "{", "[client] first part");
            // Disarmed at the headers: nothing to cancel while the body stalls.
            rig.expect_no_cancel().await;
            rig.consumer.release();
            let (rest, broken) = rest_of_body(body).await;
            assert!(!broken, "[client] the body ends normally");
            assert_eq!(
                format!("{first}{rest}"),
                INVALID_JSON_BODY,
                "[client] the invalid body comes through as it is"
            );
            rig.expect_no_cancel().await;
        }
        // The client goes away while the body stalls.
        {
            let mut rig = Rig::new(Path::CombinedPd).await;
            rig.consumer.set_mode(Mode::StallBody);
            let response = answer(rig.send(two_images())).await;
            let mut body = response.into_body().into_data_stream();
            next_chunk(&mut body).await;
            drop(body); // [local drop]: the response body
            rig.consumer.expect_aborted().await;
            rig.expect_no_cancel().await;
        }
    }

    /// Sequential E/P/D reads P's whole body, parses it and checks for KV
    /// parameters before it disarms. Each failure drops an armed guard, and D
    /// is never called.
    #[tokio::test]
    async fn sequential_e_p_d() {
        const PROTOCOL: &str = "Upstream prefill response did not satisfy the required protocol.";
        const TRANSPORT: &str = "Unable to communicate with the upstream prefill service.";
        for (mode, status, error) in [
            (
                Mode::StallBodyInvalidJson,
                StatusCode::INTERNAL_SERVER_ERROR,
                PROTOCOL,
            ),
            (
                Mode::StallBodyWithoutKv,
                StatusCode::INTERNAL_SERVER_ERROR,
                PROTOCOL,
            ),
            (Mode::BreakBody, StatusCode::BAD_GATEWAY, TRANSPORT),
        ] {
            let (mut rig, client) = p_body_stalled(Path::SplitPdSequential, mode).await;
            // While P's body stalls, D waits.
            rig.decode.expect_no_request();
            rig.consumer.release();
            let response = answer(client).await;
            assert_eq!(response.status(), status, "[client] {mode:?}");
            let text = text(response).await;
            assert!(text.contains(error), "[client] {text}");
            rig.expect_cancel().await;
            rig.decode.expect_no_request();
        }
        // The client goes away while P's body stalls.
        let mut rig = Rig::new(Path::SplitPdSequential).await;
        rig.consumer.set_mode(Mode::StallBody);
        let mut client = rig.send(two_images());
        rig.consumer.wait_stalls(1).await;
        expect_waiting(&mut client).await;
        disconnect(client).await;
        rig.consumer.expect_aborted().await;
        rig.expect_cancel().await;
        rig.decode.expect_no_request();
    }

    /// The concurrent path joins P's whole body with D's headers, parses P's
    /// body with `.ok()` and disarms even when that gives nothing. It has no
    /// KV check, and D is already running. A read error in P's body returns
    /// before the disarm, so the guard cancels and D's reply is dropped.
    #[tokio::test]
    async fn concurrent_nixl() {
        for mode in [Mode::StallBodyInvalidJson, Mode::StallBodyWithoutKv] {
            let (mut rig, client) = p_body_stalled(Path::SplitPdConcurrent, mode).await;
            // [dispatch] D got its request at the same time as P, and answered.
            rig.decode.expect_completed().await;
            rig.consumer.release();
            let response = answer(client).await;
            assert_eq!(
                response.status(),
                StatusCode::OK,
                "[client] D's reply, with P in {mode:?}"
            );
            let reply: Value = serde_json::from_str(&text(response).await).unwrap();
            assert_eq!(
                reply["choices"][0]["message"]["content"], "A",
                "[client] D's reply"
            );
            rig.expect_no_cancel().await;
        }
        // P's body ends with an error instead of the rest.
        {
            let (mut rig, client) = p_body_stalled(Path::SplitPdConcurrent, Mode::BreakBody).await;
            // [dispatch] D got its request at the same time as P, and answered.
            rig.decode.expect_completed().await;
            rig.consumer.release();
            let response = answer(client).await;
            assert_eq!(
                response.status(),
                StatusCode::BAD_GATEWAY,
                "[client] P's read error, although D answered"
            );
            let text = text(response).await;
            assert!(
                text.contains("Unable to communicate with the upstream prefill service."),
                "[client] {text}"
            );
            rig.expect_cancel().await;
        }
        // The client goes away while P's body stalls. D has sent its headers
        // and holds its body.
        let mut rig = Rig::new(Path::SplitPdConcurrent).await;
        rig.consumer.set_mode(Mode::StallBody);
        rig.decode.set_mode(Mode::StallBody);
        let mut client = rig.send(two_images());
        rig.consumer.wait_stalls(1).await;
        rig.decode.wait_stalls(1).await;
        expect_waiting(&mut client).await;
        disconnect(client).await;
        rig.consumer.expect_aborted().await;
        // D's cleanup is a separate observation: its connection closes too.
        rig.decode.expect_aborted().await;
        rig.expect_cancel().await;
    }
}

/// D disconnects, before its first byte or in the middle of an SSE
/// stream. On E+PD, PD has both roles.
mod decode_disconnect {
    use super::*;

    fn raw_last_stage() -> Options {
        Options {
            raw_last_stage: true,
        }
    }

    /// D sends its headers and one SSE event, then its stream breaks. This is
    /// after the handoff on every path, so the router sends no cancel.
    /// Whether the consumer frees its EC buffer (GPU completion) is not
    /// visible here.
    async fn decode_breaks_mid_sse(path: Path) {
        let mut rig = Rig::new(path).await;
        let decode = if path == Path::CombinedPd {
            &rig.consumer
        } else {
            &rig.decode
        };
        decode.set_mode(Mode::BreakBody);
        let response = answer(rig.send(two_images_stream())).await;
        assert_eq!(response.status(), StatusCode::OK, "[client]");
        let mut body = response.into_body().into_data_stream();
        let first = first_event(&mut body).await;
        assert_eq!(first, SSE_FIRST_EVENT, "[client] first event");
        decode.release();
        let (rest, broken) = rest_of_body(body).await;
        assert!(broken, "[client] the stream ends with an error");
        assert_eq!(rest, "", "[client] nothing after the first event");
        rig.expect_no_cancel().await;
    }

    #[tokio::test]
    async fn regular_e_pd() {
        // Before the first byte: a transport error comes before the handoff,
        // so the armed guard cancels.
        {
            let mut rig = Rig::with(Path::CombinedPd, raw_last_stage()).await;
            rig.consumer.set_mode(Mode::HangUp);
            let client = rig.send(two_images_stream());
            rig.consumer.wait_requests(1).await;
            rig.consumer.release();
            rig.consumer.expect_completed().await;
            let response = answer(client).await;
            assert_eq!(
                response.status(),
                StatusCode::BAD_GATEWAY,
                "[client] transport error"
            );
            let text = text(response).await;
            assert!(text.contains("Backend request failed"), "[client] {text}");
            rig.expect_cancel().await;
        }
        decode_breaks_mid_sse(Path::CombinedPd).await;
    }

    #[tokio::test]
    async fn sequential_e_p_d() {
        // Before the first byte.
        {
            let mut rig = Rig::with(Path::SplitPdSequential, raw_last_stage()).await;
            rig.decode.set_mode(Mode::HangUp);
            let client = rig.send(two_images_stream());
            rig.decode.wait_requests(1).await;
            rig.consumer.expect_completed().await;
            rig.decode.release();
            rig.decode.expect_completed().await;
            let response = answer(client).await;
            assert_eq!(
                response.status(),
                StatusCode::BAD_GATEWAY,
                "[client] transport error"
            );
            let text = text(response).await;
            assert!(
                text.contains("Unable to communicate with the upstream decode service."),
                "[client] {text}"
            );
            // P has used the embeddings, and the guard was disarmed before D
            // was sent: no EC cancel. What happens to P's KV is a separate
            // question.
            rig.expect_no_cancel().await;
        }
        decode_breaks_mid_sse(Path::SplitPdSequential).await;
    }

    #[tokio::test]
    async fn moriio_write_keeps_ec_guard_with_draining_prefill() {
        for mode in [Mode::StallBody, Mode::BreakBody] {
            let mut rig = Rig::with(Path::MoriioWrite, raw_last_stage()).await;
            rig.consumer.set_mode(mode);
            rig.decode.set_mode(Mode::HangUp);
            let client = rig.send(two_images_stream());
            rig.consumer.wait_stalls(1).await;
            rig.decode.wait_requests(1).await;
            rig.decode.release();
            let response = answer(client).await;
            assert_eq!(response.status(), StatusCode::BAD_GATEWAY);
            assert!(text(response)
                .await
                .contains("Unable to communicate with the upstream decode service."));
            rig.consumer.expect_open(1);
            rig.expect_no_cancel().await;
            rig.consumer.release();
            rig.consumer.expect_completed().await;
            if mode == Mode::BreakBody {
                rig.expect_cancel().await;
            } else {
                rig.expect_no_cancel().await;
            }
        }
    }

    #[tokio::test]
    async fn concurrent_nixl() {
        // Before the first byte, while P is still working.
        {
            let mut rig = Rig::with(Path::SplitPdConcurrent, raw_last_stage()).await;
            rig.consumer.set_mode(Mode::HoldThenReply);
            rig.decode.set_mode(Mode::HangUp);
            let mut client = rig.send(two_images_stream());
            rig.consumer.wait_requests(1).await;
            rig.decode.wait_requests(1).await;
            rig.decode.release();
            rig.decode.expect_completed().await;
            expect_waiting(&mut client).await;
            rig.consumer.expect_open(1);
            rig.expect_no_cancel().await;
            rig.consumer.release();
            let response = answer(client).await;
            assert_eq!(
                response.status(),
                StatusCode::BAD_GATEWAY,
                "[client] transport error"
            );
            let text = text(response).await;
            assert!(
                text.contains("Unable to communicate with the upstream decode service."),
                "[client] {text}"
            );
            // P answered 2xx, so the guard was disarmed after the join.
            rig.expect_no_cancel().await;
        }
        decode_breaks_mid_sse(Path::SplitPdConcurrent).await;
    }
}

/// The client goes away just before or just after a handoff event.
/// Gates put the drop on one side of the event, so the result does not depend
/// on which one runs first.
mod client_drop_races_the_handoff {
    use super::*;

    #[tokio::test]
    async fn regular_e_pd() {
        // Just before: PD has the request, but has not sent its headers.
        {
            let mut rig = Rig::new(Path::CombinedPd).await;
            rig.consumer.set_mode(Mode::HoldThenReply);
            let mut client = rig.send(two_images());
            rig.consumer.wait_requests(1).await;
            expect_waiting(&mut client).await;
            disconnect(client).await;
            rig.consumer.expect_aborted().await;
            rig.expect_cancel().await;
        }
        // Just after: PD sent its 2xx headers and streams.
        {
            let mut rig = Rig::new(Path::CombinedPd).await;
            rig.consumer.set_mode(Mode::StallBody);
            let response = answer(rig.send(two_images_stream())).await;
            assert_eq!(response.status(), StatusCode::OK, "[client]");
            let mut body = response.into_body().into_data_stream();
            next_chunk(&mut body).await;
            drop(body); // [local drop]: the response body
            rig.consumer.expect_aborted().await;
            rig.expect_no_cancel().await;
        }
    }

    #[tokio::test]
    async fn sequential_e_p_d() {
        // Just before: P has the request.
        {
            let mut rig = Rig::new(Path::SplitPdSequential).await;
            rig.consumer.set_mode(Mode::HoldThenReply);
            let mut client = rig.send(two_images());
            rig.consumer.wait_requests(1).await;
            expect_waiting(&mut client).await;
            disconnect(client).await;
            rig.consumer.expect_aborted().await;
            rig.expect_cancel().await;
            rig.decode.expect_no_request();
        }
        // Just after: P is done, and D has the request.
        {
            let mut rig = Rig::new(Path::SplitPdSequential).await;
            rig.decode.set_mode(Mode::HoldThenReply);
            let mut client = rig.send(two_images());
            rig.decode.wait_requests(1).await;
            rig.consumer.expect_completed().await;
            expect_waiting(&mut client).await;
            disconnect(client).await;
            rig.decode.expect_aborted().await;
            rig.expect_no_cancel().await;
        }
    }

    #[tokio::test]
    async fn concurrent_nixl() {
        // Just before: P and D both have the request.
        {
            let mut rig = Rig::new(Path::SplitPdConcurrent).await;
            rig.consumer.set_mode(Mode::HoldThenReply);
            rig.decode.set_mode(Mode::HoldThenReply);
            let mut client = rig.send(two_images());
            rig.consumer.wait_requests(1).await;
            // [dispatch] D gets its request while P holds: the concurrent path.
            rig.decode.wait_requests(1).await;
            expect_waiting(&mut client).await;
            disconnect(client).await;
            rig.consumer.expect_aborted().await;
            rig.decode.expect_aborted().await;
            rig.expect_cancel().await;
        }
        // P has sent its whole 2xx reply; D has not sent its headers.
        {
            let mut rig = Rig::new(Path::SplitPdConcurrent).await;
            rig.decode.set_mode(Mode::HoldThenReply);
            let mut client = rig.send(two_images());
            rig.consumer.expect_completed().await;
            rig.decode.wait_requests(1).await;
            expect_waiting(&mut client).await;
            disconnect(client).await;
            rig.decode.expect_aborted().await;
            rig.expect_cancel().await;
        }
        // Just after: D sent its headers and streams.
        {
            let mut rig = Rig::new(Path::SplitPdConcurrent).await;
            rig.decode.set_mode(Mode::StallBody);
            let response = answer(rig.send(two_images_stream())).await;
            assert_eq!(response.status(), StatusCode::OK, "[client]");
            let mut body = response.into_body().into_data_stream();
            next_chunk(&mut body).await;
            drop(body); // [local drop]: the response body
            rig.decode.expect_aborted().await;
            rig.expect_no_cancel().await;
        }
    }
}

/// An early encoder failure while a sibling encoder is still blocked.
mod early_encoder_failure_with_blocked_sibling {
    use super::*;

    /// The error status that the failing encoder sends. The router does not make
    /// this status itself, so a client that gets it has the encoder's status.
    const ERROR_STATUS: StatusCode = StatusCode::INSUFFICIENT_STORAGE;

    /// E0 fails while E1 is blocked. Both encoders hold at a gate until both
    /// have the request, so the failure comes after E1 has its request. The
    /// failure ends the request: the router closes E1's connection, and the
    /// armed guard cancels both transfers.
    async fn failure_ends_the_request(path: Path) {
        let mut rig = Rig::new(path).await;
        rig.e0.set_mode(Mode::HoldThenFailWithStatus(ERROR_STATUS));
        rig.e1.set_mode(Mode::HoldThenReply);
        let mut client = rig.send(two_images());
        rig.e0.wait_requests(1).await;
        rig.e1.wait_requests(1).await;
        expect_waiting(&mut client).await;
        rig.expect_no_cancel().await;
        rig.e1.expect_open(1);
        rig.e0.release();
        let response = answer(client).await;
        assert_eq!(response.status(), ERROR_STATUS, "[client] E0's error");
        rig.e1.expect_aborted().await;
        rig.expect_cancel().await;
        rig.consumer.expect_no_request();
        rig.decode.expect_no_request();
    }

    #[tokio::test]
    async fn regular_e_pd() {
        failure_ends_the_request(Path::CombinedPd).await;
    }

    #[tokio::test]
    async fn sequential_e_p_d() {
        failure_ends_the_request(Path::SplitPdSequential).await;
    }

    #[tokio::test]
    async fn concurrent_nixl() {
        failure_ends_the_request(Path::SplitPdConcurrent).await;
    }

    /// The first error in time ends the request, not the first in batch
    /// order: E1 fails while E0 (batch 0) still holds, and the router does
    /// not wait for E0.
    async fn first_error_in_time_wins(path: Path) {
        let mut rig = Rig::new(path).await;
        rig.e0.set_mode(Mode::HoldThenReply);
        rig.e1.set_mode(Mode::HoldThenFailWithStatus(ERROR_STATUS));
        let client = rig.send(two_images());
        rig.e0.wait_requests(1).await;
        rig.e1.wait_requests(1).await;
        rig.e1.release();
        let response = answer(client).await;
        assert_eq!(
            response.status(),
            ERROR_STATUS,
            "[client] E1's error, while E0 still holds"
        );
        rig.e0.expect_aborted().await;
        rig.expect_cancel().await;
        rig.consumer.expect_no_request();
        rig.decode.expect_no_request();
    }

    #[tokio::test]
    async fn first_error_in_time_wins_regular_e_pd() {
        first_error_in_time_wins(Path::CombinedPd).await;
    }

    #[tokio::test]
    async fn first_error_in_time_wins_sequential_e_p_d() {
        first_error_in_time_wins(Path::SplitPdSequential).await;
    }

    #[tokio::test]
    async fn first_error_in_time_wins_concurrent_nixl() {
        first_error_in_time_wins(Path::SplitPdConcurrent).await;
    }
}
