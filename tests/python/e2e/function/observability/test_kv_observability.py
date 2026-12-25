"""Check exported KV decisions and prediction metrics with CPU mock workers."""

import math
from concurrent.futures import ThreadPoolExecutor

import pytest
import requests
from prometheus_client.parser import text_string_to_metric_families

from tests.python.e2e.helpers.kv_runtime import BLOCK_SIZE, Scenario, wait_for
from tests.python.helpers.mock_worker import kv_store


pytestmark = [pytest.mark.ready, pytest.mark.cpu]
OUTCOMES = "vllm_router_kv_route_outcomes_total"
PREDICTED = "vllm_router_kv_predicted_cached_tokens"
ACTUAL = "vllm_router_kv_actual_cached_tokens"
ERROR = "vllm_router_kv_cached_token_absolute_error"
EVENTS = "vllm_router_kv_events_total"
LOOKUPS = "vllm_router_kv_placement_lookups_total"
STATE = "vllm_router_kv_source_state"
AGE = "vllm_router_kv_source_last_event_age_seconds"


@pytest.fixture
def case(tmp_path):
    # A fresh Router and no background requests keep each sample attributable.
    scenario = Scenario(tmp_path)
    try:
        yield scenario
    finally:
        scenario.close()


@pytest.fixture
def collector():
    import grpc
    from opentelemetry.proto.collector.trace.v1 import (
        trace_service_pb2 as pb,
        trace_service_pb2_grpc as rpc,
    )

    spans = []

    class Collector(rpc.TraceServiceServicer):
        def Export(self, request, context):
            for resource in request.resource_spans:
                for scope in resource.scope_spans:
                    spans.extend(scope.spans)
            return pb.ExportTraceServiceResponse()

    with ThreadPoolExecutor(max_workers=1) as pool:
        server = grpc.server(pool)
        rpc.add_TraceServiceServicer_to_server(Collector(), server)
        port = server.add_insecure_port("127.0.0.1:0")
        server.start()
        try:
            yield (
                ["--enable-trace", "--otlp-traces-endpoint", f"127.0.0.1:{port}"],
                spans,
            )
        finally:
            server.stop(0).wait()


def attributes(span):
    return {
        item.key: getattr(item.value, item.value.WhichOneof("value"))
        for item in span.attributes
    }


def decisions(spans, stages):
    # One completion per collector. Dispatches and their parents may arrive
    # in separate OTLP batches.
    dispatches = {
        stage: "decode_dispatch" if stage == "decode" else "prefill_dispatch"
        for stage in stages
    }
    wait_for(
        lambda: (
            sum(s.name == "kv_route" for s in spans) >= len(stages)
            and set(dispatches.values()) <= {s.name for s in spans}
        ),
        f"decisions and dispatches for {stages}",
    )
    routes = [s for s in spans if s.name == "kv_route"]
    assert len(routes) == len(stages)
    assert len({s.trace_id for s in routes}) == 1
    observed = {}
    for route in routes:
        fields = attributes(route)
        stage = fields["stage"]
        observed[stage] = fields
        name = dispatches[stage]
        (dispatch,) = [s for s in spans if s.name == name]
        assert dispatch.trace_id == route.trace_id
        assert dispatch.parent_span_id == route.span_id
    assert observed.keys() == dispatches.keys()
    return observed


def list_workers(case):
    with requests.Session() as session:
        session.trust_env = False
        listing = session.get(f"{case.url}/list_workers", timeout=5)
        listing.raise_for_status()
        return listing.json()


@pytest.mark.parametrize(
    ("scenario", "outcome", "credit", "work"),
    [
        ("hit", "prefix_cost", 128, 1),
        ("miss", "no_reusable_prefix", 0, 129),
        ("gap", "placement_unavailable", "unavailable", 129),
        ("host", "prefix_cost", 64, 65),
    ],
)
def test_exported_decision_matches_dispatch(
    case, collector, scenario, outcome, credit, work
):
    args, spans = collector
    count = 2 if scenario == "hit" else 1
    case.start_workers(count=count)
    case.start_router(
        worker_indices=range(count), extra_args=[*args, "--kv-penalty-host", "0.5"]
    )
    prompt = case.new_prompt(129)
    if scenario == "hit":
        case.prime(0, prompt[:65])
        case.prime(1, prompt)
    elif scenario == "host":
        # A device store proves the inferred root on an unrelated prefix.
        case.prime(0, case.new_prompt())
        sequence = case.a.publish_worker_events(
            [kv_store(prompt[:128], BLOCK_SIZE, medium="host")]
        )
        case.wait_sequence(0, sequence)
    else:
        case.prime(0, case.new_prompt() if scenario == "miss" else prompt)
        if scenario == "gap":
            case.gap()

    # Static workers advertise acc-model as an alias but register under "unknown".
    # For this stable, healthy pool, selection (get_all) and /list_workers iterate
    # the same registry map. Its order can differ from --worker-urls.
    candidates = list_workers(case)["urls"]
    result = case.completion(prompt)
    assert result["worker"] == (1 if scenario == "hit" else 0)
    fields = decisions(spans, ["regular"])["regular"]
    assert fields["policy"] == "kv_aware"
    assert fields["target_index"] == candidates.index(
        case.gateways[result["worker"]].url
    )
    assert fields["outcome"] == outcome
    assert fields["credited_tokens"] == credit
    assert fields["new_prefill_tokens"] == work
    assert fields["overhead_micros"] >= 0
    assert fields["limiting_group"] == fields["source_state"] == "unavailable"
    if scenario == "gap":
        assert case.metric(PREDICTED + "_count") == 0
    elif scenario == "host":
        assert case.metric(PREDICTED + "_sum") == 128


def test_pd_dispatch_spans_belong_to_their_decisions(case, collector):
    args, spans = collector
    case.start_workers(count=3)
    case.start_router(worker_indices=(0, 1, 2), pd=True, extra_args=args)
    prompt = case.new_prompt()
    case.prime(1, prompt)
    result = case.completion(prompt)
    assert (result["worker"], result["decode_worker"]) == (1, 2)
    fields = decisions(spans, ["prefill", "decode"])
    assert fields["prefill"]["target_index"] == 1
    assert fields["decode"]["target_index"] == 0
    assert fields["decode"]["new_prefill_tokens"] == "unavailable"


@pytest.mark.parametrize(
    ("predicted", "actual", "direction", "stream"),
    [
        (128, 128, "exact", False),
        (128, 64, "overpredicted", False),
        (64, 128, "underpredicted", False),
        (0, 0, "exact", False),
        (128, 64, "overpredicted", True),
    ],
)
def test_prediction_pairs_one_http_attempt(case, predicted, actual, direction, stream):
    case.start_workers(count=1)
    case.start_router(worker_indices=(0,))
    prompt = case.new_prompt(129)
    # Change only the event sent to the index. The mock independently computes
    # response usage from the blocks in its own cache.
    if predicted:
        case.workers[0].transform_events = lambda _: [
            kv_store(prompt[:predicted], BLOCK_SIZE)
        ]
        case.prime(0, prompt[: actual + 1])
        case.workers[0].transform_events = None
    else:
        case.prime(0, case.new_prompt())
    result = case.completion(prompt, stream=stream)
    assert result["usage"]["prompt_tokens_details"]["cached_tokens"] == actual
    wait_for(
        lambda: (
            case.metric(OUTCOMES, status="observed", reason="none") == 1
            and all(
                case.metric(name + "_count") > 0 for name in (PREDICTED, ACTUAL, ERROR)
            )
        ),
        "paired HTTP usage and cached-token histograms",
    )
    assert case.metric(OUTCOMES) == 1
    for metric, expected in [(PREDICTED, predicted), (ACTUAL, actual)]:
        assert case.metric(metric + "_count") == 1
        assert case.metric(metric + "_sum") == expected
    assert case.metric(ERROR + "_count", direction=direction) == 1
    assert case.metric(ERROR + "_sum", direction=direction) == abs(predicted - actual)


@pytest.mark.parametrize("reason", ["missing_usage", "stream_error"])
def test_incomparable_usage_does_not_record_zero(case, reason):
    case.start_workers(count=1)
    case.start_router(worker_indices=(0,))
    prompt = case.new_prompt()
    case.prime(0, prompt)

    def change_response(response):
        if reason == "missing_usage":
            del response["usage"]["prompt_tokens_details"]
        else:
            response["choices"][0]["finish_reason"] = "abort"

    case.gateways[0].transform_response = change_response
    case.completion(prompt, stream=reason == "stream_error")
    wait_for(
        lambda: case.metric(OUTCOMES, status="unavailable", reason=reason) == 1, reason
    )
    assert case.metric(OUTCOMES) == 1
    for metric in (PREDICTED, ACTUAL, ERROR):
        assert case.metric(metric + "_count") == 0


@pytest.mark.parametrize("operation", ["removed", "cleared"])
def test_invalidation_changes_placement_and_index_metrics(case, operation):
    case.start_workers(count=1)
    case.start_router(worker_indices=(0,))
    prompt = case.new_prompt()
    case.prime(0, prompt)
    assert case.metric(EVENTS, event_type="stored", status="ok") == 1
    duration = "vllm_router_kv_index_request_duration_seconds_count"
    index = "vllm_router_kv_index_requests_total"
    case.completion(prompt)
    assert case.metric(LOOKUPS, result="hit") == 1
    assert case.metric(index, result="hit") == 1
    assert case.metric(duration) == 1

    before = case.metric(EVENTS, event_type=operation, status="ok")
    if operation == "cleared":
        sequence = case.clear_worker(0)
    else:
        worker = case.workers[0]
        with worker.lock:
            hashes = list(worker.cache)
            worker.cache.clear()
            sequence = case.a.publish_worker_events(
                [
                    dict(
                        type="BlockRemoved",
                        block_hashes=hashes,
                        medium="GPU",
                        group_idx=0,
                    )
                ]
            )
    case.wait_sequence(0, sequence)
    assert case.metric(EVENTS, event_type=operation, status="ok") == before + 1
    result = case.completion(prompt)
    assert result["usage"]["prompt_tokens_details"]["cached_tokens"] == 0
    assert case.metric(LOOKUPS, result="miss") == 1
    assert case.metric(index, result="miss") == 1
    assert case.metric(duration) == 2


def test_source_state_tracks_replay(case):
    def expect_state(state):
        wait_for(
            lambda: (
                case.metric(STATE, source="0", state=state) == 1
                and case.metric(STATE, source="0") == 1
            ),
            f"only {state} active on the single source",
        )

    case.start_workers(count=1)
    case.a.pause()
    case.start_router(worker_indices=(0,))
    expect_state("cold")
    case.a.resume()
    case.prime(0, case.new_prompt())
    expect_state("exact")
    case.gap()
    expect_state("degraded")
    case.a.resume()
    expect_state("exact")


@pytest.mark.timing_sensitive
def test_source_age_tracks_live_frames(case):
    case.start_workers(count=1)
    case.start_router(worker_indices=(0,))
    case.prime(0, case.new_prompt())
    wait_for(lambda: case.metric(AGE, source="0") >= 2, "quiet publisher")
    case.pause_a()  # Sends a live barrier after the next idle replay.
    wait_for(lambda: 0 < case.metric(AGE, source="0") < 2, "fresh live frame")


def test_replacing_publishers_reuses_source_and_worker_slots(case):
    case.start_workers(count=21)
    case.start_router(worker_indices=(0,))
    for index, gateway in enumerate(case.gateways):
        if index:
            case.register_worker(index - 1, add=False)
            wait_for(lambda: math.isnan(case.metric(AGE, source="0")), "retired source")
            assert case.metric(STATE) == 0
            case.register_worker(index)
            assert case.proxies[index].subscribed.wait(15)
        prompt = case.new_prompt()
        case.prime(index, prompt)
        assert case.completion(prompt)["worker"] == index
        assert list_workers(case)["worker_load_slots"] == {gateway.url: 0}
        assert math.isfinite(case.metric(AGE, source="0"))
    assert case.metric(
        "vllm_router_policy_decisions_total", worker="0", policy="kv_aware"
    ) == len(case.gateways)
    with requests.Session() as session:
        session.trust_env = False
        scrape = session.get(case.metrics_url, timeout=5)
        scrape.raise_for_status()
    for label in ("source", "worker"):
        assert {
            sample.labels[label]
            for family in text_string_to_metric_families(scrape.text)
            for sample in family.samples
            if label in sample.labels
        } == {"0"}


def test_custom_paths_share_one_metric_route(case):
    case.start_workers(count=1)
    case.start_router(worker_indices=(0,))
    requests_total = "vllm_router_requests_total"
    before = case.metric(requests_total, route="unmatched")
    with requests.Session() as session:
        session.trust_env = False
        for i in range(100):
            response = session.get(
                f"{case.url}/server_info/custom-probe/{i}",
                headers={"x-request-id": f"probe-id-{i}"},
                timeout=5,
            )
            response.raise_for_status()
            assert (
                response.json()["vllm_config"]["instance_id"]
                == case.workers[0].instance_id
            )
        scrape = session.get(case.metrics_url, timeout=5)
        scrape.raise_for_status()
    assert case.metric(requests_total, route="unmatched") == before + 100
    for value in ("/custom-probe/", "probe-id-", case.gateways[0].url):
        assert value not in scrape.text
