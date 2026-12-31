"""
Unit tests for argument parsing functionality in vllm_router.

These tests focus on testing the argument parsing logic in isolation,
without starting actual router instances.
"""

import argparse
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from vllm_router.launch_router import RouterArgs, parse_router_args
from vllm_router.router import Router, policy_from_str

pytestmark = [pytest.mark.ready, pytest.mark.cpu]


class TestListenBacklogArg:
    def test_default_keeps_existing_backlog(self):
        assert RouterArgs().listen_backlog == 128
        assert parse_router_args([]).listen_backlog == 128

    @pytest.mark.parametrize("use_prefix", [False, True])
    def test_cli_option(self, use_prefix):
        flag = "--router-listen-backlog" if use_prefix else "--listen-backlog"
        parser = argparse.ArgumentParser()
        RouterArgs.add_cli_args(parser, use_router_prefix=use_prefix)
        namespace = parser.parse_args([flag, "4096"])
        router_args = RouterArgs.from_cli_args(namespace, use_router_prefix=use_prefix)
        assert router_args.listen_backlog == 4096

    def test_is_appended_after_existing_fields_so_positional_callers_keep_their_slots(
        self,
    ):
        """Existing positional RouterArgs(...) calls must not bind to listen_backlog.

        RouterArgs is a dataclass, so a field inserted in the middle shifts every
        later positional slot. Anchor on fields that existed before listen_backlog,
        so appending newer fields after it later does not break this test.
        """
        import dataclasses

        names = [field.name for field in dataclasses.fields(RouterArgs)]
        backlog = names.index("listen_backlog")
        assert backlog > names.index("max_concurrent_requests")
        assert backlog > names.index("prefix_preparation_timeout_ms")
        assert (
            names.index("epd_config")
            > names.index("kv_aware_completion_history")
            > names.index("allow_plaintext_grpc_worker_auth")
            > names.index("worker_metric_label")
            > names.index("pd_bypass_p_busy_ratio")
            > names.index("pd_bypass_policy")
            > names.index("pd_bypass_d_max_ratio")
            > names.index("pd_bypass_d_max_tokens")
            > names.index("worker_canary_interval_secs")
            > names.index("sse_forward_stall_timeout_secs")
            > names.index("mooncake_store_events")
            > backlog
        )

    @pytest.mark.parametrize("value", [0, -1, 2**31])
    def test_rejects_out_of_range_backlog(self, value):
        with pytest.raises(ValueError, match="listen_backlog"):
            RouterArgs(listen_backlog=value)._validate_router_args()


def test_worker_metric_label():
    assert parse_router_args([]).worker_metric_label == "slot"
    assert (
        parse_router_args(["--worker-metric-label", "url"]).worker_metric_label == "url"
    )
    with pytest.raises(SystemExit):
        parse_router_args(["--worker-metric-label", "unknown"])


def test_worker_metric_label_for_direct_callers():
    for label in ("slot", "url"):
        RouterArgs(worker_metric_label=label)._validate_router_args()
    with pytest.raises(ValueError, match="worker_metric_label"):
        RouterArgs(worker_metric_label="unknown")._validate_router_args()


class TestKvLauncherArgs:
    @pytest.mark.parametrize(
        "strict,history", [(False, False), (True, False), (False, True), (True, True)]
    )
    def test_strict_and_history_construct_native_router(self, strict, history):
        from vllm_router_rs import Router as NativeRouter

        flags = ["--policy", "kv_aware"]
        if strict:
            flags.append("--kv-event-strict-recovery")
        if history:
            flags.append("--kv-aware-completion-history")
        args = parse_router_args(flags)
        assert args.kv_event_strict_recovery is strict
        assert args.kv_aware_completion_history is history
        assert isinstance(Router.from_args(args)._router, NativeRouter)

    def test_mooncake_store_events_reaches_native_config(self):
        # A subprocess times out if losing the option lets the server start.
        result = subprocess.run(
            [
                sys.executable,
                "-c",
                "from vllm_router.launch_router import parse_router_args\n"
                "from vllm_router.router import Router\n"
                "args = parse_router_args(['--mooncake-store-events', 'invalid-endpoint'])\n"
                "Router.from_args(args).start()",
            ],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        assert result.returncode != 0
        assert "ValueError: Configuration validation failed" in result.stderr
        assert "--mooncake-store-events" in result.stderr

    def test_defaults(self):
        args = parse_router_args([])
        assert args.kv_aware_session_affinity_ttl_secs is None
        assert args.kv_aware_completion_history is False
        assert args.pd_kv_events == []
        assert args.pd_bypass_policy is None
        assert args.pd_bypass_d_max_tokens == 2048
        assert args.pd_bypass_d_max_ratio == 0.7
        args.pd_kv_events.append("http://p:8000=tcp://p:5557")
        assert RouterArgs().pd_kv_events == []

    @pytest.mark.parametrize("use_prefix", [False, True])
    def test_cli_options(self, use_prefix):
        sources = [
            "http://p:8000=tcp://p:5557,tcp://p:5559",
            "http://p2:8000=tcp://p2:5557",
        ]
        prefix = "router-" if use_prefix else ""
        parser = argparse.ArgumentParser()
        RouterArgs.add_cli_args(parser, use_router_prefix=use_prefix)
        namespace = parser.parse_args(
            [
                f"--{prefix}policy",
                "kv_aware",
                f"--{prefix}kv-aware-session-affinity-ttl-secs",
                "1800",
                f"--{prefix}kv-aware-completion-history",
                f"--{prefix}pd-kv-events",
                sources[0],
                f"--{prefix}pd-kv-events",
                sources[1],
                f"--{prefix}pd-bypass-policy=busy_prefill",
                f"--{prefix}pd-bypass-p-busy-ratio=0.8",
            ]
        )
        args = RouterArgs.from_cli_args(namespace, use_router_prefix=use_prefix)
        assert args.kv_aware_session_affinity_ttl_secs == 1800
        assert args.kv_aware_completion_history is True
        assert args.pd_kv_events == sources
        assert args.pd_bypass_policy == "busy_prefill"
        assert args.pd_bypass_p_busy_ratio == 0.8

    def test_native_constructor_forwarding(self):
        sources = ["http://p:8000=tcp://p:5557,tcp://p:5559"]
        args = RouterArgs(
            policy="kv_aware",
            vllm_pd_disaggregation=True,
            prefill_urls=[("http://p:8000", None)],
            decode_urls=["http://d:8000"],
            kv_aware_session_affinity_ttl_secs=1800,
            pd_kv_events=sources,
            pd_bypass_policy="short_suffix_or_busy_prefill",
            pd_bypass_p_busy_ratio=0.8,
            pd_bypass_d_max_tokens=512,
            pd_bypass_d_max_ratio=0.25,
        )
        with patch("vllm_router.router._Router") as native_router:
            router = Router.from_args(args)
        native_router.assert_called_once()
        kwargs = native_router.call_args.kwargs
        assert kwargs["kv_aware_session_affinity_ttl_secs"] == 1800
        assert kwargs["pd_kv_events"] == sources
        assert kwargs["pd_bypass_policy"] == "short_suffix_or_busy_prefill"
        assert kwargs["pd_bypass_p_busy_ratio"] == 0.8
        assert kwargs["pd_bypass_d_max_tokens"] == 512
        assert kwargs["pd_bypass_d_max_ratio"] == 0.25
        assert kwargs["policy"] == policy_from_str("kv_aware")
        assert router._router is native_router.return_value


@pytest.mark.parametrize("use_prefix", [False, True])
def test_worker_canary_launcher_args(use_prefix):
    parser = argparse.ArgumentParser()
    RouterArgs.add_cli_args(parser, use_router_prefix=use_prefix)
    assert (
        RouterArgs.from_cli_args(
            parser.parse_args([]), use_router_prefix=use_prefix
        ).worker_canary_interval_secs
        == 0
    )
    prefix = "router-" if use_prefix else ""
    namespace = parser.parse_args([f"--{prefix}worker-canary-interval-secs", "7"])
    args = RouterArgs.from_cli_args(namespace, use_router_prefix=use_prefix)
    with patch("vllm_router.router._Router") as native_router:
        Router.from_args(args)
    assert native_router.call_args.kwargs["worker_canary_interval_secs"] == 7


@pytest.mark.parametrize("use_prefix", [False, True])
def test_plaintext_grpc_worker_auth_launcher_args(use_prefix):
    parser = argparse.ArgumentParser()
    RouterArgs.add_cli_args(parser, use_router_prefix=use_prefix)
    defaults = RouterArgs.from_cli_args(
        parser.parse_args([]), use_router_prefix=use_prefix
    )
    assert not defaults.allow_plaintext_grpc_worker_auth
    prefix = "router-" if use_prefix else ""
    args = RouterArgs.from_cli_args(
        parser.parse_args([f"--{prefix}allow-plaintext-grpc-worker-auth"]),
        use_router_prefix=use_prefix,
    )
    with patch("vllm_router.router._Router") as native_router:
        Router.from_args(args)
    assert native_router.call_args.kwargs["allow_plaintext_grpc_worker_auth"] is True


class TestSessionAffinityArgs:
    def test_defaults_leave_it_off(self):
        args = parse_router_args([])
        assert args.session_affinity == "off"
        assert args.session_affinity_ttl_secs == 7200

    @pytest.mark.parametrize("use_prefix", [False, True])
    def test_cli_options_reach_the_native_router(self, use_prefix):
        prefix = "router-" if use_prefix else ""
        parser = argparse.ArgumentParser()
        RouterArgs.add_cli_args(parser, use_router_prefix=use_prefix)
        namespace = parser.parse_args(
            [
                f"--{prefix}policy",
                "round_robin",
                f"--{prefix}session-affinity",
                "hard",
                f"--{prefix}session-affinity-ttl-secs",
                "600",
            ]
        )
        args = RouterArgs.from_cli_args(namespace, use_router_prefix=use_prefix)
        args._validate_router_args()
        with patch("vllm_router.router._Router") as native_router:
            Router.from_args(args)
        kwargs = native_router.call_args.kwargs
        assert kwargs["session_affinity"] == "hard"
        assert kwargs["session_affinity_ttl_secs"] == 600

    def test_stage_pins_default_to_inherit(self):
        args = parse_router_args([])
        assert args.prefill_session_affinity is None
        assert args.decode_session_affinity is None
        assert args.prefill_session_affinity_ttl_secs is None
        assert args.decode_session_affinity_ttl_secs is None

    @pytest.mark.parametrize("use_prefix", [False, True])
    def test_stage_options_reach_the_native_router(self, use_prefix):
        prefix = "router-" if use_prefix else ""
        parser = argparse.ArgumentParser()
        RouterArgs.add_cli_args(parser, use_router_prefix=use_prefix)
        namespace = parser.parse_args(
            [
                f"--{prefix}vllm-pd-disaggregation",
                f"--{prefix}prefill",
                "http://p:8000",
                f"--{prefix}decode",
                "http://d:8000",
                f"--{prefix}policy",
                "round_robin",
                f"--{prefix}prefill-session-affinity",
                "hard",
                f"--{prefix}prefill-session-affinity-ttl-secs",
                "300",
                f"--{prefix}decode-session-affinity",
                "off",
                f"--{prefix}decode-session-affinity-ttl-secs",
                "900",
            ]
        )
        args = RouterArgs.from_cli_args(namespace, use_router_prefix=use_prefix)
        args._validate_router_args()
        with patch("vllm_router.router._Router") as native_router:
            Router.from_args(args)
        kwargs = native_router.call_args.kwargs
        assert kwargs["prefill_session_affinity"] == "hard"
        assert kwargs["prefill_session_affinity_ttl_secs"] == 300
        assert kwargs["decode_session_affinity"] == "off"
        assert kwargs["decode_session_affinity_ttl_secs"] == 900

    def test_parent_header_defaults_to_off(self):
        assert parse_router_args([]).session_affinity_parent_header is None

    @pytest.mark.parametrize("use_prefix", [False, True])
    def test_parent_header_reaches_the_native_router(self, use_prefix):
        prefix = "router-" if use_prefix else ""
        parser = argparse.ArgumentParser()
        RouterArgs.add_cli_args(parser, use_router_prefix=use_prefix)
        namespace = parser.parse_args(
            [
                f"--{prefix}session-affinity",
                "hard",
                f"--{prefix}session-affinity-parent-header",
                "X-Parent-Session-ID",
            ]
        )
        args = RouterArgs.from_cli_args(namespace, use_router_prefix=use_prefix)
        args._validate_router_args()
        with patch("vllm_router.router._Router") as native_router:
            Router.from_args(args)
        kwargs = native_router.call_args.kwargs
        assert kwargs["session_affinity_parent_header"] == "X-Parent-Session-ID"

    def test_stage_fields_are_appended_for_positional_callers(self):
        import dataclasses

        names = [field.name for field in dataclasses.fields(RouterArgs)]
        last_existing = names.index("pd_bypass_p_busy_ratio")
        for name in (
            "prefill_session_affinity",
            "decode_session_affinity",
            "prefill_session_affinity_ttl_secs",
            "decode_session_affinity_ttl_secs",
            "session_affinity_parent_header",
        ):
            assert names.index(name) > last_existing, name

    @pytest.mark.parametrize("stage", ["prefill", "decode"])
    def test_unknown_stage_mode_is_rejected(self, stage):
        with pytest.raises(SystemExit):
            parse_router_args([f"--{stage}-session-affinity", "sticky"])

    @pytest.mark.parametrize("stage", ["prefill", "decode"])
    @pytest.mark.parametrize("ttl", [0, 31_536_001])
    def test_stage_ttl_is_bounded(self, stage, ttl):
        field = f"{stage}_session_affinity_ttl_secs"
        with pytest.raises(ValueError, match=field):
            RouterArgs(**{field: ttl})._validate_router_args()

    def test_stage_mode_reaches_native_config(self):
        # A subprocess times out if losing the option lets the server start.
        result = subprocess.run(
            [
                sys.executable,
                "-c",
                "from vllm_router_rs import Router\n"
                "Router([], vllm_pd_disaggregation=True, "
                "prefill_urls=[('http://p:8000', None)], decode_urls=['http://d:8000'], "
                "session_affinity_ttl_secs=0, prefill_session_affinity='hard').start()",
            ],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        assert result.returncode != 0
        assert "Configuration validation failed" in result.stderr
        assert "prefill_session_affinity_ttl_secs" in result.stderr

    @pytest.mark.parametrize("stage", ["prefill", "decode"])
    def test_stage_ttl_reaches_native_config(self, stage):
        # Swapping the two pyo3 TTL fields names the other stage. Dropping one
        # mapping lets the router start, or names the inherited global TTL.
        field = f"{stage}_session_affinity_ttl_secs"
        result = subprocess.run(
            [
                sys.executable,
                "-c",
                "from vllm_router_rs import Router\n"
                "Router([], vllm_pd_disaggregation=True, "
                "prefill_urls=[('http://p:8000', None)], decode_urls=['http://d:8000'], "
                f"session_affinity='hard', {field}=0).start()",
            ],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        assert result.returncode != 0
        assert "Configuration validation failed" in result.stderr
        assert field in result.stderr

    def test_native_router_parses_stage_modes(self):
        from vllm_router_rs import Router as NativeRouter

        NativeRouter([], prefill_session_affinity="hard", decode_session_affinity="off")
        with pytest.raises(ValueError, match="decode_session_affinity"):
            NativeRouter([], decode_session_affinity="sticky")

    def test_pd_kv_events_keeps_its_positional_slot(self):
        """A list in the historical pd_kv_events position must not land on session_affinity.

        The native constructor accepts positional arguments. Keyword forwarding
        never passes that list through the slot these two options used to occupy.
        """
        import inspect

        from vllm_router_rs import Router as NativeRouter

        signature = inspect.signature(NativeRouter)
        names = [name for name in signature.parameters if name != "self"]
        events_at = names.index("pd_kv_events")
        assert names.index("session_affinity") > events_at
        assert names.index("session_affinity_ttl_secs") > events_at
        # New options are appended, so existing positional callers keep working.
        assert names.index("listen_backlog") > events_at
        assert (
            names.index("epd_config")
            > names.index("kv_aware_completion_history")
            > names.index("allow_plaintext_grpc_worker_auth")
            > names.index("worker_metric_label")
            > names.index("pd_bypass_p_busy_ratio")
            > names.index("pd_bypass_policy")
            > names.index("pd_bypass_d_max_ratio")
            > names.index("pd_bypass_d_max_tokens")
            > names.index("worker_canary_interval_secs")
            > names.index("sse_forward_stall_timeout_secs")
            > names.index("mooncake_store_events")
            > names.index("listen_backlog")
        )
        canary_at = names.index("worker_canary_interval_secs")
        assert names[canary_at + 1 :] == [
            "pd_bypass_d_max_tokens",
            "pd_bypass_d_max_ratio",
            "pd_bypass_policy",
            "pd_bypass_p_busy_ratio",
            "worker_metric_label",
            "allow_plaintext_grpc_worker_auth",
            "kv_aware_completion_history",
            "prefill_session_affinity",
            "decode_session_affinity",
            "prefill_session_affinity_ttl_secs",
            "decode_session_affinity_ttl_secs",
            "epd_config",
            "least_load_signal",
            "session_affinity_parent_header",
        ]
        assert signature.parameters["allow_plaintext_grpc_worker_auth"].default is False
        assert signature.parameters["kv_aware_completion_history"].default is False
        assert signature.parameters["epd_config"].default is None

        from vllm_router_rs import PolicyType

        # Rust expressions in the signature are not Python literals, so inspect
        # reports them as Ellipsis. These are the values that expression stood for.
        literal = {
            "worker_urls": [],
            "policy": PolicyType.RoundRobin,
            "host": "127.0.0.1",
            "max_tree_size": 2**25,
            "max_payload_size": 512 * 1024 * 1024,
            "api_key_validation_urls": [],
            "selector": {},
            "prefill_selector": {},
            "decode_selector": {},
            "bootstrap_port_annotation": "vllm.ai/bootstrap-port",
            "cors_allowed_origins": [],
            "health_check_endpoint": "/health",
            "kv_connector": "nixl",
            "wasm_middleware_routes": [],
            "pd_kv_events": ["http://p:8000=tcp://p:5557"],
        }
        positional = []
        for name in names[: events_at + 1]:
            default = signature.parameters[name].default
            if name in literal:
                positional.append(literal[name])
            else:
                assert default is not inspect.Parameter.empty, name
                assert default is not Ellipsis, name
                positional.append(default)
        NativeRouter(*positional)

    def test_unknown_mode_is_rejected(self):
        with pytest.raises(SystemExit):
            parse_router_args(["--session-affinity", "sticky"])

    def test_soft_mode_reaches_the_native_router(self):
        args = parse_router_args(["--session-affinity", "soft"])
        args._validate_router_args()
        with patch("vllm_router.router._Router") as native_router:
            Router.from_args(args)
        assert native_router.call_args.kwargs["session_affinity"] == "soft"

    @pytest.mark.parametrize("ttl", [0, 31_536_001])
    def test_hard_ttl_is_bounded(self, ttl):
        args = RouterArgs(session_affinity="hard", session_affinity_ttl_secs=ttl)
        with pytest.raises(ValueError, match="session_affinity_ttl_secs"):
            args._validate_router_args()

    def test_ttl_is_ignored_while_off(self):
        RouterArgs(session_affinity_ttl_secs=0)._validate_router_args()


class TestRouterArgs:
    """Test RouterArgs dataclass and its methods."""

    def test_default_values(self):
        """Test that RouterArgs has correct default values."""
        args = RouterArgs()

        # Test basic defaults
        assert args.host == "127.0.0.1"
        assert args.port == 30000
        assert args.max_tree_size == 2**25
        assert args.policy == "cache_aware"
        assert args.worker_urls == []
        assert args.vllm_pd_disaggregation is False
        assert args.prefill_urls == []
        assert args.decode_urls == []
        assert args.enable_program_scheduling is False
        assert args.program_scheduling_config_json is None
        assert args.epd_config is None
        assert args.router_temperature == 0.0
        assert args.kv_penalty_host == 0.8
        assert args.kv_penalty_external == 0.6
        assert args.kv_penalty_disk == 0.3

        # Test PD-specific defaults
        assert args.prefill_policy is None
        assert args.decode_policy is None

        # Test service discovery defaults
        assert args.service_discovery is False
        assert args.selector == {}
        assert args.service_discovery_port == 80
        assert args.service_discovery_namespace is None

        # Test retry and circuit breaker defaults
        assert args.retry_max_retries == 5
        assert args.cb_failure_threshold == 10
        assert args.disable_retries is False
        assert args.disable_circuit_breaker is False

    def test_parse_selector_valid(self):
        """Test parsing valid selector arguments."""
        # Test single key-value pair
        result = RouterArgs._parse_selector(["app=worker"])
        assert result == {"app": "worker"}

        # Test multiple key-value pairs
        result = RouterArgs._parse_selector(["app=worker", "env=prod", "version=v1"])
        assert result == {"app": "worker", "env": "prod", "version": "v1"}

        # Test empty list
        result = RouterArgs._parse_selector([])
        assert result == {}

        # Test None
        result = RouterArgs._parse_selector(None)
        assert result == {}

    def test_parse_selector_invalid(self):
        """Test parsing invalid selector arguments."""
        # Test malformed selector (no equals sign)
        result = RouterArgs._parse_selector(["app"])
        assert result == {}

        # Test multiple equals signs (should use first one)
        result = RouterArgs._parse_selector(["app=worker=extra"])
        assert result == {"app": "worker=extra"}

    def test_parse_prefill_urls_valid(self):
        """Test parsing valid prefill URL arguments."""
        # Test with bootstrap port
        result = RouterArgs._parse_prefill_urls([["http://prefill1:8000", "9000"]])
        assert result == [("http://prefill1:8000", 9000)]

        # Test with 'none' bootstrap port
        result = RouterArgs._parse_prefill_urls([["http://prefill1:8000", "none"]])
        assert result == [("http://prefill1:8000", None)]

        # Test without bootstrap port
        result = RouterArgs._parse_prefill_urls([["http://prefill1:8000"]])
        assert result == [("http://prefill1:8000", None)]

        # Test multiple prefill URLs
        result = RouterArgs._parse_prefill_urls(
            [
                ["http://prefill1:8000", "9000"],
                ["http://prefill2:8000", "none"],
                ["http://prefill3:8000"],
            ]
        )
        expected = [
            ("http://prefill1:8000", 9000),
            ("http://prefill2:8000", None),
            ("http://prefill3:8000", None),
        ]
        assert result == expected

        # Test empty list
        result = RouterArgs._parse_prefill_urls([])
        assert result == []

        # Test None
        result = RouterArgs._parse_prefill_urls(None)
        assert result == []

    def test_parse_prefill_urls_invalid(self):
        """Test parsing invalid prefill URL arguments."""
        # Test invalid bootstrap port
        with pytest.raises(ValueError, match="Invalid bootstrap port"):
            RouterArgs._parse_prefill_urls([["http://prefill1:8000", "invalid"]])

    def test_parse_decode_urls_valid(self):
        """Test parsing valid decode URL arguments."""
        # Test single decode URL
        result = RouterArgs._parse_decode_urls([["http://decode1:8001"]])
        assert result == ["http://decode1:8001"]

        # Test multiple decode URLs
        result = RouterArgs._parse_decode_urls(
            [["http://decode1:8001"], ["http://decode2:8001"]]
        )
        assert result == ["http://decode1:8001", "http://decode2:8001"]

        # Test empty list
        result = RouterArgs._parse_decode_urls([])
        assert result == []

        # Test None
        result = RouterArgs._parse_decode_urls(None)
        assert result == []

    def test_from_cli_args_basic(self):
        """Test creating RouterArgs from basic CLI arguments."""
        args = SimpleNamespace(
            host="0.0.0.0",
            port=30001,
            worker_urls=["http://worker1:8000", "http://worker2:8000"],
            policy="round_robin",
            prefill=None,
            decode=None,
            router_policy="round_robin",
            router_vllm_pd_disaggregation=False,
            router_prefill_policy=None,
            router_decode_policy=None,
            router_worker_startup_timeout_secs=300,
            router_worker_startup_check_interval=15,
            router_cache_threshold=0.7,
            router_balance_abs_threshold=128,
            router_balance_rel_threshold=2.0,
            router_eviction_interval=180,
            router_max_tree_size=2**28,
            router_max_payload_size=1024 * 1024 * 1024,  # 1GB
            router_intra_node_data_parallel_size=2,
            router_api_key="test-key",
            router_log_dir="/tmp/logs",
            router_log_level="debug",
            router_service_discovery=True,
            router_selector=["app=worker", "env=test"],
            router_service_discovery_port=8080,
            router_service_discovery_namespace="default",
            router_prefill_selector=["app=prefill"],
            router_decode_selector=["app=decode"],
            router_prometheus_port=29000,
            router_prometheus_host="0.0.0.0",
            router_request_id_headers=["x-request-id", "x-trace-id"],
            router_request_timeout_secs=1200,
            router_max_concurrent_requests=512,
            router_queue_size=200,
            router_queue_timeout_secs=120,
            router_rate_limit_tokens_per_second=100,
            router_cors_allowed_origins=["http://localhost:3000"],
            router_retry_max_retries=3,
            router_retry_initial_backoff_ms=100,
            router_retry_max_backoff_ms=10000,
            router_retry_backoff_multiplier=2.0,
            router_retry_jitter_factor=0.1,
            router_cb_failure_threshold=5,
            router_cb_success_threshold=2,
            router_cb_timeout_duration_secs=30,
            router_cb_window_duration_secs=60,
            router_disable_retries=False,
            router_disable_circuit_breaker=False,
            router_health_failure_threshold=2,
            router_health_success_threshold=1,
            router_health_check_timeout_secs=3,
            router_health_check_interval_secs=30,
            router_health_check_endpoint="/healthz",
        )

        router_args = RouterArgs.from_cli_args(args, use_router_prefix=True)

        # Test basic configuration
        assert router_args.host == "0.0.0.0"
        assert router_args.port == 30001
        assert router_args.worker_urls == ["http://worker1:8000", "http://worker2:8000"]
        assert router_args.policy == "round_robin"

        # Test PD configuration
        assert router_args.vllm_pd_disaggregation is False
        assert router_args.prefill_urls == []
        assert router_args.decode_urls == []

        # Test service discovery
        assert router_args.service_discovery is True
        assert router_args.selector == {"app": "worker", "env": "test"}
        assert router_args.service_discovery_port == 8080
        assert router_args.service_discovery_namespace == "default"
        assert router_args.prefill_selector == {"app": "prefill"}
        assert router_args.decode_selector == {"app": "decode"}

        # Test other configurations
        assert router_args.intra_node_data_parallel_size == 2
        assert router_args.api_key == "test-key"
        assert router_args.log_dir == "/tmp/logs"
        assert router_args.log_level == "debug"
        assert router_args.prometheus_port == 29000
        assert router_args.prometheus_host == "0.0.0.0"
        assert router_args.request_id_headers == ["x-request-id", "x-trace-id"]
        assert router_args.request_timeout_secs == 1200
        assert router_args.max_concurrent_requests == 512
        assert router_args.queue_size == 200
        assert router_args.queue_timeout_secs == 120
        assert router_args.rate_limit_tokens_per_second == 100
        assert router_args.cors_allowed_origins == ["http://localhost:3000"]

        # Test retry configuration
        assert router_args.retry_max_retries == 3
        assert router_args.retry_initial_backoff_ms == 100
        assert router_args.retry_max_backoff_ms == 10000
        assert router_args.retry_backoff_multiplier == 2.0
        assert router_args.retry_jitter_factor == 0.1

        # Test circuit breaker configuration
        assert router_args.cb_failure_threshold == 5
        assert router_args.cb_success_threshold == 2
        assert router_args.cb_timeout_duration_secs == 30
        assert router_args.cb_window_duration_secs == 60
        assert router_args.disable_retries is False
        assert router_args.disable_circuit_breaker is False

        # Test health check configuration
        assert router_args.health_failure_threshold == 2
        assert router_args.health_success_threshold == 1
        assert router_args.health_check_timeout_secs == 3
        assert router_args.health_check_interval_secs == 30
        assert router_args.health_check_endpoint == "/healthz"

    def test_from_cli_args_pd_mode(self):
        """Test creating RouterArgs from CLI arguments in PD mode."""
        args = SimpleNamespace(
            host="127.0.0.1",
            port=30000,
            worker_urls=[],
            policy="cache_aware",
            prefill=[
                ["http://prefill1:8000", "9000"],
                ["http://prefill2:8000", "none"],
            ],
            decode=[["http://decode1:8001"], ["http://decode2:8001"]],
            router_prefill=[
                ["http://prefill1:8000", "9000"],
                ["http://prefill2:8000", "none"],
            ],
            router_decode=[["http://decode1:8001"], ["http://decode2:8001"]],
            router_policy="cache_aware",
            router_vllm_pd_disaggregation=True,
            router_prefill_policy="power_of_two",
            router_decode_policy="round_robin",
            # Include all required fields with defaults
            router_worker_startup_timeout_secs=600,
            router_worker_startup_check_interval=30,
            router_cache_threshold=0.3,
            router_balance_abs_threshold=64,
            router_balance_rel_threshold=1.5,
            router_eviction_interval=120,
            router_max_tree_size=2**26,
            router_max_payload_size=512 * 1024 * 1024,
            router_intra_node_data_parallel_size=1,
            router_api_key=None,
            router_log_dir=None,
            router_log_level=None,
            router_service_discovery=False,
            router_selector=None,
            router_service_discovery_port=80,
            router_service_discovery_namespace=None,
            router_prefill_selector=None,
            router_decode_selector=None,
            router_prometheus_port=None,
            router_prometheus_host=None,
            router_request_id_headers=None,
            router_request_timeout_secs=1800,
            router_max_concurrent_requests=256,
            router_queue_size=100,
            router_queue_timeout_secs=60,
            router_rate_limit_tokens_per_second=None,
            router_cors_allowed_origins=[],
            router_retry_max_retries=5,
            router_retry_initial_backoff_ms=50,
            router_retry_max_backoff_ms=30000,
            router_retry_backoff_multiplier=1.5,
            router_retry_jitter_factor=0.2,
            router_cb_failure_threshold=10,
            router_cb_success_threshold=3,
            router_cb_timeout_duration_secs=60,
            router_cb_window_duration_secs=120,
            router_disable_retries=False,
            router_disable_circuit_breaker=False,
            router_health_failure_threshold=3,
            router_health_success_threshold=2,
            router_health_check_timeout_secs=5,
            router_health_check_interval_secs=60,
            router_health_check_endpoint="/health",
        )

        router_args = RouterArgs.from_cli_args(args, use_router_prefix=True)

        # Test PD configuration
        assert router_args.vllm_pd_disaggregation is True
        assert router_args.prefill_urls == [
            ("http://prefill1:8000", 9000),
            ("http://prefill2:8000", None),
        ]
        assert router_args.decode_urls == ["http://decode1:8001", "http://decode2:8001"]
        assert router_args.prefill_policy == "power_of_two"
        assert router_args.decode_policy == "round_robin"
        assert router_args.policy == "cache_aware"  # Main policy still set

    def test_from_cli_args_without_prefix(self):
        """Test creating RouterArgs from CLI arguments without router prefix."""
        args = SimpleNamespace(
            host="127.0.0.1",
            port=30000,
            worker_urls=["http://worker1:8000"],
            policy="random",
            prefill=None,
            decode=None,
            vllm_pd_disaggregation=False,
            prefill_policy=None,
            decode_policy=None,
            worker_startup_timeout_secs=600,
            worker_startup_check_interval=30,
            cache_threshold=0.3,
            balance_abs_threshold=64,
            balance_rel_threshold=1.5,
            eviction_interval=120,
            max_tree_size=2**26,
            max_payload_size=512 * 1024 * 1024,
            intra_node_data_parallel_size=1,
            api_key=None,
            log_dir=None,
            log_level=None,
            service_discovery=False,
            selector=None,
            service_discovery_port=80,
            service_discovery_namespace=None,
            prefill_selector=None,
            decode_selector=None,
            prometheus_port=None,
            prometheus_host=None,
            request_id_headers=None,
            request_timeout_secs=1800,
            max_concurrent_requests=256,
            queue_size=100,
            queue_timeout_secs=60,
            rate_limit_tokens_per_second=None,
            cors_allowed_origins=[],
            retry_max_retries=5,
            retry_initial_backoff_ms=50,
            retry_max_backoff_ms=30000,
            retry_backoff_multiplier=1.5,
            retry_jitter_factor=0.2,
            cb_failure_threshold=10,
            cb_success_threshold=3,
            cb_timeout_duration_secs=60,
            cb_window_duration_secs=120,
            disable_retries=False,
            disable_circuit_breaker=False,
            health_failure_threshold=3,
            health_success_threshold=2,
            health_check_timeout_secs=5,
            health_check_interval_secs=60,
            health_check_endpoint="/health",
        )

        router_args = RouterArgs.from_cli_args(args, use_router_prefix=False)

        assert router_args.host == "127.0.0.1"
        assert router_args.port == 30000
        assert router_args.worker_urls == ["http://worker1:8000"]
        assert router_args.policy == "random"
        assert router_args.vllm_pd_disaggregation is False

    def test_kv_aware_is_allowed_for_effective_pd_policies(self):
        for kwargs in [
            {"policy": "kv_aware"},
            {"policy": "kv_aware", "enable_igw": True},
            {"policy": "round_robin", "prefill_policy": "kv_aware"},
            {"policy": "round_robin", "decode_policy": "kv_aware"},
        ]:
            args = RouterArgs(
                vllm_pd_disaggregation=True,
                service_discovery=True,
                **kwargs,
            )
            args._validate_router_args()

    def test_kv_aware_is_allowed_in_regular_mode(self):
        args = RouterArgs(policy="kv_aware")
        args._validate_router_args()

    def test_kv_aware_is_allowed_when_pd_stages_override_main_policy(self):
        args = RouterArgs(
            vllm_pd_disaggregation=True,
            service_discovery=True,
            policy="kv_aware",
            prefill_policy="round_robin",
            decode_policy="consistent_hash",
        )
        args._validate_router_args()


class TestPolicyFromStr:
    """Test policy string to enum conversion."""

    def test_valid_policies(self):
        """Test conversion of valid policy strings."""
        from vllm_router_rs import PolicyType

        assert policy_from_str("random") == PolicyType.Random
        assert policy_from_str("round_robin") == PolicyType.RoundRobin
        assert policy_from_str("cache_aware") == PolicyType.CacheAware
        assert policy_from_str("kv_aware") == PolicyType.KvAware
        assert policy_from_str("power_of_two") == PolicyType.PowerOfTwo
        assert policy_from_str("consistent_hash") == PolicyType.ConsistentHash

    def test_invalid_policy(self):
        """Test conversion of invalid policy string."""
        with pytest.raises(KeyError):
            policy_from_str("invalid_policy")


class TestParseRouterArgs:
    """Test the parse_router_args function."""

    def test_parse_basic_args(self):
        """Test parsing basic router arguments."""
        args = [
            "--host",
            "0.0.0.0",
            "--port",
            "30001",
            "--worker-urls",
            "http://worker1:8000",
            "http://worker2:8000",
            "--policy",
            "round_robin",
        ]

        router_args = parse_router_args(args)

        assert router_args.host == "0.0.0.0"
        assert router_args.port == 30001
        assert router_args.worker_urls == ["http://worker1:8000", "http://worker2:8000"]
        assert router_args.policy == "round_robin"

    def test_kv_aware_cli_flags_reach_the_rust_router(self, monkeypatch):
        from vllm_router_rs import PolicyType

        args = parse_router_args(
            [
                "--policy",
                "kv_aware",
                "--kv-aware-session-affinity-ttl-secs",
                "1800",
                "--router-temperature",
                "0.25",
                "--kv-aware-completion-history",
                "--kv-penalty-host",
                "0.7",
                "--kv-penalty-external",
                "0.5",
                "--kv-penalty-disk",
                "0.2",
            ]
        )
        captured = {}

        class FakeRustRouter:
            def __init__(self, **kwargs):
                captured.update(kwargs)

        monkeypatch.setattr("vllm_router.router._Router", FakeRustRouter)
        Router.from_args(args)

        assert captured["policy"] == PolicyType.KvAware
        assert captured["kv_aware_session_affinity_ttl_secs"] == 1800
        assert captured["kv_aware_completion_history"] is True
        assert captured["router_temperature"] == 0.25
        assert captured["kv_penalty_host"] == 0.7
        assert captured["kv_penalty_external"] == 0.5
        assert captured["kv_penalty_disk"] == 0.2

    @pytest.mark.parametrize("ttl", [0, -1, 31_536_001])
    def test_kv_aware_affinity_ttl_rejects_invalid_values(self, ttl):
        with pytest.raises(ValueError, match="kv_aware_session_affinity_ttl_secs"):
            RouterArgs(kv_aware_session_affinity_ttl_secs=ttl)._validate_router_args()

    def test_prefix_preparation_timeout_parses_and_forwards(self):
        assert parse_router_args([]).prefix_preparation_timeout_ms == 1000
        args = parse_router_args(["--prefix-preparation-timeout-ms", "2500"])
        assert args.prefix_preparation_timeout_ms == 2500
        with patch("vllm_router.router._Router") as native_router:
            Router.from_args(args)
        assert native_router.call_args.kwargs["prefix_preparation_timeout_ms"] == 2500

    @pytest.mark.parametrize("ms", [0, -1, 60_001])
    def test_prefix_preparation_timeout_rejects_invalid_values(self, ms):
        with pytest.raises(ValueError, match="prefix_preparation_timeout_ms"):
            RouterArgs(prefix_preparation_timeout_ms=ms)._validate_router_args()

    def test_kv_aware_is_a_pd_stage_policy(self):
        for stage in ["prefill", "decode"]:
            args = parse_router_args([f"--{stage}-policy", "kv_aware"])
            assert getattr(args, f"{stage}_policy") == "kv_aware"

    def test_parse_program_scheduling_json(self):
        """Keep the opt-in scheduler configuration opaque until Rust validation."""
        config = '{"global_queue":true,"binding_strategy":"program_round_robin"}'
        router_args = parse_router_args(
            [
                "--enable-program-scheduling",
                "--program-scheduling-config-json",
                config,
            ]
        )
        assert router_args.enable_program_scheduling is True
        assert router_args.program_scheduling_config_json == config

    def test_parse_epd_config_json(self):
        """Keep the encoder JSON opaque until Rust validation."""
        config = '{"encoder_urls":["http://e0:8000"]}'
        router_args = parse_router_args(["--epd-config", config])
        assert router_args.epd_config == config
        with patch("vllm_router.router._Router") as native_router:
            Router.from_args(router_args)
        assert native_router.call_args.kwargs["epd_config"] == config

    def test_epd_config_reaches_native_config(self):
        result = subprocess.run(
            [
                sys.executable,
                "-c",
                "from vllm_router.launch_router import parse_router_args\n"
                "from vllm_router.router import Router\n"
                "args = parse_router_args(['--worker-urls', 'http://pd0:8000', '--epd-config', '{'])\n"
                "Router.from_args(args).start()",
            ],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        assert result.returncode != 0
        assert "Invalid --epd-config" in result.stderr

    def test_parse_pd_args(self):
        """Test parsing PD disaggregated mode arguments."""
        args = [
            "--vllm-pd-disaggregation",
            "--prefill",
            "http://prefill1:8000",
            "9000",
            "--prefill",
            "http://prefill2:8000",
            "none",
            "--decode",
            "http://decode1:8001",
            "--decode",
            "http://decode2:8001",
            "--prefill-policy",
            "power_of_two",
            "--decode-policy",
            "round_robin",
        ]

        router_args = parse_router_args(args)

        assert router_args.vllm_pd_disaggregation is True
        assert router_args.prefill_urls == [
            ("http://prefill1:8000", 9000),
            ("http://prefill2:8000", None),
        ]
        assert router_args.decode_urls == ["http://decode1:8001", "http://decode2:8001"]
        assert router_args.prefill_policy == "power_of_two"
        assert router_args.decode_policy == "round_robin"

    def test_parse_service_discovery_args(self):
        """Test parsing service discovery arguments."""
        args = [
            "--service-discovery",
            "--selector",
            "app=worker",
            "env=prod",
            "--service-discovery-port",
            "8080",
            "--service-discovery-namespace",
            "default",
        ]

        router_args = parse_router_args(args)

        assert router_args.service_discovery is True
        assert router_args.selector == {"app": "worker", "env": "prod"}
        assert router_args.service_discovery_port == 8080
        assert router_args.service_discovery_namespace == "default"

    def test_parse_retry_and_circuit_breaker_args(self):
        """Test parsing retry and circuit breaker arguments."""
        args = [
            "--retry-max-retries",
            "3",
            "--retry-initial-backoff-ms",
            "100",
            "--retry-max-backoff-ms",
            "10000",
            "--retry-backoff-multiplier",
            "2.0",
            "--retry-jitter-factor",
            "0.1",
            "--disable-retries",
            "--cb-failure-threshold",
            "5",
            "--cb-success-threshold",
            "2",
            "--cb-timeout-duration-secs",
            "30",
            "--cb-window-duration-secs",
            "60",
            "--disable-circuit-breaker",
        ]

        router_args = parse_router_args(args)

        # Test retry configuration
        assert router_args.retry_max_retries == 3
        assert router_args.retry_initial_backoff_ms == 100
        assert router_args.retry_max_backoff_ms == 10000
        assert router_args.retry_backoff_multiplier == 2.0
        assert router_args.retry_jitter_factor == 0.1
        assert router_args.disable_retries is True

        # Test circuit breaker configuration
        assert router_args.cb_failure_threshold == 5
        assert router_args.cb_success_threshold == 2
        assert router_args.cb_timeout_duration_secs == 30
        assert router_args.cb_window_duration_secs == 60
        assert router_args.disable_circuit_breaker is True

    def test_parse_rate_limiting_args(self):
        """Test parsing rate limiting arguments."""
        args = [
            "--max-concurrent-requests",
            "512",
            "--queue-size",
            "200",
            "--queue-timeout-secs",
            "120",
            "--rate-limit-tokens-per-second",
            "100",
        ]

        router_args = parse_router_args(args)

        assert router_args.max_concurrent_requests == 512
        assert router_args.queue_size == 200
        assert router_args.queue_timeout_secs == 120
        assert router_args.rate_limit_tokens_per_second == 100

    def test_parse_health_check_args(self):
        """Test parsing health check arguments."""
        args = [
            "--health-failure-threshold",
            "2",
            "--health-success-threshold",
            "1",
            "--health-check-timeout-secs",
            "3",
            "--health-check-interval-secs",
            "30",
            "--health-check-endpoint",
            "/healthz",
        ]

        router_args = parse_router_args(args)

        assert router_args.health_failure_threshold == 2
        assert router_args.health_success_threshold == 1
        assert router_args.health_check_timeout_secs == 3
        assert router_args.health_check_interval_secs == 30
        assert router_args.health_check_endpoint == "/healthz"

    def test_parse_cors_args(self):
        """Test parsing CORS arguments."""
        args = [
            "--cors-allowed-origins",
            "http://localhost:3000",
            "https://example.com",
        ]

        router_args = parse_router_args(args)

        assert router_args.cors_allowed_origins == [
            "http://localhost:3000",
            "https://example.com",
        ]

    def test_parse_tokenizer_args(self):
        """Test parsing tokenizer arguments."""
        # Note: model-path and tokenizer-path arguments are not available in current implementation
        # This test is skipped until those arguments are added
        pytest.skip("Tokenizer arguments not available in current implementation")

    def test_parse_invalid_args(self):
        """Test parsing invalid arguments."""
        # Test invalid policy
        with pytest.raises(SystemExit):
            parse_router_args(["--policy", "invalid_policy"])

        # Test invalid bootstrap port
        with pytest.raises(ValueError, match="Invalid bootstrap port"):
            parse_router_args(
                [
                    "--vllm-pd-disaggregation",
                    "--prefill",
                    "http://prefill1:8000",
                    "invalid_port",
                ]
            )

    def test_help_output(self):
        """Test that help output is generated correctly."""
        with pytest.raises(SystemExit) as exc_info:
            parse_router_args(["--help"])

        # SystemExit with code 0 indicates help was displayed
        assert exc_info.value.code == 0
