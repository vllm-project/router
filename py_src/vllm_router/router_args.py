import argparse
import dataclasses
import logging
from typing import Dict, List, Optional

logger = logging.getLogger(__name__)

_WORKER_METRIC_LABELS = ("slot", "url")


@dataclasses.dataclass
class RouterArgs:
    # Worker configuration
    worker_urls: List[str] = dataclasses.field(default_factory=list)
    host: str = "127.0.0.1"
    port: int = 30000

    # PD-specific configuration
    mini_lb: bool = False
    vllm_pd_disaggregation: bool = False  # Enable vLLM PD disaggregated mode
    prefill_urls: List[tuple] = dataclasses.field(
        default_factory=list
    )  # List of (url, bootstrap_port)
    decode_urls: List[str] = dataclasses.field(default_factory=list)
    pd_kv_events: List[str] = dataclasses.field(default_factory=list)

    # Routing policy
    policy: str = "cache_aware"
    # PD stage overrides also apply to workers registered through IGW.
    prefill_policy: Optional[str] = None
    decode_policy: Optional[str] = None
    router_temperature: float = 0.0
    kv_penalty_host: float = 0.8
    kv_penalty_external: float = 0.6
    kv_penalty_disk: float = 0.3
    kv_aware_session_affinity_ttl_secs: Optional[int] = None
    session_affinity: str = "off"
    session_affinity_ttl_secs: int = 7200
    kv_event_source: List[str] = dataclasses.field(default_factory=list)
    kv_event_replay_source: List[str] = dataclasses.field(default_factory=list)
    kv_event_block_size: int = 16
    kv_event_model: Optional[str] = None
    kv_event_strict_recovery: bool = False
    kv_hybrid_layout: Optional[str] = None
    kv_event_topic: List[str] = dataclasses.field(default_factory=list)
    pd_pair: List[str] = dataclasses.field(default_factory=list)
    worker_startup_timeout_secs: int = 600
    worker_startup_check_interval: int = 30
    cache_threshold: float = 0.3
    balance_abs_threshold: int = 64
    balance_rel_threshold: float = 1.5
    eviction_interval_secs: int = 120
    max_tree_size: int = 2**25
    max_payload_size: int = 512 * 1024 * 1024  # 512MB default for large batches
    wasm_middleware: Optional[str] = None
    wasm_middleware_sha256: Optional[str] = None
    wasm_middleware_routes: List[str] = dataclasses.field(default_factory=list)
    intra_node_data_parallel_size: int = 1  # Intra-node data parallel size (DP-aware routing automatically enabled when > 1)
    enable_igw: bool = False  # Enable IGW (Inter-Gateway) mode for multi-model support
    api_key: Optional[str] = None
    log_dir: Optional[str] = None
    log_level: Optional[str] = None
    # Service discovery configuration
    service_discovery: bool = False
    selector: Dict[str, str] = dataclasses.field(default_factory=dict)
    service_discovery_port: int = 80
    service_discovery_namespace: Optional[str] = None
    # PD service discovery configuration
    prefill_selector: Dict[str, str] = dataclasses.field(default_factory=dict)
    decode_selector: Dict[str, str] = dataclasses.field(default_factory=dict)
    bootstrap_port_annotation: str = "vllm.ai/bootstrap-port"
    # ZMQ service discovery address for vLLM PD mode
    vllm_discovery_address: Optional[str] = None
    # KV connector for PD disaggregation.
    kv_connector: str = "nixl"
    # Explicit Program-level scheduling switch and optional JSON overrides.
    enable_program_scheduling: bool = False
    program_scheduling_config_json: Optional[str] = None
    # Prometheus configuration
    prometheus_port: Optional[int] = None
    prometheus_host: Optional[str] = None
    # Request ID headers configuration
    request_id_headers: Optional[List[str]] = None
    # Request timeout in seconds
    request_timeout_secs: int = 1800
    # Max concurrent requests for rate limiting
    max_concurrent_requests: int = 32768
    # Queue size for pending requests when max concurrent limit reached
    queue_size: int = 100
    # Maximum time (in seconds) a request can wait in queue before timing out
    queue_timeout_secs: int = 60
    # Token bucket refill rate (tokens per second). If not set, defaults to max_concurrent_requests
    rate_limit_tokens_per_second: Optional[int] = None
    # CORS allowed origins
    cors_allowed_origins: List[str] = dataclasses.field(default_factory=list)
    # Retry configuration
    retry_max_retries: int = 5
    retry_initial_backoff_ms: int = 50
    retry_max_backoff_ms: int = 30_000
    retry_backoff_multiplier: float = 1.5
    retry_jitter_factor: float = 0.2
    disable_retries: bool = False
    # Health check configuration
    health_failure_threshold: int = 3
    health_success_threshold: int = 2
    health_check_timeout_secs: int = 5
    health_check_interval_secs: int = 60
    health_check_endpoint: str = "/health"
    # Circuit breaker configuration
    cb_failure_threshold: int = 10
    cb_success_threshold: int = 3
    cb_timeout_duration_secs: int = 60
    cb_window_duration_secs: int = 120
    disable_circuit_breaker: bool = False
    # Preserve the upstream positional binding for the prefix preparation timeout.
    prefix_preparation_timeout_ms: int = 1000
    # listen(2) backlog of the client-facing socket (kernel caps it at net.core.somaxconn).
    # Appended for the same positional-binding reason as above.
    listen_backlog: int = 128
    mooncake_store_events: Optional[str] = None
    # Maximum wait for a frame to enter the Rust router's downstream SSE queue.
    sse_forward_stall_timeout_secs: int = 120
    # Idle worker generation probe interval.
    worker_canary_interval_secs: int = 0
    pd_bypass_d_max_tokens: Optional[int] = 2048
    pd_bypass_d_max_ratio: float = 0.7
    pd_bypass_policy: Optional[str] = None
    pd_bypass_p_busy_ratio: Optional[float] = None
    worker_metric_label: str = "slot"
    # Explicit opt-in for credentials over plaintext gRPC; preserve positional slots.
    allow_plaintext_grpc_worker_auth: bool = False
    kv_aware_completion_history: bool = False
    # P/D stage pins. Unset inherits session_affinity and its TTL.
    # Appended after main's last native slot so existing positional callers keep
    # binding kv_aware_completion_history.
    prefill_session_affinity: Optional[str] = None
    decode_session_affinity: Optional[str] = None
    prefill_session_affinity_ttl_secs: Optional[int] = None
    decode_session_affinity_ttl_secs: Optional[int] = None
    # JSON encoder orchestration. Appended so existing positional slots stay put.
    epd_config: Optional[str] = None
    # What least_load ranks P/D prefill candidates by: "requests" or "tokens".
    least_load_signal: str = "requests"
    # Header naming a new session's parent session id; None: no inheritance.
    session_affinity_parent_header: Optional[str] = None

    @staticmethod
    def add_cli_args(
        parser: argparse.ArgumentParser,
        use_router_prefix: bool = False,
        exclude_host_port: bool = False,
    ):
        """
        Add router-specific arguments to an argument parser.

        Args:
            parser: The argument parser to add arguments to
            use_router_prefix: If True, prefix all arguments with 'router-' to avoid conflicts
            exclude_host_port: If True, don't add host and port arguments (used when inheriting from server)
        """
        prefix = "router-" if use_router_prefix else ""

        # Worker configuration
        if not exclude_host_port:
            parser.add_argument(
                "--host",
                type=str,
                default=RouterArgs.host,
                help="Host address to bind the router server",
            )
            parser.add_argument(
                "--port",
                type=int,
                default=RouterArgs.port,
                help="Port number to bind the router server",
            )

        parser.add_argument(
            "--worker-urls",
            type=str,
            nargs="*",
            default=[],
            help="List of worker URLs (e.g., http://worker1:8000 http://worker2:8000)",
        )

        parser.add_argument(
            f"--{prefix}enable-program-scheduling",
            action="store_true",
            default=False,
            help="Enable Program-level scheduling (defaults to verified exact counts with estimation fallback)",
        )

        parser.add_argument(
            f"--{prefix}program-scheduling-config-json",
            type=str,
            default=None,
            help=(
                "JSON object overriding Program-level scheduling defaults (requires the enable flag). "
                'For compatible byte-estimated counts, use {"token_count_mode":"estimated"}; HTTP text tokenization is opt-in'
            ),
        )
        parser.add_argument(
            f"--{prefix}epd-config",
            type=str,
            default=None,
            help=(
                "JSON encoder orchestration for E+PD or E/P/D routing. "
                "Rust gRPC EPD with Prompt.Media needs vLLM 0.36.0 or later."
            ),
        )

        # Routing policy configuration
        parser.add_argument(
            f"--{prefix}policy",
            type=str,
            default=RouterArgs.policy,
            choices=[
                "random",
                "round_robin",
                "cache_aware",
                "kv_aware",
                "power_of_two",
                "consistent_hash",
                "sticky_least_loaded",
                "least_load",
            ],
            help="Load balancing policy to use. In PD mode, prefill and decode inherit this policy unless overridden",
        )
        parser.add_argument(
            f"--{prefix}prefill-policy",
            type=str,
            default=None,
            choices=[
                "random",
                "round_robin",
                "cache_aware",
                "kv_aware",
                "power_of_two",
                "consistent_hash",
                "sticky_least_loaded",
                "least_load",
            ],
            help="Prefill policy for the PD router, including IGW mode. Defaults to --policy",
        )
        parser.add_argument(
            f"--{prefix}decode-policy",
            type=str,
            default=None,
            choices=[
                "random",
                "round_robin",
                "cache_aware",
                "kv_aware",
                "power_of_two",
                "consistent_hash",
                "sticky_least_loaded",
                "least_load",
            ],
            help="Decode policy for the PD router, including IGW mode. Defaults to --policy",
        )

        parser.add_argument(
            f"--{prefix}router-temperature",
            type=float,
            default=RouterArgs.router_temperature,
            help="Softmax temperature for kv_aware in regular mode (0 selects minimum cost)",
        )
        parser.add_argument(
            f"--{prefix}kv-penalty-host",
            type=float,
            default=RouterArgs.kv_penalty_host,
            help="Host-tier KV transfer credit for kv_aware (0.0-1.0)",
        )
        parser.add_argument(
            f"--{prefix}kv-penalty-external",
            type=float,
            default=RouterArgs.kv_penalty_external,
            help="External-tier KV transfer credit for kv_aware (0.0-1.0)",
        )
        parser.add_argument(
            f"--{prefix}kv-penalty-disk",
            type=float,
            default=RouterArgs.kv_penalty_disk,
            help="Disk-tier KV transfer credit for kv_aware (0.0-1.0)",
        )
        parser.add_argument(
            f"--{prefix}pd-bypass-d-max-tokens",
            type=int,
            default=RouterArgs.pd_bypass_d_max_tokens,
            help="Exclusive threshold for estimated uncached tokens on D (minimum 2). Requires a cached prefix.",
        )
        parser.add_argument(
            f"--{prefix}pd-bypass-d-max-ratio",
            type=float,
            default=RouterArgs.pd_bypass_d_max_ratio,
            help="Exclusive threshold for the estimated uncached prompt fraction on D in short-suffix checks.",
        )
        parser.add_argument(
            f"--{prefix}pd-bypass-policy",
            choices=("short_suffix", "busy_prefill", "short_suffix_or_busy_prefill"),
            help="Router bypass policy. Unset leaves bypass off.",
        )
        parser.add_argument(
            f"--{prefix}pd-bypass-p-busy-ratio",
            type=float,
            help="P batch-budget ratio required by busy_prefill and short_suffix_or_busy_prefill.",
        )
        parser.add_argument(
            f"--{prefix}kv-aware-session-affinity-ttl-secs",
            type=int,
            default=RouterArgs.kv_aware_session_affinity_ttl_secs,
            help="Enable kv_aware session affinity with an idle TTL in seconds "
            "(1-31536000). P/D uses decode-only soft affinity based on pending "
            "plus active decode requests. Prefill remains token-cost based. "
            "Omit to disable affinity.",
        )
        parser.add_argument(
            f"--{prefix}kv-aware-completion-history",
            action="store_true",
            default=RouterArgs.kv_aware_completion_history,
            help="Use bounded prefix history to break eligible Regular kv_aware ties",
        )
        parser.add_argument(
            f"--{prefix}session-affinity",
            type=str,
            default=RouterArgs.session_affinity,
            choices=["off", "hard", "soft"],
            help="Pin a session to the worker that served it. 'off' leaves "
            "current launch lines unchanged. 'hard' never moves a pin because "
            "of load. 'soft' keeps the pin while its load is below "
            "ceil((sum(load)+1)/n) and otherwise places again with --policy. "
            "kv_aware, sticky_least_loaded, consistent_hash, and "
            "rendezvous_hash keep their own placement. In P/D it sets both the "
            "prefill and the decode pin; a stage flag overrides one stage.",
        )
        parser.add_argument(
            f"--{prefix}session-affinity-ttl-secs",
            type=int,
            default=RouterArgs.session_affinity_ttl_secs,
            help="Idle seconds before a hard or soft session pin is forgotten (1-31536000).",
        )
        for stage in ("prefill", "decode"):
            parser.add_argument(
                f"--{prefix}{stage}-session-affinity",
                type=str,
                default=None,
                choices=["off", "hard", "soft"],
                help=f"P/D {stage} session pin. Unset inherits --session-affinity. "
                "Ignored with a warning without --vllm-pd-disaggregation or --enable-igw.",
            )
            parser.add_argument(
                f"--{prefix}{stage}-session-affinity-ttl-secs",
                type=int,
                default=None,
                help=f"Idle seconds for the P/D {stage} pin (1-31536000). Unset "
                "inherits --session-affinity-ttl-secs.",
            )
        parser.add_argument(
            f"--{prefix}least-load-signal",
            type=str,
            default=RouterArgs.least_load_signal,
            choices=["requests", "tokens"],
            help="What least_load ranks P/D prefill candidates by: in-flight "
            "requests, or in-flight prompt tokens (tokens needs "
            "--vllm-pd-disaggregation with a least_load prefill policy).",
        )
        parser.add_argument(
            f"--{prefix}session-affinity-parent-header",
            type=str,
            default=None,
            help="Request header naming a new session's parent session id, for "
            "example X-Dynamo-Parent-Session-ID. A new session whose parent holds "
            "a live session pin goes to the parent's worker. Unset: no inheritance.",
        )
        parser.add_argument(
            f"--{prefix}prefix-preparation-timeout-ms",
            type=int,
            default=RouterArgs.prefix_preparation_timeout_ms,
            help="Deadline in milliseconds (1-60000, default 1000) shared by one "
            "request's candidate HTTP workers to prepare token IDs (/render or "
            "/tokenize), used by cache_aware and kv_aware. A worker that has not "
            "answered by then has no prepared tokens for that request.",
        )
        parser.add_argument(
            f"--{prefix}kv-event-source",
            action="append",
            default=[],
            metavar="WORKER_URL=ENDPOINT[,ENDPOINT...]",
            help="Static ZMQ KV event source for a kv_aware worker; repeat per worker",
        )
        parser.add_argument(
            f"--{prefix}kv-event-replay-source",
            action="append",
            default=[],
            metavar="WORKER_URL=ENDPOINT[,ENDPOINT...]",
            help="Optional ZMQ replay endpoints matching a worker's static event source",
        )
        parser.add_argument(
            f"--{prefix}kv-event-block-size",
            type=int,
            default=RouterArgs.kv_event_block_size,
            help="KV block size for static event sources",
        )
        parser.add_argument(
            f"--{prefix}kv-event-model",
            type=str,
            default=None,
            help="Shared model identity for workers with static event sources",
        )
        parser.add_argument(
            f"--{prefix}kv-hybrid-layout",
            type=str,
            help="KV cache layout JSON keyed by worker URL.",
        )
        parser.add_argument(
            f"--{prefix}mooncake-store-events",
            type=str,
            help="Mooncake Store event publisher for KV-aware routing.",
        )
        parser.add_argument(
            f"--{prefix}kv-event-topic",
            action="append",
            default=[],
            metavar="WORKER_URL=TOPIC[,TOPIC...]",
            help="Topics for static KV event publishers in DP-rank order.",
        )
        parser.add_argument(
            f"--{prefix}pd-pair",
            action="append",
            default=[],
            metavar="PREFILL=DECODE[,DECODE...]",
            help="Explicit pairs for a mixed P/D pool.",
        )
        # PD-specific arguments
        parser.add_argument(
            f"--{prefix}kv-event-strict-recovery",
            action="store_true",
            help="Require authoritative full KV event recovery before restoring credit",
        )
        parser.add_argument(
            f"--{prefix}pd-kv-events",
            action="append",
            default=[],
            metavar="URL=ENDPOINT[,ENDPOINT...]",
            help="Static KV event sources for a prefill or decode worker in PD "
            "mode; a source belongs to a stage whose policy is kv_aware. "
            "Repeat for multiple workers; comma-separated endpoints are "
            "ordered by DP rank. Block size is 16.",
        )
        parser.add_argument(
            f"--{prefix}mini-lb",
            action="store_true",
            help="Enable MiniLB",
        )
        parser.add_argument(
            f"--{prefix}vllm-pd-disaggregation",
            action="store_true",
            help="Enable vLLM PD (Prefill-Decode) disaggregated mode",
        )
        parser.add_argument(
            f"--{prefix}prefill",
            nargs="+",
            action="append",
            help="Prefill server URL and optional bootstrap port. Can be specified multiple times. "
            "Format: --prefill URL [BOOTSTRAP_PORT]. "
            "BOOTSTRAP_PORT can be a port number, 'none', or omitted (defaults to none).",
        )
        parser.add_argument(
            f"--{prefix}decode",
            nargs=1,
            action="append",
            metavar=("URL",),
            help="Decode server URL. Can be specified multiple times.",
        )
        parser.add_argument(
            f"--{prefix}worker-startup-timeout-secs",
            type=int,
            default=RouterArgs.worker_startup_timeout_secs,
            help="Timeout in seconds for worker startup",
        )
        parser.add_argument(
            f"--{prefix}worker-startup-check-interval",
            type=int,
            default=RouterArgs.worker_startup_check_interval,
            help="Interval in seconds between checks for worker startup",
        )
        parser.add_argument(
            f"--{prefix}cache-threshold",
            type=float,
            default=RouterArgs.cache_threshold,
            help="Cache threshold (0.0-1.0) for cache-aware routing",
        )
        parser.add_argument(
            f"--{prefix}balance-abs-threshold",
            type=int,
            default=RouterArgs.balance_abs_threshold,
            help="Load balancing is triggered when (max_load - min_load) > abs_threshold AND max_load > min_load * rel_threshold. Otherwise, use cache aware",
        )
        parser.add_argument(
            f"--{prefix}balance-rel-threshold",
            type=float,
            default=RouterArgs.balance_rel_threshold,
            help="Load balancing is triggered when (max_load - min_load) > abs_threshold AND max_load > min_load * rel_threshold. Otherwise, use cache aware",
        )
        parser.add_argument(
            f"--{prefix}eviction-interval-secs",
            type=int,
            default=RouterArgs.eviction_interval_secs,
            help="Interval in seconds between cache eviction operations",
        )
        parser.add_argument(
            f"--{prefix}max-tree-size",
            type=int,
            default=RouterArgs.max_tree_size,
            help="Per-worker character budget in each model tree (enforced at cache eviction)",
        )
        parser.add_argument(
            f"--{prefix}max-payload-size",
            type=int,
            default=RouterArgs.max_payload_size,
            help="Maximum payload size in bytes",
        )
        parser.add_argument(
            f"--{prefix}wasm-middleware",
            type=str,
            default=None,
            help=(
                "Path to a WASM Component Model OnRequest middleware artifact. "
                "Fail-closed: plugin errors reject the request."
            ),
        )
        parser.add_argument(
            f"--{prefix}wasm-middleware-sha256",
            type=str,
            default=None,
            help="Optional SHA-256 hex digest that must match --wasm-middleware.",
        )
        parser.add_argument(
            f"--{prefix}wasm-middleware-route",
            action="append",
            dest="wasm_middleware_routes",
            default=[],
            help=(
                "HTTP path that invokes the WASM middleware. Repeatable. "
                "Defaults to /v1/chat/completions when --wasm-middleware is set."
            ),
        )
        parser.add_argument(
            f"--{prefix}intra-node-data-parallel-size",
            type=int,
            default=RouterArgs.intra_node_data_parallel_size,
            help="Intra-node data parallel size for DP-aware routing (automatically enabled when > 1, default: 1)",
        )
        parser.add_argument(
            f"--{prefix}enable-igw",
            action="store_true",
            help="Enable IGW (Inference-Gateway) mode for multi-model support",
        )
        parser.add_argument(
            f"--{prefix}api-key",
            type=str,
            default=None,
            help="The API key used for authorization with workers. Required when using intra-node data parallel routing (intra_node_data_parallel_size > 1).",
        )
        parser.add_argument(
            f"--{prefix}allow-plaintext-grpc-worker-auth",
            action="store_true",
            default=RouterArgs.allow_plaintext_grpc_worker_auth,
            help="Allow the worker API key on configured plaintext gRPC transports.",
        )
        parser.add_argument(
            f"--{prefix}log-dir",
            type=str,
            default=None,
            help="Directory to store log files. If not specified, logs are only output to console.",
        )
        parser.add_argument(
            f"--{prefix}log-level",
            type=str,
            default="info",
            choices=["debug", "info", "warning", "error", "critical"],
            help="Set the logging level. If not specified, defaults to INFO.",
        )
        parser.add_argument(
            f"--{prefix}service-discovery",
            action="store_true",
            help="Enable Kubernetes service discovery",
        )
        parser.add_argument(
            f"--{prefix}selector",
            type=str,
            nargs="+",
            default={},
            help="Label selector for Kubernetes service discovery (format: key1=value1 key2=value2)",
        )
        parser.add_argument(
            f"--{prefix}service-discovery-port",
            type=int,
            default=RouterArgs.service_discovery_port,
            help="Port to use for discovered worker pods",
        )
        parser.add_argument(
            f"--{prefix}service-discovery-namespace",
            type=str,
            help="Kubernetes namespace to watch for pods. If not provided, watches all namespaces (requires cluster-wide permissions)",
        )
        parser.add_argument(
            f"--{prefix}prefill-selector",
            type=str,
            nargs="+",
            default={},
            help="Label selector for prefill server pods in PD mode (format: key1=value1 key2=value2)",
        )
        parser.add_argument(
            f"--{prefix}decode-selector",
            type=str,
            nargs="+",
            default={},
            help="Label selector for decode server pods in PD mode (format: key1=value1 key2=value2)",
        )
        parser.add_argument(
            f"--{prefix}vllm-discovery-address",
            type=str,
            default=None,
            help="ZMQ service discovery address for vLLM PD mode (e.g., '0.0.0.0:30001'). "
            "Workers register their HTTP and ZMQ addresses here.",
        )
        parser.add_argument(
            f"--{prefix}kv-connector",
            type=str,
            default=RouterArgs.kv_connector,
            choices=["nixl", "mooncake", "mooncake-v2", "moriio"],
            help="KV connector type for PD disaggregation. 'nixl' (default) uses NIXL's "
            "pull-based KV transfer; 'mooncake' uses Mooncake's push-based protocol "
            "(queries each prefill node's bootstrap server for engine_id per DP rank); "
            "'mooncake-v2' uses vLLM-Ascend MooncakeConnectorV2 in pull mode. "
            "'moriio' uses the MoRI-IO connector (either READ or WRITE modes).",
        )
        # Prometheus configuration
        parser.add_argument(
            f"--{prefix}prometheus-port",
            type=int,
            default=29000,
            help="Port to expose Prometheus metrics. If not specified, Prometheus metrics are disabled",
        )
        parser.add_argument(
            f"--{prefix}prometheus-host",
            type=str,
            default="127.0.0.1",
            help="Host address to bind the Prometheus metrics server",
        )
        parser.add_argument(
            f"--{prefix}worker-metric-label",
            choices=_WORKER_METRIC_LABELS,
            default=RouterArgs.worker_metric_label,
            help="Label registered worker metrics by reusable slot or worker URL",
        )
        parser.add_argument(
            f"--{prefix}request-id-headers",
            type=str,
            nargs="*",
            help="Custom HTTP headers to check for request IDs (e.g., x-request-id x-trace-id). If not specified, uses common defaults.",
        )
        parser.add_argument(
            f"--{prefix}request-timeout-secs",
            type=int,
            default=RouterArgs.request_timeout_secs,
            help="Request timeout in seconds",
        )
        parser.add_argument(
            f"--{prefix}listen-backlog",
            type=int,
            default=RouterArgs.listen_backlog,
            help="listen(2) backlog of the client-facing socket: how many completed connections can wait to be accepted. The kernel caps it at net.core.somaxconn. Raise it for clients that open many connections at once",
        )
        parser.add_argument(
            f"--{prefix}sse-forward-stall-timeout-secs",
            type=int,
            default=RouterArgs.sse_forward_stall_timeout_secs,
            help="Maximum time in seconds for an SSE frame to wait for downstream queue capacity",
        )
        # Retry configuration
        parser.add_argument(
            f"--{prefix}retry-max-retries",
            type=int,
            default=RouterArgs.retry_max_retries,
        )
        parser.add_argument(
            f"--{prefix}retry-initial-backoff-ms",
            type=int,
            default=RouterArgs.retry_initial_backoff_ms,
        )
        parser.add_argument(
            f"--{prefix}retry-max-backoff-ms",
            type=int,
            default=RouterArgs.retry_max_backoff_ms,
        )
        parser.add_argument(
            f"--{prefix}retry-backoff-multiplier",
            type=float,
            default=RouterArgs.retry_backoff_multiplier,
        )
        parser.add_argument(
            f"--{prefix}retry-jitter-factor",
            type=float,
            default=RouterArgs.retry_jitter_factor,
        )
        parser.add_argument(
            f"--{prefix}disable-retries",
            action="store_true",
            help="Disable retries (equivalent to setting retry_max_retries=1)",
        )
        # Circuit breaker configuration
        parser.add_argument(
            f"--{prefix}cb-failure-threshold",
            type=int,
            default=RouterArgs.cb_failure_threshold,
        )
        parser.add_argument(
            f"--{prefix}cb-success-threshold",
            type=int,
            default=RouterArgs.cb_success_threshold,
        )
        parser.add_argument(
            f"--{prefix}cb-timeout-duration-secs",
            type=int,
            default=RouterArgs.cb_timeout_duration_secs,
        )
        parser.add_argument(
            f"--{prefix}cb-window-duration-secs",
            type=int,
            default=RouterArgs.cb_window_duration_secs,
        )
        parser.add_argument(
            f"--{prefix}disable-circuit-breaker",
            action="store_true",
            help="Disable circuit breaker (equivalent to setting cb_failure_threshold to u32::MAX)",
        )
        # Health check configuration
        parser.add_argument(
            f"--{prefix}health-failure-threshold",
            type=int,
            default=RouterArgs.health_failure_threshold,
            help="Number of consecutive health check failures before marking worker unhealthy",
        )
        parser.add_argument(
            f"--{prefix}health-success-threshold",
            type=int,
            default=RouterArgs.health_success_threshold,
            help="Number of consecutive health check successes before marking worker healthy",
        )
        parser.add_argument(
            f"--{prefix}health-check-timeout-secs",
            type=int,
            default=RouterArgs.health_check_timeout_secs,
            help="Timeout in seconds for health check requests",
        )
        parser.add_argument(
            f"--{prefix}health-check-interval-secs",
            type=int,
            default=RouterArgs.health_check_interval_secs,
            help="Interval in seconds between runtime health checks",
        )
        parser.add_argument(
            f"--{prefix}health-check-endpoint",
            type=str,
            default=RouterArgs.health_check_endpoint,
            help="Health check endpoint path",
        )
        parser.add_argument(
            f"--{prefix}worker-canary-interval-secs",
            type=int,
            default=RouterArgs.worker_canary_interval_secs,
            help="Probe idle standalone HTTP workers every N seconds (0 disables canaries)",
        )
        parser.add_argument(
            f"--{prefix}max-concurrent-requests",
            type=int,
            default=RouterArgs.max_concurrent_requests,
            help="Maximum number of concurrent requests allowed (for rate limiting)",
        )
        parser.add_argument(
            f"--{prefix}queue-size",
            type=int,
            default=RouterArgs.queue_size,
            help="Queue size for pending requests when max concurrent limit reached (0 = no queue, return 429 immediately)",
        )
        parser.add_argument(
            f"--{prefix}queue-timeout-secs",
            type=int,
            default=RouterArgs.queue_timeout_secs,
            help="Maximum time (in seconds) a request can wait in queue before timing out",
        )
        parser.add_argument(
            f"--{prefix}rate-limit-tokens-per-second",
            type=int,
            default=RouterArgs.rate_limit_tokens_per_second,
            help="Token bucket refill rate (tokens per second). If not set, defaults to max_concurrent_requests",
        )
        parser.add_argument(
            f"--{prefix}cors-allowed-origins",
            type=str,
            nargs="*",
            default=[],
            help="CORS allowed origins (e.g., http://localhost:3000 https://example.com)",
        )

    @classmethod
    def from_cli_args(
        cls, args: argparse.Namespace, use_router_prefix: bool = False
    ) -> "RouterArgs":
        """
        Create RouterArgs instance from parsed command line arguments.

        Args:
            args: Parsed command line arguments
            use_router_prefix: If True, look for arguments with 'router-' prefix
        """
        prefix = "router_" if use_router_prefix else ""
        cli_args_dict = vars(args)
        args_dict = {}

        for attr in dataclasses.fields(cls):
            # Auto strip prefix from args
            if f"{prefix}{attr.name}" in cli_args_dict:
                args_dict[attr.name] = cli_args_dict[f"{prefix}{attr.name}"]
            elif attr.name in cli_args_dict:
                args_dict[attr.name] = cli_args_dict[attr.name]

        # parse special arguments and remove "--prefill" and "--decode" from cli_args_dict
        args_dict["prefill_urls"] = cls._parse_prefill_urls(
            cli_args_dict.get(f"{prefix}prefill", None)
        )
        args_dict["decode_urls"] = cls._parse_decode_urls(
            cli_args_dict.get(f"{prefix}decode", None)
        )
        args_dict["selector"] = cls._parse_selector(
            cli_args_dict.get(f"{prefix}selector", None)
        )
        args_dict["prefill_selector"] = cls._parse_selector(
            cli_args_dict.get(f"{prefix}prefill_selector", None)
        )
        args_dict["decode_selector"] = cls._parse_selector(
            cli_args_dict.get(f"{prefix}decode_selector", None)
        )

        # Mooncake-specific annotation
        args_dict["bootstrap_port_annotation"] = "vllm.ai/bootstrap-port"

        return cls(**args_dict)

    def _validate_router_args(self):
        if self.pd_bypass_policy is not None:
            limit = self.pd_bypass_d_max_tokens
            if limit is not None and limit < 2:
                raise ValueError("--pd-bypass-d-max-tokens must be at least 2")
            if not 0 < self.pd_bypass_d_max_ratio <= 1:
                raise ValueError("--pd-bypass-d-max-ratio must be in (0, 1]")
            ratio = self.pd_bypass_p_busy_ratio
            if ratio is None and self.pd_bypass_policy != "short_suffix":
                raise ValueError("Load-based bypass requires --pd-bypass-p-busy-ratio")
            if ratio is not None and not 0 <= ratio < float("inf"):
                raise ValueError("--pd-bypass-p-busy-ratio must be finite and >= 0")
        if self.worker_metric_label not in _WORKER_METRIC_LABELS:
            raise ValueError("worker_metric_label must be 'slot' or 'url'")

        if not 1 <= self.listen_backlog <= 2**31 - 1:
            raise ValueError("listen_backlog must be between 1 and 2147483647")
        if self.sse_forward_stall_timeout_secs <= 0:
            raise ValueError("sse_forward_stall_timeout_secs must be > 0")

        if self.kv_aware_session_affinity_ttl_secs is not None and not (
            1 <= self.kv_aware_session_affinity_ttl_secs <= 31_536_000
        ):
            raise ValueError(
                "kv_aware_session_affinity_ttl_secs must be between 1 and 31536000"
            )
        if self.session_affinity in ("hard", "soft") and not (
            1 <= self.session_affinity_ttl_secs <= 31_536_000
        ):
            raise ValueError("session_affinity_ttl_secs must be between 1 and 31536000")
        for field in (
            "prefill_session_affinity_ttl_secs",
            "decode_session_affinity_ttl_secs",
        ):
            ttl = getattr(self, field)
            if ttl is not None and not 1 <= ttl <= 31_536_000:
                raise ValueError(f"{field} must be between 1 and 31536000")

        if not 1 <= self.prefix_preparation_timeout_ms <= 60_000:
            raise ValueError(
                "prefix_preparation_timeout_ms must be between 1 and 60000"
            )

        if self.wasm_middleware_sha256 and not self.wasm_middleware:
            raise ValueError("wasm_middleware_sha256 requires wasm_middleware")

        # Validate configuration based on mode
        if self.vllm_pd_disaggregation:
            # IGW can register workers through POST /workers after startup.
            if not (
                self.enable_igw or self.service_discovery or self.vllm_discovery_address
            ):
                if not self.prefill_urls:
                    raise ValueError("PD disaggregation mode requires --prefill")
                if not self.decode_urls:
                    raise ValueError("PD disaggregation mode requires --decode")

            # Warn about policy usage in PD mode
            if self.prefill_policy and self.decode_policy and self.policy:
                logger.warning(
                    "--prefill-policy and --decode-policy override --policy "
                    "for both stages of the PD router."
                )
            elif self.prefill_policy and not self.decode_policy and self.policy:
                logger.info(
                    f"Using --prefill-policy '{self.prefill_policy}' for prefill nodes "
                    f"and --policy '{self.policy}' for decode nodes."
                )
            elif self.decode_policy and not self.prefill_policy and self.policy:
                logger.info(
                    f"Using --policy '{self.policy}' for prefill nodes "
                    f"and --decode-policy '{self.decode_policy}' for decode nodes."
                )

    @staticmethod
    def _parse_selector(selector_list):
        if not selector_list:
            return {}

        selector = {}
        for item in selector_list:
            if "=" in item:
                key, value = item.split("=", 1)
                selector[key] = value
        return selector

    @staticmethod
    def _parse_prefill_urls(prefill_list):
        """Parse prefill URLs from --prefill arguments.

        Format: --prefill URL [BOOTSTRAP_PORT]
        Example:
            --prefill http://prefill1:8080 9000  # With bootstrap port
            --prefill http://prefill2:8080 none  # Explicitly no bootstrap port
            --prefill http://prefill3:8080       # Defaults to no bootstrap port
        """
        if not prefill_list:
            return []

        prefill_urls = []
        for prefill_args in prefill_list:
            url = prefill_args[0]

            # Handle optional bootstrap port
            if len(prefill_args) >= 2:
                bootstrap_port_str = prefill_args[1]
                # Handle 'none' as None
                if bootstrap_port_str.lower() == "none":
                    bootstrap_port = None
                else:
                    try:
                        bootstrap_port = int(bootstrap_port_str)
                    except ValueError:
                        raise ValueError(
                            f"Invalid bootstrap port: {bootstrap_port_str}. Must be a number or 'none'"
                        )
            else:
                # No bootstrap port specified, default to None
                bootstrap_port = None

            prefill_urls.append((url, bootstrap_port))

        return prefill_urls

    @staticmethod
    def _parse_decode_urls(decode_list):
        """Parse decode URLs from --decode arguments.

        Format: --decode URL
        Example: --decode http://decode1:8081 --decode http://decode2:8081
        """
        if not decode_list:
            return []

        # decode_list is a list of single-element lists due to nargs=1
        return [url[0] for url in decode_list]
