from typing import Optional

from vllm_router.router_args import RouterArgs
from vllm_router_rs import PolicyType
from vllm_router_rs import Router as _Router


def policy_from_str(policy_str: Optional[str]) -> PolicyType:
    """Convert policy string to PolicyType enum."""
    if policy_str is None:
        return None
    policy_map = {
        "random": PolicyType.Random,
        "round_robin": PolicyType.RoundRobin,
        "cache_aware": PolicyType.CacheAware,
        "kv_aware": PolicyType.KvAware,
        "power_of_two": PolicyType.PowerOfTwo,
        "consistent_hash": PolicyType.ConsistentHash,
        "sticky_least_loaded": PolicyType.StickyLeastLoaded,
        "least_load": PolicyType.LeastLoad,
    }
    return policy_map[policy_str]


class Router:
    """
    A high-performance router for distributing requests across worker nodes.

    Args:
        worker_urls: List of URLs for worker nodes that will handle requests. Each URL should include
            the protocol, host, and port (e.g., ['http://worker1:8000', 'http://worker2:8000'])
        policy: Load balancing policy to use. Options:
            - PolicyType.Random: Randomly select workers
            - PolicyType.RoundRobin: Distribute requests in round-robin fashion
            - PolicyType.CacheAware: Distribute requests based on cache state and load balance
            - PolicyType.KvAware: KV/load selection, with stage-specific load profiles in PD mode
            - PolicyType.PowerOfTwo: Select best of two random workers based on load (PD mode only)
        host: Host address to bind the router server. Default: '127.0.0.1'
        port: Port number to bind the router server. Default: 3001
        worker_startup_timeout_secs: Timeout in seconds for worker startup. Default: 300
        worker_startup_check_interval: Interval in seconds between checks for worker initialization. Default: 10
        cache_threshold: Cache threshold (0.0-1.0) for cache-aware routing. Routes to cached worker
            if the match rate exceeds threshold, otherwise routes to the worker with the smallest
            tree. Default: 0.5
        balance_abs_threshold: Load balancing is triggered when (max_load - min_load) > abs_threshold
            AND max_load > min_load * rel_threshold. Otherwise, use cache aware. Default: 32
        balance_rel_threshold: Load balancing is triggered when (max_load - min_load) > abs_threshold
            AND max_load > min_load * rel_threshold. Otherwise, use cache aware. Default: 1.0001
        eviction_interval_secs: Interval in seconds between cache eviction operations in cache-aware
            routing. Default: 60
        max_payload_size: Maximum payload size in bytes. Default: 256MB
        max_tree_size: Character budget per worker per model for cache-aware routing. Default: 2^25
        intra_node_data_parallel_size: Data parallel size for DP-aware routing (automatically enabled when > 1). Default: 1
        enable_igw: Enable IGW (Inference-Gateway) mode for multi-model support. When enabled,
            the router can manage multiple models simultaneously with per-model load balancing
            policies. Default: False
        api_key: API key for authorization with workers. Required when using data parallel routing (intra_node_data_parallel_size > 1).
            Default: None
        allow_plaintext_grpc_worker_auth: Allow the worker API key on configured plaintext
            gRPC transports. Default: False
        log_dir: Directory to store log files. If None, logs are only output to console. Default: None
        log_level: Logging level. Options: 'debug', 'info', 'warning', 'error', 'critical'.
        service_discovery: Enable Kubernetes service discovery. When enabled, the router will
            automatically discover worker pods based on the selector. Default: False
        selector: Dictionary mapping of label keys to values for Kubernetes pod selection.
            Example: {"app": "vllm-worker"}. Default: {}
        service_discovery_port: Port to use for service discovery. The router will generate
            worker URLs using this port. Default: 80
        service_discovery_namespace: Kubernetes namespace to watch for pods. If not provided,
            watches pods across all namespaces (requires cluster-wide permissions). Default: None
        prefill_selector: Dictionary mapping of label keys to values for Kubernetes pod selection
            for prefill servers (PD mode only). Default: {}
        decode_selector: Dictionary mapping of label keys to values for Kubernetes pod selection
            for decode servers (PD mode only). Default: {}
        prometheus_port: Prometheus port. None uses 29000. The port must be positive.
        prometheus_host: Prometheus bind address. None uses 127.0.0.1.
        worker_metric_label: Label registered workers by "slot" (default) or "url".
        vllm_pd_disaggregation: Enable vLLM PD (Prefill-Decode) disaggregated mode. Default: False
        prefill_urls: List of (url, bootstrap_port) tuples for prefill servers (PD mode only)
        decode_urls: List of URLs for decode servers (PD mode only)
        prefill_policy: Prefill policy for the PD router, including IGW mode.
            If not specified, uses the main policy. Default: None
        decode_policy: Decode policy for the PD router, including IGW mode.
            If not specified, uses the main policy. Default: None
        router_temperature: Softmax temperature for kv_aware. Default: 0.0
        kv_penalty_host: Host-tier transfer credit for kv_aware. Default: 0.8
        kv_penalty_external: External-tier transfer credit for kv_aware. Default: 0.6
        kv_penalty_disk: Disk-tier transfer credit for kv_aware. Default: 0.3
        kv_aware_session_affinity_ttl_secs: Idle TTL in seconds for kv_aware session
            affinity (1-31536000). None disables affinity. Default: None
        kv_aware_completion_history: Use bounded prefix history to break eligible
            Regular kv_aware ties. Default: False
        session_affinity: 'off', 'hard', or 'soft'. 'hard' pins a session to the
            worker that served it. 'soft' keeps that pin while its load is below
            the pool fair share. In P/D it sets both stage pins. Default: 'off'
        session_affinity_ttl_secs: Idle seconds before a hard or soft session pin
            is forgotten (1-31536000). Default: 7200
        prefill_session_affinity: P/D prefill pin, 'off', 'hard', or 'soft'. None
            inherits session_affinity. Ignored with a warning without
            --vllm-pd-disaggregation or --enable-igw. Default: None
        decode_session_affinity: P/D decode pin, 'off', 'hard', or 'soft'. None
            inherits session_affinity. Ignored with a warning without
            --vllm-pd-disaggregation or --enable-igw. Default: None
        prefill_session_affinity_ttl_secs: Idle seconds for the P/D prefill pin
            (1-31536000). None inherits session_affinity_ttl_secs. Default: None
        decode_session_affinity_ttl_secs: Idle seconds for the P/D decode pin
            (1-31536000). None inherits session_affinity_ttl_secs. Default: None
        least_load_signal: What least_load ranks P/D prefill candidates by,
            'requests' or 'tokens'. 'tokens' needs --vllm-pd-disaggregation with
            a least_load prefill policy. Default: 'requests'
        session_affinity_parent_header: Request header naming a new session's
            parent session id. A new session whose parent holds a live session
            pin goes to the parent's worker. Default: None
        prefix_preparation_timeout_ms: Milliseconds to wait for HTTP workers to
            prepare token IDs for cache_aware and kv_aware (1-60000). Default: 1000
        pd_kv_events: Static prefill KV sources as URL=ENDPOINT[,ENDPOINT...],
            one entry per worker. Endpoints are ordered by DP rank; block size is 16.
            Requires PD mode and a kv_aware prefill policy. Default: []
        request_id_headers: List of HTTP headers to check for request IDs. If not specified,
            uses common defaults: ['x-request-id', 'x-correlation-id', 'x-trace-id', 'request-id'].
            Example: ['x-my-request-id', 'x-custom-trace-id']. Default: None
        bootstrap_port_annotation: Kubernetes annotation name for bootstrap port (PD mode).
            Default: 'vllm.ai/bootstrap-port'
        request_timeout_secs: Request timeout in seconds. Default: 1800
        listen_backlog: listen(2) backlog of the client-facing socket; the kernel caps it
            at net.core.somaxconn. Default: 128
        sse_forward_stall_timeout_secs: Maximum wait in seconds for downstream SSE
            queue capacity in the Rust router. Default: 120
        max_concurrent_requests: Maximum number of concurrent requests allowed for rate limiting. Default: 256
        queue_size: Queue size for pending requests when max concurrent limit reached (0 = no queue, return 429 immediately). Default: 100
        queue_timeout_secs: Maximum time (in seconds) a request can wait in queue before timing out. Default: 60
        rate_limit_tokens_per_second: Token bucket refill rate (tokens per second). If not set, defaults to max_concurrent_requests. Default: None
        cors_allowed_origins: List of allowed origins for CORS. Empty list allows all origins. Default: []
        health_failure_threshold: Number of consecutive health check failures before marking worker unhealthy. Default: 3
        health_success_threshold: Number of consecutive health check successes before marking worker healthy. Default: 2
        health_check_timeout_secs: Timeout in seconds for health check requests. Default: 5
        health_check_interval_secs: Interval in seconds between runtime health checks. Default: 60
        health_check_endpoint: Health check endpoint path. Default: '/health'
        worker_canary_interval_secs: Idle worker generation probe interval. Default: 0 (disabled)
        enable_program_scheduling: Enable Program-level scheduling with verified exact counts and estimation fallback. Default: False
        program_scheduling_config_json: Optional JSON object overriding Program-level scheduling defaults.
            Requires enable_program_scheduling. Use {"token_count_mode":"estimated"}
            for compatible byte-estimated counts; HTTP chat tokenization requires a separate
            exact_text_endpoints opt-in. Default: None
        epd_config: Optional JSON encoder orchestration for E+PD or E/P/D routing.
            Rust gRPC EPD with Prompt.Media needs vLLM 0.36.0 or later. Default: None
    """

    def __init__(self, router: Optional[_Router] = None, **kwargs):
        """Initialize Router either from a _Router instance or keyword arguments.

        Args:
            router: Optional _Router instance. If provided, kwargs are ignored.
            **kwargs: Keyword arguments to pass to _Router constructor if router is None.
        """
        if router is not None:
            self._router = router
        else:
            # Create _Router from kwargs
            self._router = _Router(**kwargs)

    @staticmethod
    def from_args(args: RouterArgs) -> "Router":
        """Create a router from a RouterArgs instance."""

        args_dict = vars(args)
        # Convert RouterArgs to _Router parameters
        args_dict["worker_urls"] = (
            []
            if args_dict["service_discovery"] or args_dict["vllm_pd_disaggregation"]
            else args_dict["worker_urls"]
        )
        args_dict["policy"] = policy_from_str(args_dict["policy"])
        args_dict["prefill_urls"] = (
            args_dict["prefill_urls"] if args_dict["vllm_pd_disaggregation"] else None
        )
        args_dict["decode_urls"] = (
            args_dict["decode_urls"] if args_dict["vllm_pd_disaggregation"] else None
        )
        args_dict["prefill_policy"] = policy_from_str(args_dict["prefill_policy"])
        args_dict["decode_policy"] = policy_from_str(args_dict["decode_policy"])

        # remove mini_lb parameter
        args_dict.pop("mini_lb")

        return Router(router=_Router(**args_dict))

    def start(self) -> None:
        """Start the router server.

        This method blocks until the server is shut down.
        """
        self._router.start()
