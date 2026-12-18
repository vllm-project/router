# Kubernetes Pod discovery

> **Upgrade note:** Previously, a Pod matching both P/D selectors fell through into the prefill pool. It is now excluded from both pools with a warning log. Before upgrading, audit both selectors together—for example, `app=vllm` for prefill alongside `app=vllm role=decode` for decode will exclude every decode Pod and can leave the decode pool empty.

## Deploy a pool

Create the `inference` namespace, apply [rbac.yaml](https://www.google.com/search?q=rbac.yaml), and set `spec.template.spec.serviceAccountName: router` on your Router Deployment. The sample `Role` only grants `list` and `watch` on Pods in that namespace. Keep `--service-discovery-namespace` set—omitting it watches all namespaces and requires cluster-wide RBAC. Because the router trusts Pod labels and connects directly to Pod IPs, restrict who can create or relabel Pods in that namespace.

On each **worker** Deployment's Pod template, assign a distinct `role` label, make sure the readiness probe reflects whether the engine can actually serve that role, and allow traffic from the router to the container port:

```
spec:
  template:
    metadata:
      labels:
        app: vllm
        pool: chat
        role: regular
    spec:
      containers:
        - name: engine
          readinessProbe:
            httpGet:
              path: /health
              port: 8000
```

Start the router for a regular worker pool:

```
vllm-router --service-discovery --service-discovery-namespace inference \
  --service-discovery-port 8000 --selector app=vllm pool=chat role=regular
```

For disaggregated serving, deploy compatible prefill and decode engines with `role: prefill` and `role: decode`, then pass both selectors:

```
vllm-router --vllm-pd-disaggregation --service-discovery \
  --service-discovery-namespace inference --service-discovery-port 8000 \
  --prefill-selector app=vllm pool=chat role=prefill \
  --decode-selector app=vllm pool=chat role=decode
```

A non-empty selector requires all of its `key=value` pairs to match, while an empty selector matches nothing. Regular mode only evaluates `--selector`, and P/D mode only evaluates `--prefill-selector` and `--decode-selector`. The label names above are examples—here `pool=chat` groups compatible engines and `role` identifies their serving role.

Pod discovery does not have an encode selector. Give encoder Pods a distinct label such as `role=encode` so they stay outside all three selectors (a broad selector like `app=vllm` alone would accidentally pick up encoders). For separate E/P/D serving, use the native router's [static E/P/D setup](https://www.google.com/search?q=..%2Fepd.md%23separate-prefill-and-decode) with static `--prefill` / `--decode` URLs and `encoder_urls` in `--epd-config` instead of the discovery flags above.

## Identity and registration

| Input | Meaning |
| --- | --- |
| Namespace and name | Lookup key for a Pod. The Pod UID distinguishes replacements, so a delayed delete from an older UID cannot evict the new Pod. |
| Pod IP and configured port | One HTTP endpoint per Pod, targeting the container's listening port directly (independent of any Service). If two eligible Pods temporarily report the same IP, the current owner keeps the endpoint until it becomes ineligible. |
| Role | A Pod must match exactly one role selector. Relabeling only changes how the router classifies the Pod; it does not reconfigure the engine itself. |
| Model | Use separate selectors and pools per served model. The watcher does not infer model names from labels or check model compatibility. |
| DP rank | In P/D mode, registration reads the DP size from engine metrics (with a configured fallback). Expanded ranks such as `http://10.0.0.8:8000@0` and `@1` share one base endpoint and are removed together. |
| Prefill annotation | Optional `vllm.ai/bootstrap-port` (`u16`) read at registration time. Updating only this annotation leaves the existing registration in place. Ignored on decode Pods. |

The router tracks Pods by `namespace/name` and uses the UID to identify the current incarnation, storing the role and DP ranks for that registration. Duplicate watch events for the same eligible Pod are a no-op. Note that a Pod UID survives container restarts, so do not assume KV cache state is still valid just because the UID, IP, or rank did not change. Keep manual and discovered worker addresses disjoint. When `--service-discovery` is disabled, static URLs and manual registration work without Kubernetes credentials.

## Lifecycle and rollout

| Event | Result after reconciliation |
| --- | --- |
| Running, `Ready=True`, valid IP, not terminating, and matches one role | Eligible and registered if it owns the endpoint. Backend health checks and routing policy still govern traffic selection. |
| Registration fails | Not recorded as registered. Retried on the next relevant watch update or full relist (there is no separate retry timer). |
| Backend becomes unhealthy | Health checks can take a registered worker out of rotation, but passing HTTP health checks cannot override lost Pod eligibility. |
| Unready, terminating, deleted, unmatched, or matches both roles | Removed from the pool if it owns the endpoint, allowing another eligible Pod on that IP to take over. |
| UID, endpoint, or role changes | Old registration is removed before adding the replacement. If the new add fails, the stale role is not restored. |
| Watch reset | Stages a fresh list until `InitDone`, so an interrupted relist will not drop existing workers (membership stays at the last committed state during an API outage). |

To drain a worker, mark the Pod unready and wait for all of its ranks to disappear from `GET /workers` on every router. Once removed, the router stops sending new requests to that worker, though in-flight requests continue until they finish—the router does not wait for streams to drain or migrate them, so keep the engine alive long enough for active requests to complete.

For a staged rollout, label existing workers first, then narrow the selectors on **all** routers before introducing a new role, checking `GET /workers` for the expected URLs, role counts, and ranks after each step. To change an engine's role, mark the Pod unready, wait for it to disappear from `/workers`, reconfigure the engine, and then relabel it and mark it Ready again. Keep spare capacity in each required pool during the rollout.
