# Kubernetes Pod discovery

> **Upgrade note** — Choose one discovery source per P/D router before upgrading. Router now rejects `--service-discovery` (Kubernetes) together with `--vllm-discovery-address` (vLLM ZMQ). Keep the Kubernetes flag for Pod-based rollouts, or keep the ZMQ address for workers that register themselves.
>
> Check both P/D selectors. Router rejects identical non-empty selectors at startup, even when the labels are listed in a different order. If distinct selectors can overlap, Router warns once at startup. Kubernetes discovery logs each Pod that matches both and excludes it from both roles, even when unready. Previously, a Ready Pod matching both entered the prefill pool.
>
> For example, `app=vllm` for prefill alongside `app=vllm role=decode` for decode excludes every decode Pod and can leave the decode pool empty. Use a shared key with different values such as `role=prefill` and `role=decode`.

## Deploy a pool

From the repository root, create the `inference` namespace if needed and apply the [worker discovery RBAC example](../../scripts/k8s/worker-discovery-rbac.yaml).

```bash
kubectl create namespace inference
kubectl apply -f scripts/k8s/worker-discovery-rbac.yaml
```

Set `spec.template.spec.serviceAccountName: router` on your Router Deployment in `inference`. The sample `Role` only grants `list` and `watch` on Pods in that namespace. Keep `--service-discovery-namespace` set—omitting it watches all namespaces and requires cluster-wide RBAC. Because the router trusts Pod labels and connects directly to Pod IPs, restrict who can create or relabel Pods in that namespace.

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
vllm-router --host 0.0.0.0 --service-discovery --service-discovery-namespace inference \
  --service-discovery-port 8000 --selector app=vllm pool=chat role=regular
```

For disaggregated serving, deploy compatible prefill and decode engines with `role: prefill` and `role: decode`, then pass both selectors:

```
vllm-router --host 0.0.0.0 --vllm-pd-disaggregation --service-discovery \
  --service-discovery-namespace inference --service-discovery-port 8000 \
  --prefill-selector app=vllm pool=chat role=prefill \
  --decode-selector app=vllm pool=chat role=decode
```

A non-empty selector requires all of its `key=value` pairs to match, while an empty selector matches nothing. Regular mode only evaluates `--selector`, and P/D mode only evaluates `--prefill-selector` and `--decode-selector`. The label names above are examples—here `pool=chat` groups compatible engines and `role` identifies their serving role.

Pod discovery does not have an encode selector. Give encoder Pods a distinct label such as `role=encode` so they stay outside all three selectors (a broad selector like `app=vllm` alone would accidentally pick up encoders). For separate E/P/D serving, use the native router's [static E/P/D setup](../epd.md#separate-prefill-and-decode) with static `--prefill` / `--decode` URLs and `encoder_urls` in `--epd-config` instead of the discovery flags above.

## Identity and registration

| Input | Meaning |
| --- | --- |
| Namespace and name | Lookup key for a Pod. The Pod UID distinguishes replacements, so a delayed delete from an older UID cannot evict the new Pod. |
| Pod IP and configured port | One HTTP endpoint per Pod, targeting the container's listening port directly (independent of any Service). If two eligible Pods temporarily report the same IP, the current owner keeps the endpoint until it becomes ineligible. |
| Role | A Pod must match exactly one role selector. Relabeling only changes how the router classifies the Pod; it does not reconfigure the engine itself. |
| Model | Use separate selectors and pools per served model. The watcher does not infer model names from labels or check model compatibility. |
| DP rank | In P/D mode, registration reads the DP size from engine metrics (with a configured fallback). Expanded ranks such as `http://10.0.0.8:8000@0` and `@1` share one base endpoint and are removed together. |
| Prefill annotation | Optional `vllm.ai/bootstrap-port` (`u16`) read at registration time. Updating only this annotation leaves the existing registration in place. Ignored on decode Pods. |

The router tracks Pods by `namespace/name` and uses the UID to identify the current incarnation, storing the role and base URL for that registration. The worker registry indexes the ranks at that URL. Duplicate watch events for the same eligible Pod are a no-op. Note that a Pod UID survives container restarts, so do not assume KV cache state is still valid just because the UID, IP, or rank did not change. When `--service-discovery` is disabled, static URLs and manual registration work without Kubernetes credentials.

**Keep each base URL and all of its DP ranks under one registration source.** Static `--prefill` and `--decode` URLs and manually registered workers can use different endpoints alongside Kubernetes discovery. In P/D mode, if the base URL or any rank is already registered, Router rejects the Pod registration, even if the role or detected DP size differs. The watcher does not track a failed add for removal. The existing worker can still receive traffic after the Pod becomes unready or matches both selectors.

For example, if a static P/D worker falls back to DP size 1 while `/metrics` is unavailable, a later Pod update reporting two engines cannot add `@0` and `@1` alongside it. This check compares URL strings after stripping the rank suffix. It does not resolve DNS aliases or protect against a later direct replacement in the registry.

For manual P/D registration, use the Rust methods `add_prefill_server` and `add_decode_server`. In single-router P/D mode, `POST /workers` rejects generic worker registrations.

In regular mode, Router checks individual ranks. With `--intra-node-data-parallel-size 2`, discovery can skip a static `@0` and add `@1` at the same base URL. If the Pod then becomes unready, removing the base URL can remove **both** ranks, including the static one.

## Lifecycle and rollout

| Event | Result after reconciliation |
| --- | --- |
| Running, `Ready=True`, valid IP, not terminating, and matches one role | Eligible and registered if it owns the endpoint. Backend health checks and routing policy still govern traffic selection. |
| Registration fails | Not recorded as registered. Retried on the next relevant watch update or full relist (there is no separate retry timer). |
| Backend becomes unhealthy | Health checks can take a registered worker out of rotation, but passing HTTP health checks cannot override lost Pod eligibility. |
| Unready, terminating, deleted, unmatched, or matches both roles | Removed from the pool if it owns the endpoint, allowing another eligible Pod on that IP to take over. |
| Eligible replacement with a new UID, endpoint, or role | Old registration is removed before adding the replacement. If the new add fails, the stale role is not restored. |
| Watch reset | Stages a fresh list until `InitDone`, so an interrupted relist will not drop existing workers (membership stays at the last committed state during an API outage). |

For a same-name replacement, the live watch assumes `Delete` for the old UID precedes `Apply` for the new UID. UIDs identify Pods but do not tell the router which event is newer. An ineligible `Apply` with a different UID cannot evict the registered Pod. If the old `Delete` is missed and the replacement matches both roles, the old endpoint can still receive traffic until the delete arrives or a full relist completes.

### Draining and rolling out Kubernetes workers

These steps apply to Kubernetes Pod discovery. Native vLLM ZMQ discovery selects workers from a separate registry. On older routers running both modes, a worker can disappear from `GET /workers` and still receive requests through ZMQ. Switch every router to Kubernetes discovery alone before relying on this procedure.

To drain a worker, mark the Pod unready and wait for all of its ranks to disappear from `GET /workers` on every router. This confirms removal from new worker selections. In-flight requests may still be running, so keep the engine alive until they finish. Router does not wait for streams to drain or migrate them.

For a staged rollout, label existing workers first, then narrow the selectors on **all** routers before introducing a new role, checking `GET /workers` for the expected URLs, role counts, and ranks after each step. To change an engine's role, mark the Pod unready, wait for it to disappear from `/workers`, reconfigure the engine, and then relabel it and mark it Ready again. Keep spare capacity in each required pool during the rollout.
