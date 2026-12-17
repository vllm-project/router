# Kubernetes Pod discovery

**Upgrade note.** A Pod matching both P/D selectors previously entered the
prefill pool. It now leaves both pools and the router logs a warning. Before
upgrading, check both selectors together. For example, `app=vllm` for prefill
and `app=vllm role=decode` for decode exclude every matching decode Pod.
An empty role pool can interrupt service.

## Deploy a pool

Create the `inference` namespace, apply [rbac.yaml](rbac.yaml), and set
`spec.template.spec.serviceAccountName: router` on the Router Deployment
in that namespace. The Role grants only `list` and `watch` on Pods.
Keep the namespace flag below. Omitting it watches all namespaces and requires
cluster-wide permissions. Restrict who can create or relabel Pods in scope.
The router trusts the labels and connects directly to Pod IPs.

Set these fields on the **worker** Deployment's Pod template. Use a distinct
role value per Deployment. The probe must reflect the engine's readiness to
serve that role. Allow traffic from the router to the actual container port.

```yaml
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

Start the router for regular workers with the following arguments.

```sh
vllm-router --service-discovery --service-discovery-namespace inference \
  --service-discovery-port 8000 --selector app=vllm pool=chat role=regular
```

For disaggregated serving, deploy compatible prefill and decode engines
with `role: prefill` and `role: decode` respectively. Start the router with
both selectors.

```sh
vllm-router --vllm-pd-disaggregation --service-discovery \
  --service-discovery-namespace inference --service-discovery-port 8000 \
  --prefill-selector app=vllm pool=chat role=prefill \
  --decode-selector app=vllm pool=chat role=decode
```

Each nonempty selector requires all of its key/value pairs. An empty selector
matches nothing. Regular mode uses only the regular selector. P/D mode uses
only the two role selectors. The label names above are examples. For instance,
`pool=chat` groups compatible engines and `role` selects their function.

Give encoders a distinct label such as `role=encode` and keep them outside
all three selectors. A broad selector such as `app=vllm` alone can admit an
encoder. Pod discovery has no encode selector. For separate E/P/D serving,
follow the native router's [static E/P/D setup](../epd.md#separate-prefill-and-decode).
Supply static `--prefill` and `--decode` URLs and set `encoder_urls` in
`--epd-config`. Keep that setup separate from the discovery commands above.

## Identity and registration

| Input | Meaning |
| --- | --- |
| Namespace and name | Lookup key for a Pod. The UID distinguishes replacements. A late delete with a different UID cannot remove the replacement. |
| Pod IP and configured port | One HTTP endpoint per Pod. The port is the listening port, independent of any Service. A current eligible owner keeps its address while claims overlap. |
| Role | Exactly one matching role qualifies. Relabeling changes routing eligibility, never the engine's capabilities. |
| Model | Use separate selectors and compatible pools per served model. The watcher does not assign a model from a label or validate model compatibility. |
| DP rank | P/D registration discovers the DP size from engine metrics with a configured fallback. Expanded ranks such as `http://10.0.0.8:8000@0` and `@1` share the base endpoint and retire together. |
| Prefill annotation | Registration reads the optional `vllm.ai/bootstrap-port` as a u16. Changing only this annotation leaves the existing registration in place. Decode ignores it. |

Track a Pod by namespace and name, and use its UID to identify the current
incarnation. The role and ranks describe the registration for that incarnation.
Repeated observations of the same eligible Pod retain the registration.
The Pod UID can survive an engine restart. Never infer KV validity from
an unchanged Pod UID, address or rank. Keep manual and discovered addresses
disjoint. With discovery disabled, static URLs and manual registration
continue to work without Kubernetes credentials.

## Lifecycle and rollout

| Event | Result after successful reconciliation |
| --- | --- |
| Running, Ready=True, valid IP, no deletion timestamp and one matching role | Eligible. The elected owner is registered. Backend health and routing policy still govern selection. |
| Registration fails | No successful registration is recorded. A subsequent relevant update or complete relist can retry. There is no independent retry deadline. |
| Backend becomes unhealthy | Health checks can exclude a registered worker. HTTP health alone cannot override lost Pod eligibility. |
| Readiness lost, terminating, deleted, unmatched or ambiguous | Withdraw the claim and retire its registration if owned. Another eligible claimant can take over. |
| UID, endpoint or role changes | Retire the old registration before adding the replacement. Failure to add does not restore the stale role. |
| Watch reset | Stage a new list until InitDone. An interrupted list cannot retire missing workers. The last committed membership may be stale during an outage. |

To drain a worker, make the Pod unready and wait for all its ranks to
disappear from `GET /workers` on every router. Withdrawal stops new selections
after removal. Already selected requests may still execute. The router does
not wait for streams to drain or migrate them. Keep the old backend alive
long enough for existing requests to finish.

For a partial rollout, label existing workers first, then narrow selectors
on **all** routers before introducing another role. Check `GET /workers`
for the expected URLs, role counts and ranks after each step. For an engine
role change, mark it unready, wait for removal, reconfigure it, then publish
the new role and readiness. Keep spare capacity in each required pool.
