# Advisory PR review score

Score the reviewed revision only on explicit request and after completing the
normal review. Report blockers and the review verdict independently of the
score.

For AI-assisted changes, the score is required by the
[contributor submission gate](../../precheck-pr/SKILL.md#independent-review-gate-for-ai-assisted-changes).
The score is advisory in maintainer review. Maintainers assess merge readiness
under the repository's review and CI requirements.

## Dimensions

| Dimension | Weight | Evidence to assess |
| --- | ---: | --- |
| Scope and intent | 15 | The user or operator outcome is clear, and changes to routing, configuration, or deployment surfaces support it without unrelated scope. |
| Correctness and safety | 25 | Changed paths preserve applicable routing and API contracts, including worker eligibility, load accounting and cleanup, retries and streaming, P/D handoff, or backend compatibility. |
| Validation | 20 | Targeted Rust or Python regression tests exercise the changed behavior and relevant failure paths. Use CI and runtime checks that apply to the pinned revision. |
| Claim evidence | 30 | Material claims about behavior at scale, performance, accuracy, or backend support have traceable measurements or artifacts that match the stated scope. |
| Simplicity | 10 | Clear ownership of state, small interfaces, and reuse of existing routing or configuration logic where it fits. |

For performance claims, look for comparable base and head revisions, worker
and connector configuration, hardware and model, and a workload that states
the request mix and concurrency. Check that the reported metric supports the
claim, with repeated trials or tail metrics where variability matters. For
backend support claims, look for results from the claimed transport and hardware.

## Rating

- **3** — Evidence supports the applicable checks.
- **2** — Evidence supports the main checks with a bounded gap.
- **1** — Partial evidence leaves a material gap or inconsistency.
- **0** — Usable evidence is absent or a material contract violation is confirmed.

Use `N/A` only when a dimension falls outside the PR's scope. Missing, failed,
pending, or inaccessible evidence for an applicable dimension lowers its rating.
Count each gap in the dimension it primarily affects. Identify which evidence
came from the contributor, CI, and checks performed during the review.

For example, a routing PR that claims higher throughput with only a head-side
run and no usable baseline has an evidence gap. Rate Claim evidence on what the
available results support and keep it in the denominator.

## Reporting

Calculate `100 * sum(weight * rating) / (3 * sum(applicable weights))` and round
to the nearest integer, with halves rounded up. Exclude `N/A` weights from the
denominator.

Withhold the total if the review snapshot is stale or the available diff omits
a material part of the change. Say what prevented scoring. Otherwise, report
the base and head SHAs, the total out of 100, the applicable ratings with brief
evidence, any `N/A` dimensions, and the highest-priority remaining action.
