# Buildkite CI/CD Configuration

This directory contains the Buildkite pipeline configurations for the vLLM Router project.

Formatting, Clippy, Black, Ruff, and spelling are not Buildkite jobs. They run
from [`.pre-commit-config.yaml`](../.pre-commit-config.yaml) locally and in the
GitHub Actions `pre-commit` workflow:

```bash
pip install pre-commit && pre-commit install
```

## Pipeline Files

`pipeline.yml` runs a lightweight CPU bootstrap, following
[vllm-omni's diff-aware bootstrap](https://github.com/vllm-project/vllm-omni/blob/main/.buildkite/common/scripts/upload_pipeline.py).
When every changed path is under `docs/`, ends in `.md`, or is
`mkdocs.yml`, it succeeds without uploading build or test jobs. This includes
documentation additions and deletions. Mixed code/documentation changes run CI.
For PRs (including `merge-test`), the bootstrap fetches the target branch and
compares its merge base with `HEAD`. Merge queues compare against Buildkite's
recorded queue base commit. Default-branch pushes always run full CI because
the bootstrap has no verified pre-push SHA to compare the complete push range.
It does not fall back to `HEAD^1`, which could miss earlier code changes in a
multi-commit push. Skipping post-merge pushes requires a verified push range
from the webhook before it can be enabled safely.
Renames include both the old and new paths. Empty or unresolved diffs run CI.
Scheduled builds and `NIGHTLY=1` always run CI.
PR labels `ready`, `merge-test`, and `nightly-test` do not override docs-only
skipping; they select test levels only when the full pipeline is uploaded.
GitHub Actions quality/security checks and release publishing
remain enabled. Unlike Omni, pytest skip-mark changes do not qualify.

Otherwise the bootstrap uploads `bootstrap-upload-steps.yml`, which builds the release
binary and wheel, pushes the NVIDIA CI image, then uploads L1, L2, and L3.
Those uploads depend on the build step, not on each other. Jobs in each uploaded file depend on that upload step. The L1 and L3 NVIDIA P/D jobs, the L1 hybrid KV-aware job, and the L3 gRPC perf job also wait for `image-build`. `NIGHTLY=1` on this test pipeline selects tests. `NIGHTLY=1`
on `release-pipeline.yml` (the `router-release` pipeline) publishes images.

| File | Level | When it is uploaded | What runs |
| --- | --- | --- | --- |
| `test-ready.yml` | L1 ready | non-default branch labeled `ready` | Rust and Python unit/integration tests, CPU mock KV reliability, HTTP and gRPC P/D smokes on 2× L4 each, and one hybrid KV-aware job running Qwen3.5-4B and DeepSeek V4 tiny sequentially on 1× H100 (`ROCM_ONLY != 1` on the GPU jobs) |
| `test-merge.yml` | L2 merge | default branch (except `NIGHTLY=1`), its merge queue, or any other branch labeled `merge-test` | one-mode xGMI smoke and RDMA `SMOKE_ONLY` |
| `test-nightly.yml` | L3 nightly | default branch with `NIGHTLY=1`, or any other branch labeled `nightly-test` | Rust and Python unit/integration tests and CPU mock KV reliability (skipped when the PR also has `ready`), full NVIDIA GSM8K (`ROCM_ONLY != 1`), gRPC prefix-KV perf on 2× H100 (`ROCM_ONLY != 1`), router_policy TraceLab merged c8 / AgentX PD c8 on 4× L4 (`ROCM_ONLY != 1`), CPU L1 prefix-encoding perf with the shared Qwen3-4B tokenizer and Rust gRPC mock (8 selected on/off waves; no GPU or image-build dependency), full xGMI matrix, full RDMA |
| `release-pipeline.yml` | release | tag / release pipeline | wheels and images only |

A pull request labeled `ready` uploads `test-ready.yml`, including forks,
unless the bootstrap skips it as documentation-only. The same exception applies
to `merge-test` and merge-queue L2 uploads. Default-branch push L2 uploads
remain enabled.
`test-merge.yml` has no per-job `if`. In `test-ready.yml` and `test-nightly.yml`, a job whose gate is narrower than the upload keeps its own `if`.

The ready uploader can omit PR jobs with `source_file_dependencies`
when no changed path matches. Entries are exact file paths or directory prefixes
ending in `/`. The single-H100 hybrid KV-aware smoke matches the KV index,
routing policies, worker and backend code, Router configuration and entry points,
the vLLM/CUDA runtime defined in `docker/Dockerfile.ci`, and the hybrid test harness.
The two L4 ready smokes match Router source, the CI
image inputs, and their respective test files and helpers. The L4 image inputs
include `docker/Dockerfile.ci`, `.buildkite/ci_apt_packages.conf`, and
`.buildkite/scripts/install_packages.sh`. The gRPC ready smoke also matches
`Cargo.toml` and `Cargo.lock` to cover protocol dependency changes. Other
Buildkite files and `.cargo/` do not trigger these L4 ready jobs on their own.

Changes limited to `.buildkite/`, `.cargo/`, `Cargo.toml`, `Cargo.lock`,
`pytest.ini`, standalone Rust integration tests, or Python unit tests skip the
H100 smoke. Scheduled builds, `NIGHTLY=1` builds, and builds with an empty or
unresolved PR diff keep all jobs eligible.

GPU machine presets are in [`ci_mirror_hardwares.yml`](ci_mirror_hardwares.yml).
A step names one with `mirror_hardwares`. `scripts/upload_pipeline.py` expands
that name into `agents` and `plugins` before Buildkite upload. H100 and L4
presets inject `hf-readonly-token/token` as `VLLM_CI_HF_TOKEN`. The uploader
exports that value as `HF_TOKEN` in the job shell, so a build-level `HF_TOKEN`
cannot override the pod secret. Those jobs use isolated pools, disposable
caches, and the restricted `l4-job` / `h100-job` service accounts. The cluster
admission policy must permit the `VLLM_CI_HF_TOKEN` alias. The token only
authorizes repositories granted to that account.

| Name | Machine |
| --- | --- |
| `l4_2` | EKS `l4-k8s`, isolated pool `vllm.ai/ci-pool=l4-isolated`, pod requests 2× L4, same CI image |
| `l4_4` | EKS `l4-k8s`, same isolated L4 pool, 4× L4, image `public.ecr.aws/q9t5s3a7/vllm-ci-test-repo:router-$BUILDKITE_COMMIT` (router_policy perf) |
| `l4_1` | Same isolated L4 pool and image, 1× L4 |
| `h100_1` | Same isolated H100 pool and image as `h100_2`, GPU limit 1 (hybrid KV-aware ready job) |
| `h100_2` | `mithril-h100-pool`, isolated pool `vllm.ai/ci-pool=h100-isolated`, 2× H100, us-west-2 pull-through cache of the router CI image, GPU limit 2 |
| `mi300_2` | `router_rocm_mi300_2`, same-host xGMI Docker devices |
| `mi300_rdma` | `router_rocm_mi300_2` coordinator, no Docker plugin |

CPU steps keep `medium_cpu_queue_premerge` inline. The two premerge builds call Docker through `scripts/build-premerge.sh` to select a dependency image. Nightly builds and CPU tests use the Docker plugin. Dependency sets live in `ci_apt_packages.conf`, `requirements/`, and `scripts/install_packages.sh`. `rust` and `nvidia_pd` install apt packages. `router-bin` downloads the release binary and checks it. `lm-eval` installs the ROCm accuracy harness. A sourced `python` call downloads the binary and installs `.[dev]` into `/tmp/venv`. `python-wheel` uses that apt set and venv for `python -m build`.

### Optional shared AMD functional jobs

Each job declares its topology and GPU count once; individual pytest cases do
not request leases:

```yaml
# One host, two GPUs (for example xGMI or KV-aware).
mirror_hardwares: mi300_2
resources: {nodes: 1, gpus_per_node: 2}

# A separate RDMA job: two hosts, one GPU on each.
mirror_hardwares: mi300_rdma
resources: {nodes: 2, gpus_per_node: 1}
```

The preset selects the runtime/queue and declares the resource backend.
The operator inventory decides capacity and concrete GPU/NIC assignments. The
current two-host pool accepts `nodes: 1` or `2`; `nodes` defaults to `1`.
Only `resources` declares GPU requirements. Invalid counts and incompatible
presets fail at upload; jobs without `resources` keep the original lane.
Resource metadata is removed before Buildkite schema validation/upload.

Declared `resources` select sharing by default. Add `exclusive: true` to reserve
whole hosts while retaining the declared GPU requirement. Without `resources`,
the legacy two-host exclusive lane is preserved. The RDMA preset requires two
nodes in either mode; an omitted or single-node declaration fails at upload.
Both modes use `router_rocm_mi300_2`. The uploader sends `AMD_CI_NODES`,
`AMD_CI_GPU_COUNT` and `AMD_CI_EXCLUSIVE`; infra chooses the lease implementation.
Single-host shared jobs use Docker plugin v5.14.0; paired jobs use the existing
host/SSH RDMA harness. Container settings still follow the requested execution
mode. Performance/NVIDIA jobs are unchanged.

Enable only after qualifying the operator-installed hooks from
[vllm-router-ci](https://github.com/andyluo7/vllm-router-ci). Single-host jobs use
scoped render devices and private container networking. Paired admission must
acquire both nodes before publishing a live manifest; the RDMA harness consumes
its assigned devices, NICs, port blocks and container labels. It retains host
networking for RDMA, but uses private IPC and no privileged containers. A partial
allocation is released before retrying; uncertain cleanup retains claims.
Missing hooks fail before workloads start. No allocator is installed by PR code.

The Buildkite timeout includes a six-hour resource wait plus startup allowance.
`command_timeout_in_minutes` sets a single workload deadline. On shared jobs,
`shared_gpu_timeout_in_minutes` overrides it without nesting supervisors. The two
xGMI steps keep 60 minutes even when their exclusive-lane timeout includes a
host lease wait. This metadata is stripped before upload. Other callers default
to their step timeout (or 60 minutes when omitted). Missing admission
fails the step. Install both unified admission/completion hooks before rollout.
Concurrent Router jobs also require multiple agent slots with isolated workdirs;
the current `spawn=1` does not provide intra-Router concurrency.
Deploy and qualify infra #12 then #11 before merging this client change. Every
exclusive entry must reject retained shared claims. Router and SMG may then merge
independently; no additional environment toggle is required.
Infra #12 alone supports exclusive admission; it does not enable shared callers.

Merge and nightly RDMA jobs remain exclusive until concurrent two-host jobs and
cancellation have passed on real hardware. The shared paired implementation is
available for that qualification; a single RDMA model smoke is insufficient.
The 89-minute exclusive MoRI command limit plus 60-second kill grace matches the infra
example's 5400-second lease budget. Review these limits together before enabling
sharing or changing the budget; shared leases also include setup before the
command starts, so this arithmetic alone does not guarantee teardown headroom.

For rollback, set `exclusive: true` under `resources` on affected jobs and
drain shared runners. Keep the MoRI resource declarations and timeouts in
place. The exclusive path uses the command timeout. Keep host claim guards
installed until all shared claims have been resolved.

### Mock KV reliability acceptance

The existing `Python Tests` jobs in ready and nightly run the general CPU
Python tests and mock KV reliability acceptance sequentially in one job. The
25-minute limit includes dependency installation, compilation, and all tests.
The general tests remain serial because some use fixed ports. A PR labeled
`ready` skips the three duplicate nightly CPU jobs; scheduled default-branch
nightly builds run them. The nightly `CPU Test` group also contains the separate
L1 encoding performance job, which still runs when a PR has both `ready` and
`nightly-test`.

The general Python setup downloads this build's release Router. After those
tests, `prepare_kv_reliability` installs the mock dependencies and sets
`ROUTER_BIN` to that release executable. Reliability acceptance then runs:

- 92 ordinary cases on release with four pytest workers (`-n 4`).
- Two `timing_sensitive` release cases serially, retaining their wall-clock bounds.
- All 12 `requires_gdb` cases serially on a debug Router built from the same checkout.

The last group calls `prepare_kv_reliability_debug` to build and select the
native debug executable. Its split DWARF files remain in `target/debug/` for
GDB. Test-only pause functions live in `src/debug_pause.rs`, included by the
binary only with `debug_assertions`. They are absent from release builds and
are never called by normal request handling. All 106 cases remain covered;
the three selectors are disjoint. Pytest stays directly in the YAML command.

The Docker plugin adds `SYS_PTRACE` for debugger attachment. The agent's
`pre-command` hook creates `/tmp/kv-reliability-<build-id>/` before Docker runs
when the Python job sets `KV_RELIABILITY_ARTIFACTS=1`. There is no shared root-owned parent directory. The directory is mounted
at `/tmp/kv-reliability/` in the container. Each invocation uses a different
subdirectory (`release`, `timing`, or `gdb`) so later phases retain earlier
artifacts. Automatic uploads run on the host agent, so `artifact_paths` uses
the host path including the build ID. Each reliability phase writes its own
`junit.xml` alongside the diagnostics, including when tests fail. Nightly also
retains `coverage.xml`. Reports are uploaded as individual files.

After upload succeeds, the agent's `post-artifact` hook removes only this
build's directory. It leaves other builds alone. Build IDs are validated
before deletion, and cleanup failures emit a warning without replacing the
test result. An upload failure leaves the directory available for inspection.

The sourced setup helper clears stale diagnostics once, removes pytest's
absolute symlinks before upload, restores ownership from the host-created
mount directory, grants the agent read/write access for cleanup, and preserves
failures from dependencies, compilation, and every pytest
phase. Missing GDB, attachment permission, or required symbols fails the
job rather than skipping cases. General Python tests still exclude E2E.
PyYAML is already supplied by the `dev` extras used for the general tests.

The debugger helper resolves generic function definitions from GDB's own
symbol metadata when an unqualified generic name is unavailable. A single
source-location breakpoint covers its instances; missing or ambiguous
definitions remain errors. The general CPU tests also validate phase failures, binary selection, host
directory creation, and debugger commands independently of the 106 acceptance cases.

After an algorithm breakpoint, GDB enters the native debug CLI's pause
helper. It uses Tokio's `block_in_place` to hand off the scheduler core,
including queued work, before stopping at a helper marker. Metrics and KV
events can then progress while the original request keeps its prepared
prices. Resuming checks that control returns to the original instruction
before continuing the request. Helper symbols are resolved before dispatch;
missing symbols fail explicitly. The helper is compiled only with
`debug_assertions` and is not called by normal request handling.

The gRPC P/D launcher checks every DP rank's side-channel port before starting
workers, including sockets that are bound but not listening and overlapping
configured ranges. Its default Prefill/Decode bases are 28620/28640, below
Linux's default ephemeral range. Eight CPU unit regressions cover those port
conflicts and reject overrides outside 1-65535 without model engines or GPUs.

### Rust coverage artifacts

The Rust unit and integration jobs in `test-nightly.yml`
run through [`scripts/rust_coverage.sh`](scripts/rust_coverage.sh), using
[`cargo-llvm-cov`](https://github.com/taiki-e/cargo-llvm-cov/tree/v0.6.21)
0.6.21 and pinned `nightly-2026-04-15` with its `llvm-tools-preview` component. Each job
runs its existing `cpu,ready` test targets once with coverage instrumentation.
Instrumentation is limited to the host target so nested WASM component builds
do not inherit unsupported coverage flags.
This adds tool installation and instrumented compilation time to those jobs.
`test-ready.yml` runs ordinary Rust tests without coverage instrumentation.
The nightly Rust jobs keep their existing scheduling condition, so a PR
also labeled `ready` skips them and does not produce Rust coverage artifacts.

Each job uploads one machine-readable LCOV file from the mounted checkout:

| Artifact | Unit job | Integration job |
| --- | --- | --- |
| LCOV data | `target/coverage/rust-unit/lcov.info` | `target/coverage/rust-integration/lcov.info` |

Reports exclude `tests/` and `benches/` files as well as inline test modules
and test-only helpers marked with `#[cfg_attr(coverage_nightly, coverage(off))]`.
The nightly toolchain enables this unstable attribute; ordinary stable builds
do not enable it. Add the same marker to new test modules and test-only helpers.
The existing `check-mark` pre-commit hook checks each test-only module,
function and impl declaration under `src/` for this marker, including
file-based `mod tests;` declarations.
These are separate coverage
measurements for each test group; their percentages must not be added or
averaged to obtain total coverage. Python tests, doctests, ignored tests, and
nightly-only branch coverage are outside this measurement. No minimum
coverage threshold is enforced.
Each run cleans workspace coverage artifacts so reports cannot include stale
binaries from another toolchain or test group; dependency builds remain cached.

Tests retain a failing job status when they fail. Report generation is
attempted after test failures, but compilation failures or missing profiles
may prevent reports from being generated. Report generation failures also
fail the job.
The previous report is removed before tool installation. A new report is
written to a temporary file and renamed to `lcov.info` only after generation
succeeds, so failed runs cannot publish stale or partially written reports.
The completed report is set to mode `0644` before publication so the host
Buildkite agent can read it even when the container runs as root.

To reproduce with the same Rust image and dependency set as CI, run from the
repository root (requires Docker and network access):

```bash
docker run --rm -v "$PWD:/workdir" -w /workdir rust:1.95.0-bookworm \
  bash -euc 'bash .buildkite/scripts/install_packages.sh rust; bash .buildkite/scripts/rust_coverage.sh unit'
docker run --rm -v "$PWD:/workdir" -w /workdir rust:1.95.0-bookworm \
  bash -euc 'bash .buildkite/scripts/install_packages.sh rust; bash .buildkite/scripts/rust_coverage.sh integration'
```

On a Linux development host with Rust, rustup, and the `rust` apt dependency
set already installed, use `bash .buildkite/scripts/rust_coverage.sh unit`
or `bash .buildkite/scripts/rust_coverage.sh integration`. The script installs
the pinned nightly toolchain, precompiled coverage tool from GitHub releases,
and LLVM component, so it also
needs network access.

### `release-pipeline.yml`
Release pipeline for tagged versions, nightly Docker images, and versioned
Docker releases.

- **Git tags (`v*`):** build wheels, smoke-test, publish to PyPI
- **`NIGHTLY=1`:** publish `vllm/vllm-router:nightly` for x86_64 only.
- **Manual / API (no `NIGHTLY`):** fill **Provide Release version here**
  (`X.Y.Z`), unblock the two Docker gates, and publish
  `vllm/vllm-router:vX.Y.Z`, `:latest-x86_64`, and `:latest` from x86_64.

Both Docker workflows publish shared tags without waiting for ARM64. The ARM64
jobs independently push `nightly-aarch64` and `vX.Y.Z-aarch64` on success.

## P/D Disaggregation Test

The P/D (Prefill/Decode) disaggregation test validates the router's ability to coordinate separate prefill and decode vLLM instances.

### How It Works

The test launches:
1. **Prefill instance(s)**: vLLM servers configured for prefill operations
2. **Decode instance(s)**: vLLM servers configured for decode operations
3. **Router**: Coordinates requests between prefill and decode instances

See `scripts/llama3.1/` for example setup scripts showing the proper configuration.

### Test Script

Location: `tests/python/e2e/pd_disagg_vllm/run_accuracy_test.sh`

The test script:
- Launches prefill and decode vLLM instances in Docker containers
- Starts the router with `--pd-disaggregation` flag
- Runs accuracy validation tests
- Cleans up containers on exit

### CI Configuration

A `ready` label selects the HTTP and gRPC smokes from `test-ready.yml` when
`ROCM_ONLY != 1`. Each smoke uses 2× L4 with one GPU per role. HTTP checks one
completion. gRPC checks four chat completions and one streaming chat completion.
Nightly runs full GSM8K on 4× L4 with two data-parallel ranks per role.
Both pipelines include forks.

**Key features:**
- Runs on `l4-k8s` with two GPUs for ready and four for nightly
- 60 minute timeout
- Shared retry policy from `ci_mirror_hardwares.yml`
- Manual retry available after successful jobs

### Shared hardware retry

The four NVIDIA performance jobs in `test-nightly.yml` additionally retry pure
performance-threshold failures once (exit 42). Their explicitly loaded
`tests.python.helpers.perf_job_retry` plugin makes one measurement per pytest
scenario per job, replacing the case JSON's in-process retries in these jobs.
Each pytest invocation has a separate `--perf-job-retry-suite` ID; the two gRPC
backends retain independent outcomes. Any ordinary assertion, invalid metric,
setup/teardown error, or mixed failure keeps the ordinary failure status.

After history recovery, pytest uploads a manifest at session exit under
`target/perf-job-retry/<step-key>/<retry-count>/<suite>.json`. On retry, the
plugin downloads the immediately preceding attempt's manifest from the same
build and step, including retried jobs. It validates the commit, invocation
arguments and complete collected node ID list, restores dashboard JSON owned
by retained passed scenarios, and deselects passed/skipped scenarios before
fixtures start. Version 2 manifests associate each JSON with its pytest node ID.
Only files created or changed during that invocation's scenarios are claimed,
so sequential HTTP and gRPC commands do not collect each other's existing files.
If the final result snapshot fails after teardown, the error propagates and
the affected scenario stays pending. Its next retry regenerates the missing
results. Other successful scenarios are retained only when their required
artifacts restore successfully. Directory scan errors also propagate; an
initially absent result directory is allowed. A report from a scenario that
failed teardown also stays on the original job.

The manifest preserves every report path already recorded in the ownership
ledger. Session finish does not probe the result tree again: missing files or
permission errors must not erase passed reports or prevent baseline history
from being saved. Artifact validation belongs to restoration. A missing retained
artifact forces the complete selection while preserving compatible failures.

Failed or unfinished scenarios run on the new allocation. A previously failing
scenario that now skips still fails the job. An unresolved regression requires
a successful comparison against the original metric baselines, directions,
improvement thresholds and equality rules. Diagnostic-only runs or changed
baselines cannot clear it, including across subsequent manual retries. Failed
comparisons are remembered when observed, before in-call cleanup can replace the
performance exception with a worker-stop error. Mixed failures still exit 1.
A fully retained invocation exits successfully
without starting its workers. The new manifest contains cumulative outcomes, so
Buildkite's normal retry status represents all original scenarios.

An artifact search must successfully confirm that a manifest is absent before
the allocation is treated as missing. Search, download, file-read, JSON and
history-schema failures are retried up to three times, then abort with exit 1
without publishing a new checkpoint. A record once confirmed present cannot be
reclassified absent after a failed download. Unreadable newer history blocks
older records, including older successful attempts.

A valid history for a different invocation or missing required result artifacts
triggers the complete selection instead of trusting partial state. A
compatible manifest's outcome and baseline history are validated separately
from result ownership. Invalid ownership forces full selection with no restored
results, but cannot erase a known failure or let a diagnostic/skip clear it.
If pytest exits during history recovery, it skips the manifest upload so an
empty record cannot hide an earlier regression. If a test is interrupted after
recovery, pytest still records completed scenarios and pending baseline checks.

If the immediately preceding allocation is confirmed missing or has valid but
incompatible history, the plugin
searches earlier attempts newest first and keeps the latest compatible history
only to enforce unresolved failures. It does not restore those older results or
skip passed scenarios: the intervening allocation may have run partially before
losing its record. A newer successful history does not revive an older failure.
Commit, build, step, suite, arguments and collected nodes must still match.

The complete-selection fallback is limited to the current pytest invocation.
Normal resumption remains unchanged: if A/B passed and C failed, a complete
immediate checkpoint restores A/B and runs only C. Earlier-history recovery
protects failure status when that checkpoint is unavailable; it does not add
work to ordinary failed-scenario retries.

Result downloads are staged and checked before the live results tree changes;
failed restoration leaves no partial old result copies in the fallback upload. A
manifest upload error fails the job without requesting an automatic threshold
retry. Original attempt logs and diagnostics remain on the retried job; artifact
downloads across attempts need `--include-retried-jobs`. Earlier dashboard JSON
is also uploaded with the latest attempt so consumers of that attempt retain
passed measurements. Manual retries use the same resume policy, including when
all scenarios have already passed. A retry allocates a new job/pod; it does not
guarantee a different physical node. Local runs without the plugin keep their
existing case-level retries. The plugin supports serial pytest only.

#### Retry checkpoint review and fault coverage

Changes to retry recovery need checks across phase boundaries and repeated
allocations. Passing the existing suite or obtaining a review score alone does
not establish these invariants:

- Recorded report ownership, outcomes and unresolved baselines survive later
  result-tree failures. Report-free diagnostics remain valid.
- Missing retained artifacts force complete selection without losing compatible
  failure history. A diagnostic or skipped retry cannot clear that history.
- Genuine recovery produces the expected report inventory without stale copies.

Keep filesystem faults active through manifest publication, then inspect the
next allocation's selection, history and artifact inventory. The persistent-fault
matrix in `test_perf_job_retry.py` moves the real shared directory during the
final snapshot or immediately before session finish. It covers missing results,
permission failures, repeated diagnostic/skip retries and eventual baseline
success. Non-root POSIX runs additionally remove real directory permissions;
those cases skip on Windows and when running as root. Native gRPC cases keep the
same failed TTFT comparison while disabling warmup on the diagnostic retry.
History-read coverage additionally checks an older green allocation followed by
a newer regression, transient and exhausted transport/parse failures, and gaps
with malformed intermediate history. Expected-failure marks and caught skips
cannot clear an observed or unresolved performance comparison.

The `x-hardware-retry` block in
[`ci_mirror_hardwares.yml`](ci_mirror_hardwares.yml) controls all six CUDA and
ROCm hardware presets. The uploader expands `retry: *hardware_retry` into each
job together with its agents and plugins. Update that block to change the
policy across the ready, merge, and nightly test pipelines.

The policy follows
[vLLM-Omni](https://github.com/vllm-project/vllm-omni/blob/main/.buildkite/common/ci_mirror_hardwares.yml).
It permits manual retries after a successful job and retries exit statuses
`-1` and `128`, or signal reasons `agent_stop` and `agent_refused`, once per
matching rule. Test failures (exit `1`) and process OOM (exit `137`) require
manual retries.

An explicit step-level `retry` replaces the complete shared policy. For
example, an automatic-only override also replaces the shared manual settings.

### ROCm MoRI coverage

The dedicated `router_rocm_mi300_2` queue covers two MoRI lanes:

- `run_moriio_accuracy_test.sh` uses two GPUs on one host with the xGMI backend.
- `run_moriio_rdma_accuracy_test.sh` uses one GPU on each of two hosts with the
  RDMA backend.

The hosts restore the digest-pinned ROCm image before each job
(https://github.com/vllm-project/router/issues/363). L2 xGMI is one
`read_mode` plus `LM_EVAL_LIMIT=20`, and runs for a default-branch push, the
default-branch merge queue, or any pull request labeled `merge-test`. L3
xGMI is the read+write matrix. It runs for `NIGHTLY=1`, any pull request
labeled `nightly-test`, or a manual/API build with `RUN_ROCM_XGMI=1`. These
are the L2/L3 triggers, not the old "every trusted PR" condition.

L2 RDMA (`test-merge.yml`) sets `SMOKE_ONLY=true` and `read_mode=true`. Both
L2 jobs run whenever that file is uploaded. L3 RDMA runs both directions for
scheduled `NIGHTLY=1`, a pull request labeled `nightly-test`, or a manual/API
build with `RUN_ROCM_RDMA=1`.

ROCm-only scheduled builds should set both `NIGHTLY=1` and `ROCM_ONLY=1`.
`ROCM_ONLY=1` skips the NVIDIA four-GPU step, the H100 hybrid KV-aware ready
job, the H100 gRPC perf job, and the router_policy perf jobs while retaining
the CPU build that supplies the router
artifact to the ROCm jobs.

The L3 matrices use a digest-pinned ROCm vLLM image and run health, sanity,
and 500-example GSM8K accuracy checks. The RDMA job is coordinator-owned and
controls the second host through the strict `vllm-router-rocm-worker` SSH alias.

### Environment Variables

The test script supports these environment variables for customization:

| Variable | Default | Description |
|----------|---------|-------------|
| `VLLM_DOCKER_IMAGE` | `vllm/vllm-openai:latest` | vLLM Docker image |
| `MODEL_NAMES` | `meta-llama/Llama-3.2-1B-Instruct` | Model to test |
| `GPU_MEMORY_UTILIZATION` | `0.6` | GPU memory utilization (0.0-1.0) |
| `KV_BUFFER_DEVICE` | `cuda` | KV buffer device (cuda/cpu) |
| `DECODER_KV_LAYOUT` | `HND` | KV layout (HND/NHD) |
| `NUM_PREFILL_INSTANCES` | `1` | Number of prefill instances |
| `NUM_DECODE_INSTANCES` | `1` | Number of decode instances |
| `PREFILLER_TP_SIZE` | `1` | Tensor parallel size for prefill |
| `DECODER_TP_SIZE` | `1` | Tensor parallel size for decode |
| `NUM_SANITY_REQUESTS` | `20` | Completions before GSM8K |
| `SKIP_LM_EVAL` | `false` | Skip GSM8K |

### Artifacts

On test completion (success or failure), artifacts are collected:

- `/tmp/router.log`: Router process logs

### Running Locally

To run the test locally:

```bash
cd tests/python/e2e/pd_disagg_vllm

# Run with defaults
bash ./run_accuracy_test.sh

# Run with custom configuration
export GPU_MEMORY_UTILIZATION=0.8
export PREFILLER_TP_SIZE=2
export DECODER_TP_SIZE=2
bash ./run_accuracy_test.sh
```

**Requirements:**
- 4+ GPUs
- Docker with GPU support
- vLLM router binary in PATH

### Debugging Failed Tests

1. **Check router logs**: Download `/tmp/router.log` from Buildkite artifacts
2. **Check container logs**: The test script outputs logs on failure
3. **Verify GPU availability**: Run `nvidia-smi` to check GPU status
4. **Retry**: Use manual retry if failure appears infrastructure-related
5. **Run locally**: Reproduce the issue with the same configuration

## Additional Pipeline Steps

### Build
The `build` group in `bootstrap-upload-steps.yml` creates release artifacts:
- Rust binary (`target/release/vllm-router`)
- Python wheels and source distribution

Each step has a premerge variant and a nightly variant. Premerge builds
skip thin LTO and raise `codegen-units` to 16 for faster CI turnaround.
Nightly builds (triggered by `NIGHTLY=1` or the `nightly-test` label)
keep the repository release profile so that perf baselines match the
published binary. Only one variant of each pair runs per build.

PRs and default-branch premerge builds use `router-rust-deps-<key>` in both
jobs. Its key covers the Rust image tag, Cargo manifest, lockfile, `.cargo/config.toml`,
dependency Dockerfile, package list and installer. The image contains the
Cargo registry, Git dependencies and precompiled release dependencies.
The wheel job copies the checkout's Cargo config into the container's
Cargo home so the temporary source distribution uses the same static
PCRE2 setting as the dependency image and CLI build.
The two jobs get private writable copies of `/opt/router-target`. Cargo
can rebuild crates with different features for the Python extension.
Both jobs build the actual checkout and upload the usual artifacts.

Only the default branch's non-PR Rust job seeds the cache. It pulls an
existing image and builds one locally only when Buildx reports the exact
reference as missing. A failed lookup or 30-second timeout skips creation.
If building or publishing the image fails, the job logs a warning and
requests a Buildkite warning annotation. The job can still use a locally
built image after publication fails. Application build failures fail CI.

PRs and the parallel wheel job only pull. A failed pull falls back to the
ordinary Rust image, so the wheel job can run cold during the first seed.
To verify reuse, check the default-branch Rust job for a successful push,
then check a fresh PR agent with the same key for `Building rust with` or
`Building wheel with` followed by the full public ECR reference. Compare
Cargo's `Compiling` lines against a cold build.

L1, L2, and L3 uploads depend on this group. L2 and L3 do not depend on the L1 upload.

### Tests
Comprehensive test suite:
- Rust unit tests
- Rust integration tests
- Python tests with coverage

### Benchmarks
Not part of the pipeline. Run them locally with `scripts/run_benchmarks.py`
(criterion) or the router overhead harness; see
`docs/benchmarks/router_overhead.md`.

### Docker Build
Builds Docker image for the router.

## Agent Queues

- `medium_cpu_queue_premerge`: CPU-only tasks (builds, lints, unit tests)
- `l4-k8s`: NVIDIA L4 GPU tests on EKS (2-GPU P/D smokes; 4-GPU P/D accuracy and router_policy merged c8 / PD c8)
- `mithril-h100-pool`: NVIDIA H100 SXM tests (1-GPU hybrid KV-aware ready; 2-GPU gRPC prefix-KV perf)
- `router_rocm_mi300_2`: MI300X MoRI tests (`spawn=1`)
- `default`: General purpose queue

### Shared host leases and timeouts

Each ROCm job declares `resources: {nodes: 1, gpus_per_node: 2}` for a
single-host workload, or `{nodes: 2, gpus_per_node: 1}` for a two-host workload.
The hardware registry marks the supported executor with `resource_backend: rocm`;
it does not repeat the job's node count. The uploader strips this metadata and
emits the node count for the host hook. Jobs without resources retain two-host
exclusive admission. `single/pair` and direct resource environment overrides
are not additional configuration interfaces.

Deploy and qualify infra #12/#11 before merging the shared client declarations.
With `exclusive: true`, nodes determines how many **whole hosts** are locked;
gpus_per_node does not imply GPU isolation on that path. The RDMA preset declares
`required_nodes: 2` to reject incompatible requests in both admission modes.
This change does not add lease fairness.

The `router_rocm_mi300_2` hosts are shared. Their `pre-command` hook invokes
`vllm-router-rocm-hold-cluster-lease` after the agent accepts the job, so lease
acquisition counts toward Buildkite's step timeout. The hook can wait up to
360 minutes; jobs have previously timed out here before their test command ran.

The MoRI lanes allow 450 minutes: 360 for the lease plus 90 for
setup and execution. The command deadline covers setup and the harness (60
minutes for shared xGMI, 89 for exclusive jobs), with a minute before terminating
the local process group. Container and remote-worker cleanup remains the
harness's responsibility. KV-aware commands retain their shorter per-phase
limits. Automatic retries are disabled; inspect failures before retrying
manually. Each manual retry starts a fresh, independently bounded attempt.

## Adding New Tests

To add a new test step:

1. Choose appropriate location in pipeline
2. Define test command and dependencies
3. Set `mirror_hardwares` to a name in `ci_mirror_hardwares.yml` (GPU) or an agent queue (CPU)
4. Add artifact collection
5. Consider retry logic for flaky tests
6. Update this documentation

Example:
```yaml
- label: ":test_tube: New Test"
  command: |
    # Test commands here
  agents:
    queue: "medium_cpu_queue_premerge"
  depends_on: "build"
  artifact_paths:
    - "test-results/**/*"
```

## Environment Variables

Buildkite provides these built-in variables:

- `BUILDKITE_COMMIT`: Git commit SHA
- `BUILDKITE_TAG`: Git tag (for releases)
- `BUILDKITE_BRANCH`: Git branch name
- `BUILDKITE_BUILD_NUMBER`: Build number

## Additional Resources

- [Buildkite Documentation](https://buildkite.com/docs)
- [vLLM Documentation](https://docs.vllm.ai/)
- [Project README](../README.md)
- [Example P/D Setup Scripts](../scripts/llama3.1/)

## Docker Hub release credentials

Docker publishing and nightly cleanup use the Buildkite secret
`ROUTER_DOCKERHUB_TOKEN`, mapped to `RELEASE_DOCKERHUB_TOKEN` only on Docker jobs.
Agents must support step-level secrets (Buildkite agent 3.106.0 or newer).
Configure an organization access token for `vllm/vllm-router` and use `vllm`
as the Docker Hub username. Image Push grants image pull/push; Tag Admin
grants tag listing/deletion for nightly cleanup. Do not grant access to
other repositories or organization management.

Restrict the secret's access policy to the immutable `router-release` pipeline
ID, main or an approved version ref, and the CPU and ARM release queues. A job's `secrets` entry
controls injection; the access policy controls whether other jobs may
retrieve the secret. Protect release refs and pipeline settings as well.

The cleanup script uses Docker Hub's `/v2/auth/token` exchange and
namespace-scoped tag API. Shell tracing stays disabled to avoid exposing
credentials or bearer tokens. The legacy S3 `DOCKERHUB_TOKEN` variable is
not used by these Docker jobs. After validating the replacement, remove
obsolete S3 copies and revoke shared tokens only after all consumers have
migrated. Never commit token values to this repository.
