---
name: router-test
description: Write, fix, register, or run focused Rust and Python tests in vllm-project/router. Use for regression coverage, fixture selection, test features and markers, or matching a test to a Buildkite lane.
---

# Author and run Router tests

## Choose the test boundary

Start with the smallest existing fixture that reaches the production behavior.
Use a Rust unit test for isolated logic in `src/`, a Rust integration test in
[`tests/rust/`](../../../tests/rust/) for server or transport contracts, or a
Python test under [`tests/python/`](../../../tests/python/) for the launcher,
bindings, or an existing integration harness. Add to an existing target when
its fixtures and assertions fit.

Assert a visible result or lifecycle invariant. For concurrent routing, use
fixture synchronization to control the event order when possible. Mock workers
can show dispatch, forwarding, and cleanup. Real backend behavior, including
physical KV transfer, needs the matching connector and topology. For a bug
fix, show the focused case failing at the base and passing at the changed
revision when practical. Record the evidence available when the base cannot run.

## Register tests and select CI

- **Rust.** Match the `cpu,ready` gates on nearby tests. New integration crates
  in `tests/rust/` need a `[[test]]` entry in [Cargo.toml](../../../Cargo.toml)
  with a target name matching the file stem. For test-only modules, functions,
  and impls under `src/`, follow the existing
  `#[cfg_attr(coverage_nightly, coverage(off))]` coverage convention.
- **Python.** Read the [marker registry](../../../pytest.ini). Outside
  `tests/python/e2e/`, test modules need a CI-level mark (`ready`) and a machine
  mark. Use `pytest.mark.cpu` for CPU cases and the
  [hardware helpers](../../../tests/python/helpers/mark.py) for accelerator SKU,
  platform, and card count. Follow a nearby hardware test with the same backend.
- **Buildkite.** Use the [pipeline guide](../../../.buildkite/README.md#pipeline-files)
  and inspect the selected job. [Ready](../../../.buildkite/test-ready.yml) runs
  Rust `cpu,ready` tests and Python `ready and cpu` tests, excluding the Python
  E2E tree from the CPU job. GPU, [merge](../../../.buildkite/test-merge.yml),
  and [nightly](../../../.buildkite/test-nightly.yml) jobs have their own paths,
  filters, and hardware requirements. Confirm the job actually selects the new
  test before changing CI wiring. For pytest, `--collect-only` with the job's
  paths and marker expression can verify selection.

## Run the focused check

Use `cargo test --features cpu,ready --lib <filter>` for a Rust library unit
test, `cargo test --features cpu,ready --test <target>` for an integration
target, or `python -m pytest <path>::<case>` for a Python case. Use the job and
fixture to identify prerequisites such as the built Python package, router
binary, WASM component, model, or worker servers.

When changing test registration or marks, use the applicable verifiers from
[pre-commit](../../../.pre-commit-config.yaml). `check-rust-tests` uses
[the Cargo registration checker](../../../tools/pre_commit/check_rust_tests.py).
`check-mark` uses [the mark checker](../../../tools/pre_commit/check_test_marks.py)
with the changed test paths. Report the focused command, result, and any
prerequisites or unexercised lanes that matter for reproducing it.
