"""Validate opt-in expansion without building the router or using a GPU."""

import importlib.util
import copy
import os
from pathlib import Path
import subprocess
import shlex
import shutil
import sys
import tempfile
import unittest

import pytest
import yaml

pytestmark = [pytest.mark.ready, pytest.mark.cpu]
ROOT = Path(__file__).resolve().parents[3]
SPEC = importlib.util.spec_from_file_location(
    "pipeline_uploader", ROOT / ".buildkite/scripts/upload_pipeline.py"
)
uploader = importlib.util.module_from_spec(SPEC)
with pytest.MonkeyPatch.context() as patch:
    patch.syspath_prepend(str(ROOT / ".buildkite/scripts"))
    SPEC.loader.exec_module(uploader)


def leaves(steps):
    for step in steps:
        if isinstance(step, dict):
            if "steps" in step:
                yield from leaves(step["steps"])
            else:
                yield step


class SharedGpuPipelineTest(unittest.TestCase):
    def test_changed_file_filter_preserves_resources_and_prunes_empty_groups(self):
        step = {
            "mirror_hardwares": "mi300_2",
            "resources": {"nodes": 1, "gpus_per_node": 2},
            "source_file_dependencies": ["src/"],
            "command": "echo job",
        }
        groups = [{"group": "AMD", "steps": [step]}]
        presets = uploader.load_presets()
        self.assertEqual(uploader.expand_steps(groups, presets, ["docs/readme.md"]), [])
        selected = uploader.expand_steps(groups, presets, ["src/router.rs"])
        job = selected[0]["steps"][0]
        self.assertEqual(job["env"]["AMD_CI_GPU_COUNT"], "2")
        self.assertEqual(job["env"]["AMD_CI_EXCLUSIVE"], "false")
        self.assertNotIn("source_file_dependencies", job)
        self.assertNotIn("resources", job)

    def test_exclusive_resources_do_not_require_a_shared_queue(self):
        presets = uploader.load_presets()
        preset = presets["mi300_2"]
        step = {
            "mirror_hardwares": "mi300_2",
            "resources": {"nodes": 1, "gpus_per_node": 2, "exclusive": True},
            "command": "echo job",
        }
        result = uploader.expand_steps([step], presets)[0]
        self.assertEqual(result["agents"], preset["agents"])
        self.assertEqual(result["plugins"], preset["plugins"])
        self.assertEqual(result["command"], step["command"])
        self.assertEqual(result["env"]["AMD_CI_NODES"], "1")
        step["resources"].pop("exclusive")
        shared = uploader.expand_steps([step], presets)[0]
        self.assertEqual(shared["agents"], result["agents"])
        self.assertEqual(shared["env"]["AMD_CI_EXCLUSIVE"], "false")
        self.assertEqual(result["env"]["AMD_CI_EXCLUSIVE"], "true")

    def test_undeclared_job_keeps_original_lane(self):
        common = {"mirror_hardwares": "mi300_2", "command": "echo job"}
        presets = uploader.load_presets()
        off = uploader.expand_steps([common], presets)
        self.assertEqual(off[0]["command"], common["command"])
        self.assertEqual(off[0]["plugins"], presets["mi300_2"]["plugins"])

    def test_unreleased_count_alias_is_rejected(self):
        with self.assertRaisesRegex(SystemExit, "unsupported; use resources"):
            uploader.expand_steps(
                [{"mirror_hardwares": "mi300_2", "shared_gpu_count": 2}],
                uploader.load_presets(),
            )

    def test_invalid_job_resources_rejected(self):
        for request in (
            None,
            {},
            {"nodes": True, "gpus_per_node": 1},
            {"nodes": 3, "gpus_per_node": 1},
            {"gpus_per_node": False},
            {"nodes": 1, "gpus_per_node": "2"},
            {"gpus_per_node": 65},
            {"gpus_per_node": 1, "exclusive": "true"},
            {"gpus_per_node": 1, "exclusive": 1},
            {"gpus_per_node": 1, "unknown": 1},
        ):
            with self.subTest(request=request), self.assertRaises(SystemExit):
                uploader.expand_steps(
                    [{"mirror_hardwares": "mi300_2", "resources": request}],
                    uploader.load_presets(),
                )

    def test_pair_declares_nodes_and_count_but_does_not_change_legacy_path(self):
        step = {
            "mirror_hardwares": "mi300_rdma",
            "resources": {"nodes": 2, "gpus_per_node": 2},
            "command": "echo pair",
            "shared_gpu_timeout_in_minutes": 12,
        }
        exclusive_step = copy.deepcopy(step)
        exclusive_step["resources"]["exclusive"] = True
        off = uploader.expand_steps([exclusive_step], uploader.load_presets())[0]
        self.assertEqual(off["agents"]["queue"], "router_rocm_mi300_2")
        self.assertEqual(off["command"], "echo pair")
        self.assertNotIn("resources", off)
        on = uploader.expand_steps([step], uploader.load_presets())[0]
        self.assertEqual(on["env"]["AMD_CI_NODES"], "2")
        self.assertEqual(on["env"]["AMD_CI_GPU_COUNT"], "2")
        self.assertIn("720 bash", on["command"])
        self.assertEqual(on["timeout_in_minutes"], 402)

    def test_preflight_stops_workload_without_shell_errexit(self):
        bash = os.environ.get("TEST_BASH") or shutil.which("bash")
        if not bash:
            self.skipTest("bash is required to execute the emitted command")
        step = uploader.expand_steps(
            [
                {
                    "mirror_hardwares": "mi300_2",
                    "resources": {"gpus_per_node": 1},
                    "command": "echo WORKLOAD_RAN",
                }
            ],
            uploader.load_presets(),
        )[0]
        command = step["command"].replace("$$", "$")
        # Run the real emitted wrapper under -O, even without a preset's -e.
        # Counts exercise the guard only; this does not allocate a GPU lease.
        python = shlex.quote(Path(sys.executable).as_posix())
        command = f'set +e\npython3() {{ {python} "$@"; }}\n' + command
        actual = len(list(Path("/dev/dri").glob("renderD*")))
        for expected, leased, error in (
            (actual, True, None),
            (actual + 1, True, "shared GPU device count mismatch"),
            (actual, False, "shared GPU admission hook is missing"),
        ):
            with self.subTest(expected=expected, leased=leased):
                env = {
                    **os.environ,
                    "AMD_CI_GPU_COUNT": str(expected),
                    "PYTHONOPTIMIZE": "1",
                }
                env.pop("AMD_CI_GPU_LEASE_ID", None)
                if leased:
                    env["AMD_CI_GPU_LEASE_ID"] = "test-only"
                result = subprocess.run(
                    [bash, "-c", command],
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=10,
                )
                if error is None:
                    self.assertEqual(result.returncode, 0, result.stderr)
                    self.assertIn("WORKLOAD_RAN", result.stdout)
                else:
                    self.assertNotEqual(result.returncode, 0)
                    self.assertNotIn("WORKLOAD_RAN", result.stdout)
                    self.assertIn(error, result.stderr)

    def test_default_preserves_original_preset_and_command(self):
        presets = uploader.load_presets()
        for name in ("test-merge.yml", "test-nightly.yml"):
            doc = yaml.safe_load(
                (ROOT / ".buildkite" / name).read_text(encoding="utf-8")
            )
            for step in leaves(doc["steps"]):
                if "resources" in step:
                    step["resources"]["exclusive"] = True
            expanded = list(leaves(uploader.expand_steps(doc["steps"], presets)))
            for original in leaves(doc["steps"]):
                if "resources" not in original:
                    continue
                actual = next(s for s in expanded if s.get("key") == original["key"])
                if "command_timeout_in_minutes" in original:
                    self.assertIn("5340 bash", actual["command"])
                    self.assertIn(shlex.quote(original["command"]), actual["command"])
                else:
                    self.assertEqual(actual["command"], original["command"])
                self.assertEqual(
                    actual.get("plugins"),
                    presets[original["mirror_hardwares"]].get("plugins"),
                )
                self.assertNotIn("resources", actual)
                self.assertEqual(
                    actual["timeout_in_minutes"], original["timeout_in_minutes"]
                )
                self.assertNotIn("resources", actual)
                self.assertNotIn("shared_gpu_timeout_in_minutes", actual)
                self.assertNotIn("shared_gpu_queue", actual)

    def test_opt_in_changes_only_annotated_functional_steps(self):
        presets = uploader.load_presets()
        for name in ("test-merge.yml", "test-nightly.yml"):
            path = ROOT / ".buildkite" / name
            source = yaml.safe_load(path.read_text(encoding="utf-8"))
            execution_minutes = {
                step["key"]: step.get(
                    "shared_gpu_timeout_in_minutes",
                    step.get("timeout_in_minutes", 60),
                )
                for step in leaves(source["steps"])
                if "resources" in step and not step["resources"].get("exclusive", False)
            }
            exclusive_steps = copy.deepcopy(source["steps"])
            for step in leaves(exclusive_steps):
                if "resources" in step:
                    step["resources"]["exclusive"] = True
            normal = list(leaves(uploader.expand_steps(exclusive_steps, presets)))
            shared = list(leaves(yaml.safe_load(uploader.render(path))["steps"]))
            changed = []
            self.assertEqual(len(normal), len(shared))
            for before, after in zip(normal, shared):
                if before == after:
                    continue
                changed.append(after["key"])
                if after["env"]["AMD_CI_NODES"] == "2":
                    self.assertEqual(after["agents"]["queue"], "router_rocm_mi300_2")
                    self.assertNotIn("plugins", after)
                    self.assertEqual(after["env"]["AMD_CI_GPU_COUNT"], "1")
                    self.assertIn(
                        "two-node admission hook is missing", after["command"]
                    )
                    continue
                self.assertEqual(after["agents"]["queue"], "router_rocm_mi300_2")
                plugin = after["plugins"][0]["docker#v5.14.0"]
                for field in ("devices", "privileged", "ipc", "shm-size"):
                    self.assertNotIn(field, plugin)
                self.assertEqual(after["env"]["AMD_CI_GPU_COUNT"], "2")
                self.assertIn("shared GPU admission hook is missing", after["command"])
                self.assertIn(
                    f"{execution_minutes[after['key']] * 60} bash", after["command"]
                )
                self.assertEqual(after["artifact_paths"], before["artifact_paths"])
            self.assertEqual(set(changed), set(execution_minutes))
        self.assertIn("devices", presets["mi300_2"]["plugins"][0]["docker#v5.14.0"])

    def test_execution_budget_excludes_exclusive_host_lease_wait(self):
        for name in ("test-merge.yml", "test-nightly.yml"):
            doc = yaml.safe_load(
                (ROOT / ".buildkite" / name).read_text(encoding="utf-8")
            )
            step = next(
                s
                for s in leaves(doc["steps"])
                if s.get("env", {}).get("MORIIO_BACKEND") == "xgmi"
            )
            # Rolling back to exclusive changes only the command budget.
            for exclusive, seconds in [(False, 3600), (True, 5340)]:
                step["resources"]["exclusive"] = exclusive
                actual = uploader.expand_steps([step], uploader.load_presets())[0]
                self.assertEqual(actual["timeout_in_minutes"], 450)
                self.assertIn(f"{seconds} bash", actual["command"])
                self.assertNotIn("shared_gpu_timeout_in_minutes", actual)

    @unittest.skipUnless(
        shutil.which("timeout") and shutil.which("bash"),
        "requires GNU timeout and Bash",
    )
    def test_mori_timeout_reaches_harness_cleanup(self):
        for name in ("test-merge.yml", "test-nightly.yml"):
            path = ROOT / ".buildkite" / name
            steps = [
                step
                for step in leaves(yaml.safe_load(uploader.render(path))["steps"])
                if "run_moriio_" in step.get("command", "")
            ]
            self.assertEqual(len(steps), 2)
            for step in steps:
                if "command_timeout_in_minutes" in step:
                    self.fail("unexpanded command timeout")
                command = step.get("command", "")
                with self.subTest(
                    job=step["key"]
                ), tempfile.TemporaryDirectory() as tmp:
                    self.assertEqual(command.count("timeout --"), 1)
                    # Skip only the GPU preflight, shorten the deadline, and run
                    # the emitted command with a real shell in place of the GPU job.
                    command = command[command.index("timeout --") :]
                    command = command.replace("3600 bash", "1s bash").replace(
                        "5340 bash", "1s bash"
                    )
                    root = Path(tmp)
                    for line in step["command"].splitlines():
                        if not line.strip().startswith("bash "):
                            continue
                        script = root / line.split()[1]
                        script.parent.mkdir(parents=True, exist_ok=True)
                        script.write_text(
                            "trap 'touch cleaned' EXIT\nsleep 10\n"
                            if "run_moriio_" in script.name
                            else "true\n"
                        )
                    result = subprocess.run(["bash", "-c", command], cwd=tmp, timeout=6)
                    self.assertEqual(result.returncode, 124)
                    self.assertTrue((root / "cleaned").exists())

    def test_rejects_invalid_execution_budget(self):
        for minutes in (0, -1, True, "60"):
            with self.subTest(minutes=minutes), self.assertRaises(SystemExit):
                uploader.expand_steps(
                    [
                        {
                            "mirror_hardwares": "mi300_2",
                            "resources": {"gpus_per_node": 2},
                            "shared_gpu_timeout_in_minutes": minutes,
                            "command": "true",
                        }
                    ],
                    uploader.load_presets(),
                )
        with self.assertRaises(SystemExit):
            uploader.expand_steps(
                [{"command": "true", "shared_gpu_timeout_in_minutes": 60}], {}
            )

    def test_resource_request_is_independent_of_test_and_preset_names(self):
        preset = copy.deepcopy(uploader.load_presets()["mi300_2"])
        preset["agents"] = {"queue": "another-rocm-pool"}
        preset["plugins"][0]["docker#v5.14.0"]["environment"] = ["CUSTOM_ENV"]
        presets = {"another_rocm_host": preset}
        original = copy.deepcopy(presets)
        for count in (1, 3):
            for key, command in (
                ("command", "echo arbitrary"),
                ("commands", ["echo one", "echo two"]),
            ):
                with self.subTest(count=count, command_key=key):
                    actual = uploader.expand_steps(
                        [
                            {
                                "mirror_hardwares": "another_rocm_host",
                                "resources": {"gpus_per_node": count},
                                "env": {"TEST_MODE": "smoke"},
                                key: command,
                            }
                        ],
                        presets,
                    )[0]
                    self.assertEqual(actual["agents"]["queue"], "another-rocm-pool")
                    self.assertEqual(
                        actual["env"],
                        {
                            "AMD_CI_GPU_COUNT": str(count),
                            "AMD_CI_NODES": "1",
                            "TEST_MODE": "smoke",
                            "AMD_CI_EXCLUSIVE": "false",
                        },
                    )
                    self.assertIn(
                        "CUSTOM_ENV",
                        actual["plugins"][0]["docker#v5.14.0"]["environment"],
                    )
                    self.assertNotIn("commands", actual)
                    self.assertNotIn("shared_gpu_queue", actual)
                    self.assertNotIn("torch", actual["command"])
        self.assertEqual(presets, original)

    def test_two_node_sharing_rejects_single_container_executor(self):
        with self.assertRaisesRegex(SystemExit, "without plugins"):
            uploader.expand_steps(
                [
                    {
                        "mirror_hardwares": "mi300_2",
                        "resources": {"nodes": 2, "gpus_per_node": 1},
                        "command": "true",
                    }
                ],
                uploader.load_presets(),
            )

    def test_rejects_unsupported_hardware_and_invalid_count(self):
        for preset, count in (
            ("mi300_rdma", 2),
            ("l4_2", 2),
            ("mi300_2", 0),
            ("mi300_2", -1),
            ("mi300_2", "2"),
            ("mi300_2", True),
        ):
            with self.subTest(preset=preset, count=count), self.assertRaises(
                SystemExit
            ):
                uploader.expand_steps(
                    [
                        {
                            "mirror_hardwares": preset,
                            "resources": {"gpus_per_node": count},
                        }
                    ],
                    uploader.load_presets(),
                )

    def test_declared_capability_still_requires_supported_container_client(self):
        preset = copy.deepcopy(uploader.load_presets()["l4_2"])
        preset["resource_backend"] = "rocm"
        with self.assertRaisesRegex(SystemExit, "requires the Docker"):
            uploader.expand_steps(
                [
                    {
                        "mirror_hardwares": "incompatible",
                        "resources": {"gpus_per_node": 1},
                        "command": "true",
                    }
                ],
                {"incompatible": preset},
            )
        with self.assertRaises(SystemExit):
            uploader.expand_steps(
                [
                    {
                        "mirror_hardwares": "mi300_rdma",
                        "resources": {"gpus_per_node": 1},
                        "required_nodes": 1,
                        "command": "true",
                    }
                ],
                uploader.load_presets(),
            )


if __name__ == "__main__":
    unittest.main()
