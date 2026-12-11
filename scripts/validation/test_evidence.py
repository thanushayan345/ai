import csv
import json
import os
import runpy
from pathlib import Path
import signal
import subprocess
import sys
from tempfile import TemporaryDirectory
import time
import unittest


HERE = Path(__file__).parent


def command(script, *args):
    return [sys.executable, str(HERE / script), *map(str, args)]


def invoke(script, *args, **kwargs):
    return subprocess.run(command(script, *args), capture_output=True, text=True, **kwargs)


class EvidenceTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)

    def test_cpu_monitor_preserves_failure_and_reports_samples(self):
        result = invoke(
            "monitor_resources.py", "--no-gpu", "--interval", "0.02",
            "--output-dir", self.root, "--", sys.executable,
            "-c", "import time; data = bytearray(2**20); time.sleep(.1); raise SystemExit(7)",
        )
        self.assertEqual(result.returncode, 7, result.stderr)
        report = json.loads((self.root / "resource-summary.json").read_text())
        self.assertEqual(report["workload_exit_status"], 7)
        self.assertGreater(report["host_samples"], 1)
        self.assertGreater(report["max_sampled_process_rss_kib"], 0)
        self.assertIsNone(report["gpus"])
        if Path("/usr/bin/time").is_file():
            self.assertGreater(report["gnu_time_max_rss_kib"], 0)

    def test_gpu_fixture_keeps_devices_separate_and_marks_unsupported_metric(self):
        fixture = self.root / "nvidia-smi"
        fixture.write_text(
            "#!/bin/sh\ncase \"$1\" in\n"
            "*query-gpu*) printf '0, GPU-a, Tesla T4, 35, 15360, 5, 42, 28.5\\n"
            "1, GPU-b, Other, 100, 24576, 8, N/A, [Not Supported]\\n';;\n"
            "*query-compute-apps*) printf '%s, GPU-a, 12\\n' \"$WORKLOAD_PID\";;\nesac\n"
        )
        fixture.chmod(0o755)
        result = invoke(
            "monitor_resources.py", "--interval", "0.05", "--output-dir", self.root / "out",
            "--", sys.executable, "-c", "import time; time.sleep(.15)",
            env={**os.environ, "PATH": f"{self.root}:{os.environ['PATH']}"},
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        report = json.loads((self.root / "out/resource-summary.json").read_text())
        self.assertEqual([g["index"] for g in report["gpus"]], [0, 1])
        self.assertEqual(report["gpus"][1]["peak_sampled_device_vram_mib"], 100)
        self.assertIsNone(report["gpus"][1]["max_temperature_c"])
        old_pid = os.environ.get("WORKLOAD_PID")
        os.environ["WORKLOAD_PID"] = "123"
        try:
            functions = runpy.run_path(str(HERE / "monitor_resources.py"))
            rows = list(functions["gpu_samples"](str(fixture), 123))
            summaries = {}
            for row in rows:
                functions["accumulate_gpu"](summaries, row)
            self.assertEqual(summaries["GPU-a"]["peak_sampled_process_vram_mib"], 12)
            self.assertIsNone(summaries["GPU-b"]["peak_sampled_process_vram_mib"])
        finally:
            if old_pid is None:
                os.environ.pop("WORKLOAD_PID")
            else:
                os.environ["WORKLOAD_PID"] = old_pid

    def test_monitor_handles_sigterm_and_reaps_child(self):
        with subprocess.Popen(command(
            "monitor_resources.py", "--no-gpu", "--interval", "0.02", "--output-dir",
            self.root, "--", sys.executable, "-c", "import time; time.sleep(30)"
        )) as proc:
            try:
                deadline = time.monotonic() + 5
                host = self.root / "host-monitor.csv"
                pid = None
                while not pid and proc.poll() is None and time.monotonic() < deadline:
                    if host.is_file():
                        with host.open() as stream:
                            pid = next((row["pid"] for row in csv.DictReader(stream) if row["pid"]), None)
                    time.sleep(.02)
                self.assertIsNotNone(pid, "workload did not start")
                proc.send_signal(signal.SIGTERM)
                self.assertEqual(proc.wait(5), 143)
                self.assertFalse(Path(f"/proc/{pid}").exists())
            finally:
                if proc.poll() is None:
                    proc.kill()

    def test_manifest_detects_missing_modified_and_unexpected_files(self):
        (self.root / "nested").mkdir()
        (self.root / "nested/a.txt").write_text("alpha")
        (self.root / "b.txt").write_text("beta")
        result = invoke("generate_manifest.py", "create", "--root", self.root,
                        "--source-revision", "test-revision", "--run-id", "test-run")
        self.assertEqual(result.returncode, 0, result.stderr)
        manifest = json.loads((self.root / "manifest.json").read_text())
        self.assertEqual([item["path"] for item in manifest["files"]], ["b.txt", "nested/a.txt"])
        self.assertEqual(invoke("generate_manifest.py", "verify", "--root", self.root).returncode, 0)
        (self.root / "nested/a.txt").write_text("modified")
        (self.root / "b.txt").unlink()
        (self.root / "c.txt").write_text("new")
        result = invoke("generate_manifest.py", "verify", "--root", self.root)
        self.assertNotEqual(result.returncode, 0)
        for expectation in ("modified: nested/a.txt", "missing: b.txt", "unexpected: c.txt"):
            self.assertIn(expectation, result.stderr)

    def test_manifest_is_deterministic_and_checks_run_identity(self):
        (self.root / "artifact").write_text("stable")
        args = ("create", "--root", self.root, "--source-revision", "commit", "--run-id", "run")
        first = invoke("generate_manifest.py", *args)
        self.assertEqual(first.returncode, 0, first.stderr)
        manifest = self.root / "manifest.json"
        reference = manifest.read_bytes()
        second = invoke("generate_manifest.py", *args)
        self.assertEqual(second.returncode, 0, second.stderr)
        self.assertEqual(manifest.read_bytes(), reference)
        wrong_run = invoke("generate_manifest.py", "verify", "--root", self.root, "--run-id", "other")
        self.assertNotEqual(wrong_run.returncode, 0)
        self.assertIn("run_id", wrong_run.stderr)

    def test_manifest_rejects_symlink_artifact(self):
        (self.root / "outside").symlink_to("/proc/meminfo")
        result = invoke("generate_manifest.py", "create", "--root", self.root,
                        "--source-revision", "test-revision", "--run-id", "test-run")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("symlink", result.stderr)

    def test_summary_rejects_incompatible_report_and_exposes_missing_mandatory_case(self):
        cpu = self.root / "cpu.json"
        data = {"passed": True, "source_revision": "revision", "fixture_fingerprint": "fixture"}
        cpu.write_text(json.dumps(data))
        plan = self.root / "plan.json"
        plan.write_text(json.dumps({
            "schema_version": 1, "source_revision": "revision", "run_id": "id", "cases": [
                {"name": "cpu", "kind": "parity", "mandatory": True, "report": "cpu.json",
                 "fixture_fingerprint": "fixture"},
                {"name": "gpu", "kind": "parity", "mandatory": True},
            ],
        }))
        def summarize():
            run = invoke("summarize_results.py", "--plan", plan, "--output-dir", self.root)
            self.assertEqual(run.returncode, 0, run.stderr)
            return json.loads((self.root / "summary.json").read_text())

        report = summarize()
        self.assertEqual(report["status"], "PARTIAL")
        self.assertEqual([case["status"] for case in report["cases"]], ["PASS", "NOT_RUN"])
        self.assertTrue((self.root / "summary.csv").is_file())
        cpu.write_text(json.dumps({**data, "source_revision": "different"}))
        report = summarize()
        self.assertEqual(report["status"], "FAIL")
        self.assertIn("source_revision", report["cases"][0]["reason"])

    def test_benchmark_aggregation_compares_only_compatible_repetitions(self):
        shared = {
            "source_commit": "rev", "mode": "train", "build_profile": "release", "precision": "fp32",
            "fixture_fingerprint": "fixture", "batch_size": 2, "sequence_length": 16,
            "warmup_iterations": 1, "measured_iterations": 5, "seed": 42, "model_parameters": 200,
            "timing_scope": "synchronized_model_step_v1", "valid_tokens": 160,
        }
        plan = {"schema_version": 1, "source_revision": "rev", "run_id": "run", "cases": []}
        for name, backend, profile, values in (
            ("cpu", "cpu", "release", [10.0, 30.0]),
            ("cuda", "cuda", "release", [40.0, 60.0]),
            ("different-profile", "cuda", "debug", [60.0, 80.0]),
        ):
            document = {
                "schema_version": 1, "source_revision": "rev", "fixture_fingerprint": "fixture",
                "status": "PASS", "repetitions": [
                    {**shared, "backend": backend, "device": backend, "build_profile": profile,
                     "repeat_index": index, "status": "PASS", "elapsed_seconds": 160 / rate,
                     "tokens_per_second": rate}
                    for index, rate in enumerate(values)
                ],
            }
            report = f"{name}.json"
            (self.root / report).write_text(json.dumps(document))
            plan["cases"].append(
                {"name": name, "kind": "benchmark", "report": report, "backend": backend}
            )
        plan_path = self.root / "plan.json"
        plan_path.write_text(json.dumps(plan))
        result = invoke("summarize_results.py", "--plan", plan_path, "--output-dir", self.root)
        self.assertEqual(result.returncode, 0, result.stderr)
        summary = json.loads((self.root / "summary.json").read_text())
        cpu = summary["cases"][0]["benchmark"]
        self.assertEqual(cpu["successful_repetitions"], 2)
        self.assertEqual(cpu["tokens_per_second"]["median"], 20.0)
        self.assertEqual(len(summary["benchmark_speedups"]), 1)
        self.assertEqual(summary["benchmark_speedups"][0]["cuda_over_cpu"], 2.5)


if __name__ == "__main__":
    unittest.main()
