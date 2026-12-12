"""Focused checks for strict diagnostics and repaired acceptance."""
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import run_validation as runner


class RunnerAcceptanceTests(unittest.TestCase):
    def test_historical_strict_failure_is_separate_from_passed_repaired_controls(self):
        cases = [dict(name=stage, status="PASS") for stage in runner.REPAIR_STAGES]
        cases.append(dict(name="cuda-parity", status="FAIL", failure_kind="strict_numerical"))
        result = runner.repair_status("gpu", cases)
        self.assertEqual(result["original_strict_status"], "FAIL")
        self.assertEqual(result["methodology_status"], "PASS")
        self.assertEqual(result["independent_trajectory_status"], "UNRESOLVED")

    def test_cpu_and_incomplete_gpu_never_report_methodology_acceptance(self):
        cases = [dict(name=stage, status="PASS") for stage in runner.REPAIR_STAGES]
        cases.append(dict(name="cuda-parity", status="PASS"))
        self.assertEqual(runner.repair_status("cpu", cases)["methodology_status"], "PARTIAL")
        cases[0]["status"] = "NOT_RUN"
        self.assertEqual(runner.repair_status("gpu", cases)["methodology_status"], "PARTIAL")
        cases[0]["status"] = "FAIL"
        self.assertEqual(runner.repair_status("gpu", cases)["methodology_status"], "FAIL")

    def test_strict_failure_requires_a_compatible_numeric_report(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "parity.json"
            report = {"status": "FAIL", "source_revision": "rev",
                      "fixture_fingerprint": "fixture", "results": [{"passed": False}]}
            path.write_text(json.dumps(report))
            ctx = SimpleNamespace(revision="rev")
            self.assertTrue(runner.strict_numeric_failure(ctx, path, "fixture"))
            self.assertFalse(runner.strict_numeric_failure(ctx, path, "other"))
            path.write_text("{}")
            self.assertFalse(runner.strict_numeric_failure(ctx, path, "fixture"))


if __name__ == "__main__":
    unittest.main()
