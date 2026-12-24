"""Result integrity and failure propagation for the offline thesis testbed."""
from __future__ import annotations

import argparse
import csv
import importlib.util
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch


def load(name):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).resolve().parents[1] / "scripts" / (name + ".py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


summary = load("summarize_thesis_demo")
testbed = load("run_thesis_testbed")


class TestbedResultTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.run = self.root / "evaluation"
        self.run.mkdir()
        self.row = {"model": "ia", "scenario": "linf_m", "defense": "none", "n_flows": "4",
                    "n_detected_clean": "2", "n_evaded": "1", "evasion_rate": "0.5",
                    "n_retained_unchanged": "1", "n_retained_changed": "0",
                    "n_evaded_unchanged": "1", "n_evaded_changed": "0",
                    "mean_js": "0", "mean_top3_jaccard": "1",
                    "clean_macro_f1": "1", "attacked_macro_f1": "0.7333",
                    "clean_accuracy": "1", "attacked_accuracy": "0.75", "attacked_fpr": "0"}
        self.write_result()

    def tearDown(self):
        self.tmp.cleanup()

    def write_result(self):
        with (self.run / "summary.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(self.row))
            writer.writeheader()
            writer.writerow(self.row)
        (self.run / "manifest.json").write_text(json.dumps({
            "status": "complete", "ground_truth_available": True, "bundle_sha256": "bundle",
            "n_comparisons": 1, "files": {"summary.csv": summary.digest(self.run / "summary.csv")},
        }))
        (self.run / "validation.json").write_text(json.dumps({
            "status": "passed", "bundle_sha256": "bundle", "n_records": 4, "n_comparisons": 1,
        }))

    def test_report_keeps_escaped_but_unchanged_explanation_visible(self):
        out = self.root / "report"
        summary.summarize(self.run, out)
        text = (out / "report.md").read_text()
        self.assertIn("1/2", text)
        self.assertIn("| ia / linf_m / none | 1 | 0 | 1 | 0 | 2 |", text)
        with self.assertRaises(ValueError):
            summary.summarize(self.run, out)

    def test_modified_result_is_rejected(self):
        with (self.run / "summary.csv").open("a") as f:
            f.write("tampered\n")
        with self.assertRaisesRegex(ValueError, "changed"):
            summary.summarize(self.run, self.root / "report")
        self.assertFalse((self.root / "report").exists())

    def test_joint_count_and_rate_must_match_denominator(self):
        for field, value in [("n_evaded_changed", "1"), ("evasion_rate", "0.1")]:
            original = self.row[field]
            self.row[field] = value
            self.write_result()
            with self.assertRaises(ValueError):
                summary.summarize(self.run, self.root / "report")
            self.row[field] = original

    def test_failed_verification_stops_report_stage_and_records_failure(self):
        bundle = self.root / "bundle"
        bundle.mkdir()
        (bundle / "bundle.json").write_text("{}")
        args = argparse.Namespace(bundle=bundle, out=self.root / "testbed", threads=2, steps=1,
                                  models=["ia"], scenarios=["clean"], defenses=["none"])
        with patch.object(testbed.subprocess, "run", side_effect=[subprocess.CompletedProcess([], 0),
                                                                 subprocess.CompletedProcess([], 1)]) as mocked:
            self.assertEqual(testbed.run(args), 1)
            self.assertEqual(mocked.call_count, 2)
        state = json.loads((args.out / "testbed.json").read_text())
        self.assertEqual(state["status"], "failed")
        self.assertEqual([s["stage"] for s in state["stages"]], ["evaluate", "verify"])
        self.assertFalse((args.out / "report").exists())


if __name__ == "__main__":
    unittest.main()
