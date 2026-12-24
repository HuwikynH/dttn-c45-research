"""Checkpoint portability, protected attention and the thesis demo output contract."""
from __future__ import annotations

import contextlib
import io
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch
import yaml

from xai_robustness.graph import build_knn_edge_index
from xai_robustness.thesis_runtime import (
    JOINT_GROUPS, PRESETS, ThesisBundle, attention_profiles, compare_profiles,
    evaluate_bundle, joint_group, prepare_bundle,
)

VERIFY_SPEC = importlib.util.spec_from_file_location(
    "verify_thesis_demo", Path(__file__).resolve().parents[1] / "scripts/verify_thesis_demo.py")
VERIFY_MODULE = importlib.util.module_from_spec(VERIFY_SPEC)
VERIFY_SPEC.loader.exec_module(VERIFY_MODULE)


def dataset(path):
    rng = np.random.default_rng(42)
    n = 160
    label = np.arange(n) % 2
    avg = rng.uniform(80, 300, n)
    std = rng.uniform(3, 20, n)
    number = rng.integers(2, 20, n).astype(float)
    frame = pd.DataFrame({
        "Header_Length": rng.uniform(8, 25, n), "Time_To_Live": rng.uniform(40, 100, n),
        "Rate": rng.uniform(100, 2000, n), "IAT": rng.uniform(0.001, 0.02, n),
        "Min": avg - 5, "Max": avg + 5, "AVG": avg, "Std": std, "Variance": std ** 2,
        "Tot size": avg, "Tot sum": avg * number, "Number": number,
        **{c: rng.integers(0, 5, n).astype(float) for c in ("ack_count", "syn_count", "fin_count", "rst_count")},
        # Many repeated exact keys exercise the real CICIoT degeneracy.
        "syn_flag_number": label.astype(float),
        "fin_flag_number": label.astype(float),
        "Protocol Type": rng.integers(0, 2, n) * 11 + 6,
        "TCP": rng.integers(0, 2, n).astype(float),
        "Label": np.where(label, "DDOS-SYN_FLOOD", "BENIGN"),
    })
    frame.to_csv(path, index=False)
    return frame


class BundleIntegrationTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.tmp.name)
        cls.csv = cls.root / "toy.csv"
        cls.frame = dataset(cls.csv)
        cls.config = cls.root / "config.yaml"
        cls.config.write_text(yaml.safe_dump({
            "dataset": {"path": str(cls.csv), "label_column": "Label", "max_per_class": 60,
                        "scaler": "minmax", "test_size": 0.2, "val_size": 0.2},
            "graph": {"neighbors": 3, "metric": "euclidean", "symmetric": True},
            "model": {"hidden_channels": 8, "heads": 2, "dropout": 0.1},
            "training": {"epochs": 3, "patience": 2, "learning_rate": 0.01},
        }))
        cls.path = cls.root / "bundle"
        with contextlib.redirect_stdout(io.StringIO()):
            prepare_bundle(cls.config, cls.path, models=list(PRESETS), seed=6)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_all_presets_restore_exact_logits_without_original_data_or_training(self):
        bundle = ThesisBundle(self.path)
        x = torch.from_numpy(bundle.reference["x"])
        with patch("lab.Lab.train", side_effect=AssertionError("must not train")):
            for name, entry in bundle.meta["models"].items():
                graph = torch.from_numpy(bundle.reference["edges_" + entry["spec"]["graph"]])
                with torch.no_grad():
                    logits = bundle.load_model(name)(x, graph)
                np.testing.assert_array_equal(logits.numpy(), bundle.reference["logits_" + name])
        self.assertEqual(bundle.meta["purpose"], "thesis_demo_reconstruction")

    def test_preprocessing_preserves_feature_order_and_train_only_imputation(self):
        bundle = ThesisBundle(self.path)
        frame = self.frame.iloc[:4].copy()
        col = bundle.columns[0]
        frame.loc[frame.index[0], col] = np.nan
        a = bundle.transform_frame(frame)
        b = bundle.transform_frame(frame[list(reversed(frame.columns))])
        torch.testing.assert_close(a, b)
        i = bundle.columns.index(col)
        p = bundle.preprocessor
        expected = (p["medians"][i] - p["scaler_mean"][i]) / p["scaler_scale"][i]
        self.assertAlmostEqual(a[0, i].item(), expected, places=5)
        with self.assertRaisesRegex(ValueError, "Missing model features"):
            bundle.transform_frame(frame.drop(columns=col))

    def test_checksum_rejects_tampered_checkpoint(self):
        import shutil
        with tempfile.TemporaryDirectory() as tmp:
            copy = Path(tmp) / "bundle"
            shutil.copytree(self.path, copy)
            with (copy / "ia.pt").open("ab") as f:
                f.write(b"corrupted")
            with self.assertRaisesRegex(ValueError, "checksum mismatch"):
                ThesisBundle(copy)

    def test_ia_attention_is_invariant_but_messages_still_receive_editable_features(self):
        bundle = ThesisBundle(self.path)
        x = torch.from_numpy(bundle.reference["x"])
        new = x.clone()
        new[:, bundle.meta["editable_columns"]] += 0.7
        e0, e1 = bundle.graph(x, "ia"), bundle.graph(new, "ia")
        self.assertTrue(torch.equal(e0, torch.from_numpy(bundle.reference["edges_inv"])))
        self.assertTrue(torch.equal(e0, e1))
        with torch.no_grad():
            l0, a0 = bundle.load_model("ia")(x, e0, return_attention=True)
            l1, a1 = bundle.load_model("ia")(new, e1, return_attention=True)
        for left, right in zip(attention_profiles(a0, len(x)), attention_profiles(a1, len(x))):
            comp = compare_profiles(left, right)
            self.assertFalse(comp["top3_changed"])
            if comp["js"] is not None:
                self.assertLess(comp["js"], 1e-6)
        self.assertGreater(float((l1 - l0).abs().max()), 1e-6)

    def test_full_runner_contract_is_deterministic_and_joint_counts_match(self):
        results = []
        with contextlib.redirect_stdout(io.StringIO()):
            for _ in range(2):
                out = self.root / ("eval_" + str(len(results)))
                manifest = evaluate_bundle(self.path, out, models=["gat", "dgsa", "ia"],
                                           scenarios=["clean", "edge_cross", "edge_adaptive", "edge_delete", "valid_pgd", "linf_m", "explain_m"],
                                           defenses=["none", "q99"], steps=2)
                self.assertEqual(manifest["status"], "complete")
                self.assertEqual(VERIFY_MODULE.verify(self.path, out)["status"], "passed")
                self.assertFalse(manifest["protocol"]["training_during_evaluation"])
                rows = pd.read_csv(out / "summary.csv")
                self.assertEqual(len(rows), 42)
                for row in rows.to_dict("records"):
                    self.assertEqual(sum(row["n_" + g] for g in JOINT_GROUPS), row["n_detected_clean"])
                    if row["scenario"] == "clean":
                        self.assertEqual(row["n_top3_changed"], 0)
                        self.assertEqual(row["n_evaded"], 0)
                content = (out / "per_flow.jsonl").read_text()
                records = [json.loads(line) for line in content.splitlines()]
                self.assertEqual(len(records), manifest["n_records"])
                bundle = ThesisBundle(self.path)
                immutable = {bundle.columns[i] for i in bundle.meta["invariant_columns"]}
                for rec in records:
                    if rec["scenario"] in ("valid_pgd", "linf_m", "explain_m"):
                        self.assertFalse(immutable.intersection(e["feature"] for e in rec["feature_edits"]))
                    self.assertTrue(rec["truth"]["evaluation_only"])
                results.append(content)
        self.assertEqual(*results)

    def test_unlabeled_csv_supports_inference_but_rejects_oracle_attacks(self):
        csv = self.root / "unlabeled.csv"
        self.frame.iloc[:8].drop(columns="Label").to_csv(csv, index=False)
        with contextlib.redirect_stdout(io.StringIO()):
            out = self.root / "unlabeled_evaluation"
            result = evaluate_bundle(self.path, out, models=["ia"], scenarios=["clean"], defenses=["none"], csv=csv)
        self.assertFalse(result["ground_truth_available"])
        first = json.loads((out / "per_flow.jsonl").read_text().splitlines()[0])
        self.assertIsNone(first["truth"])
        self.assertIsNone(first["joint_group"])
        with self.assertRaisesRegex(ValueError, "ground-truth labels"):
            evaluate_bundle(self.path, self.root / "rejected", models=["ia"], scenarios=["edge_cross"], csv=csv)

    def test_adaptive_edge_audit_is_reconstructed_and_tampering_is_rejected(self):
        out=self.root/'adaptive_audit_check'
        with contextlib.redirect_stdout(io.StringIO()):
            evaluate_bundle(self.path,out,models=['gat-at','dgsa-at','ia-at'],
                            scenarios=['edge_adaptive'],defenses=['none','q99'],steps=2)
        result=VERIFY_MODULE.verify(self.path,out)
        self.assertEqual(result['adaptive_comparisons_reconstructed'],6)
        manifest=json.loads((out/'manifest.json').read_text())
        self.assertTrue(all(info['adversarial_training'] for info in manifest['model_training'].values()))
        details=next(iter(manifest['attack_details'].values()))
        details['budget_pairs']+=1
        (out/'manifest.json').write_text(json.dumps(manifest))
        with self.assertRaisesRegex(ValueError,'budget mismatch'):
            VERIFY_MODULE.verify(self.path,out)
        self.assertFalse((self.root / "rejected").exists())

    def test_existing_output_is_preserved(self):
        with self.assertRaisesRegex(ValueError, "already exists"):
            prepare_bundle(self.config, self.path)

    def test_independent_verifier_catches_wrong_summary_even_with_updated_checksum(self):
        from xai_robustness.thesis_runtime import sha256
        out = self.root / "wrong_summary"
        with contextlib.redirect_stdout(io.StringIO()):
            evaluate_bundle(self.path, out, models=["ia"], scenarios=["clean"], defenses=["none"])
        summary = pd.read_csv(out / "summary.csv")
        summary.loc[0, "n_flows"] += 1
        summary.to_csv(out / "summary.csv", index=False)
        manifest = json.loads((out / "manifest.json").read_text())
        manifest["files"]["summary.csv"] = sha256(out / "summary.csv")
        (out / "manifest.json").write_text(json.dumps(manifest))
        with self.assertRaisesRegex(ValueError, "Summary count differs"):
            VERIFY_MODULE.verify(self.path, out)


class ExplanationContractTest(unittest.TestCase):
    def test_self_weight_is_excluded_and_ties_use_node_index(self):
        edges = torch.tensor([[3, 2, 1, 0], [0, 0, 0, 0]])
        weights = torch.tensor([[0.1], [0.1], [0.1], [0.7]])
        p = attention_profiles([(edges, weights)], 4)[0]
        self.assertEqual([n for n, _ in p["top"]], [1, 2, 3])
        self.assertAlmostEqual(sum(p["weights"].values()), 1.0)
        self.assertNotIn(0, p["weights"])

    def test_empty_explanation_is_explicit_instead_of_nan(self):
        p = attention_profiles([(torch.tensor([[0], [0]]), torch.tensor([[1.0]]))], 1)[0]
        result = compare_profiles(p, p)
        self.assertIsNone(result["js"])
        self.assertEqual(result["clean_status"], "no_neighbours")

    def test_all_four_joint_outcomes_and_exclusions(self):
        self.assertEqual(joint_group(1, 1, 1, False), "retained_unchanged")
        self.assertEqual(joint_group(1, 1, 1, True), "retained_changed")
        self.assertEqual(joint_group(1, 1, 0, False), "evaded_unchanged")
        self.assertEqual(joint_group(1, 1, 0, True), "evaded_changed")
        self.assertIsNone(joint_group(0, 1, 0, True))
        self.assertIsNone(joint_group(1, 0, 0, True))
        self.assertIsNone(joint_group(None, 1, 0, True))

    def test_explicit_cpu_graph_does_not_use_available_cuda(self):
        x = np.random.default_rng(1).normal(size=(12, 3)).astype(np.float32)
        with patch("torch.cuda.is_available", return_value=True):
            edges = build_knn_edge_index(x, neighbors=3, backend="torch", device="cpu")
        self.assertEqual(edges.device.type, "cpu")

    def test_repeated_key_graph_is_independent_of_array_layout_and_breaks_ties_by_id(self):
        x = np.repeat(np.array([[0.1, 0.3], [0.8, 0.5]], dtype=np.float32), 12, axis=0)
        options = dict(neighbors=3, metric="euclidean", symmetric=False, backend="torch",
                       device="cpu", stable_ties=True)
        a = build_knn_edge_index(np.ascontiguousarray(x), **options)
        b = build_knn_edge_index(np.asfortranarray(x), **options)
        self.assertTrue(torch.equal(a, b))
        for node in range(12):
            expected = [i for i in range(12) if i != node][:4]
            self.assertEqual(sorted(a[1, a[0] == node].tolist()), expected)


if __name__ == "__main__":
    unittest.main()
