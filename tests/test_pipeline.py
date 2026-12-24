"""Run with: PYTHONPATH=src python -m unittest discover -s tests -v"""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from xai_robustness.attacks import perturb_edges
from xai_robustness.cli import _load_config, main
from xai_robustness.data import FeaturePreprocessor, load_binary_sample
from xai_robustness.graph import build_knn_edge_index, edge_index_to_pairs
from xai_robustness.metrics import node_attention_stability
from xai_robustness.model import GATClassifier
from xai_robustness.thesis_runtime import ThesisBundle


def _synthetic_csv(path: Path, n_per_class: int = 60, seed: int = 0) -> None:
    rng = np.random.default_rng(seed)
    rows = []
    for label, shift in (("BENIGN", 0.0), ("DDOS-SYN_FLOOD", 3.0), ("MIRAI-UDPPLAIN", 3.5)):
        n = n_per_class if label == "BENIGN" else n_per_class // 2
        block = rng.normal(shift, 1.0, size=(n, 4))
        for row in block:
            rows.append({"f1": row[0], "f2": row[1], "f3": row[2], "f4": row[3],
                         "const": 1.0, "Label": label})
    frame = pd.DataFrame(rows)
    frame.loc[3, "f2"] = np.inf
    frame.loc[5, "f3"] = np.nan
    frame.to_csv(path, index=False)


class PreprocessorTest(unittest.TestCase):
    def test_statistics_come_from_train_only(self):
        train = np.array([[1.0, 5.0, np.nan], [3.0, 5.0, 2.0], [np.nan, 5.0, 4.0]])
        test = np.array([[np.nan, 9.0, np.nan], [100.0, 1.0, 100.0]])
        pre = FeaturePreprocessor().fit(train, ["a", "const_in_train", "c"])
        # Column constant in train is dropped even though it varies in test.
        self.assertEqual(pre.columns, ["a", "c"])
        np.testing.assert_allclose(pre.medians, [2.0, 3.0])
        imputed = pre._impute(test)
        np.testing.assert_allclose(imputed[0], [2.0, 3.0])  # train medians, not test values
        self.assertFalse(np.isnan(pre.transform(test)).any())

    def test_demo_csv_transform_accepts_read_only_pandas_arrays(self):
        bundle = object.__new__(ThesisBundle)
        bundle.columns = ["f1", "f2"]
        bundle.preprocessor = {
            "medians": [2.0, 4.0],
            "scaler_mean": [1.0, 2.0],
            "scaler_scale": [2.0, 2.0],
        }
        frame = pd.DataFrame({"f1": [np.inf, 3.0], "f2": [np.nan, 6.0]})
        transformed = bundle.transform_frame(frame).numpy()
        np.testing.assert_allclose(transformed, [[0.5, 1.0], [1.0, 2.0]])


class DataTest(unittest.TestCase):
    def test_sample_keeps_raw_values_and_binary_labels(self):
        with tempfile.TemporaryDirectory() as tmp:
            csv = Path(tmp) / "toy.csv"
            _synthetic_csv(csv)
            x, y, meta = load_binary_sample(csv, max_per_class=40, chunk_size=25, seed=1)
            self.assertEqual(sorted(np.bincount(y).tolist()), [40, 40])
            self.assertIn("const", meta["raw_feature_columns"])  # filtering is deferred to train split
            self.assertEqual(meta["label_column"], "Label")
            self.assertFalse(np.isinf(x).any())


class GraphAttackTest(unittest.TestCase):
    def setUp(self):
        self.x = np.random.default_rng(0).normal(size=(50, 6)).astype(np.float32)
        self.edges = build_knn_edge_index(self.x, neighbors=4)

    def test_knn_symmetric_without_self_loops(self):
        src, dst = self.edges.numpy()
        self.assertFalse((src == dst).any())
        directed = set(zip(src.tolist(), dst.tolist()))
        self.assertTrue(all((b, a) in directed for a, b in directed))

    def test_perturb_budget_and_determinism(self):
        pairs = edge_index_to_pairs(self.edges)
        for mode, sign in (("add", 1), ("delete", -1)):
            attacked, meta = perturb_edges(self.edges, 50, 0.1, mode, seed=3)
            again, _ = perturb_edges(self.edges, 50, 0.1, mode, seed=3)
            self.assertTrue(torch.equal(attacked, again))
            self.assertEqual(len(edge_index_to_pairs(attacked)), len(pairs) + sign * meta["changed_pairs"])
            self.assertEqual(meta["changed_pairs"], round(len(pairs) * 0.1))


class AttentionStabilityTest(unittest.TestCase):
    def test_identical_attention_is_perfectly_stable(self):
        edges = torch.tensor([[0, 1, 2, 0, 1], [1, 0, 0, 2, 2]])
        alpha = torch.tensor([[0.5], [0.7], [0.3], [0.5], [0.3]])
        result = node_attention_stability(edges, alpha, edges, alpha)
        self.assertAlmostEqual(result["node_js_mean"], 0.0)
        self.assertAlmostEqual(result["node_topk_jaccard_mean"], 1.0)
        self.assertEqual(result["n_nodes_changed"], 0)

    def test_layer1_attention_only_moves_where_neighbourhood_changed(self):
        torch.manual_seed(0)
        x = torch.randn(40, 6)
        edges = build_knn_edge_index(x.numpy(), neighbors=4)
        model = GATClassifier(6, hidden_channels=8, heads=2, dropout=0.0).eval()
        attacked, _ = perturb_edges(edges, 40, 0.1, "add", seed=1)
        with torch.no_grad():
            _, clean = model(x, edges, return_attention=True)
            _, pert = model(x, attacked, return_attention=True)
        layer1 = node_attention_stability(*clean[0], *pert[0])
        self.assertGreater(layer1["n_nodes_changed"], 0)
        self.assertAlmostEqual(layer1["node_js_unchanged_mean"], 0.0, places=5)
        self.assertGreater(layer1["node_js_changed_mean"], 0.0)


class CliTest(unittest.TestCase):
    def test_config_flattening(self):
        flat = _load_config("configs/pilot.yaml")
        self.assertEqual(flat["csv"], "data/raw/Merged01.csv")
        self.assertEqual(flat["attack_seeds"], [11, 12, 13])
        self.assertEqual(flat["neighbors"], 8)

    def test_end_to_end_baseline_and_attacks(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            csv = tmp / "toy.csv"
            _synthetic_csv(csv, n_per_class=80)
            base = tmp / "base"
            main(["baseline", "--csv", str(csv), "--max-per-class", "60", "--epochs", "3",
                  "--seeds", "1", "2", "--neighbors", "4", "--output-dir", str(base), "--cpu"])
            summary = json.loads((base / "summary.json").read_text())
            self.assertEqual(summary["summary"]["accuracy"]["n"], 2)
            ckpt = torch.load(base / "seed_1" / "model.pt", weights_only=False)
            self.assertNotIn("const", ckpt["feature_columns"])
            attack_dir = tmp / "att"
            main(["evaluate-attacks", "--run-dir", str(base), "--budgets", "0.05",
                  "--attack-seeds", "1", "2", "--output-dir", str(attack_dir), "--cpu"])
            records = json.loads((attack_dir / "attack_metrics.json").read_text())
            self.assertEqual(len(records), 2 * 2 * 2)  # model seeds x attack seeds x modes
            self.assertTrue((attack_dir / "attack_summary.csv").exists())
            main(["evaluate-features", "--run-dir", str(base), "--epsilons", "0.5", "--feature-seeds", "1",
                  "--output-dir", str(tmp / "feat"), "--cpu"])
            self.assertEqual(len(json.loads((tmp / "feat" / "attack_metrics.json").read_text())), 2 * 2)
            main(["evaluate-faithfulness", "--run-dir", str(base), "--faith-k", "1", "--faith-repeats", "2",
                  "--faith-conditions", "clean", "edge_add:0.05", "--faith-seeds", "1",
                  "--output-dir", str(tmp / "faith"), "--cpu"])
            faith = json.loads((tmp / "faith" / "faithfulness_metrics.json").read_text())
            self.assertEqual({r["condition"] for r in faith}, {"clean", "edge_add:0.05"})
            for row in records:
                self.assertLessEqual(row["n_evaded"], row["n_detected_clean"])
                if row["n_detected_clean"]:
                    self.assertAlmostEqual(row["evasion_rate"], row["n_evaded"] / row["n_detected_clean"])

    def test_data_seed_fixes_split_while_init_varies(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            csv = tmp / "toy.csv"
            _synthetic_csv(csv, n_per_class=80)
            fixed_data = tmp / "fixed_data"
            main(["baseline", "--csv", str(csv), "--max-per-class", "60", "--epochs", "2",
                  "--seeds", "1", "2", "--data-seed", "5", "--neighbors", "4",
                  "--output-dir", str(fixed_data), "--cpu"])
            with np.load(fixed_data / "data5_init1" / "pilot_split.npz", allow_pickle=False) as a, \
                    np.load(fixed_data / "data5_init2" / "pilot_split.npz", allow_pickle=False) as b:
                np.testing.assert_array_equal(a["x_test"], b["x_test"])
                np.testing.assert_array_equal(a["raw_label_test"], b["raw_label_test"])
            wa, wb = (torch.load(fixed_data / name / "model.pt", weights_only=False)["model_state"]
                      for name in ("data5_init1", "data5_init2"))
            self.assertFalse(all(torch.equal(wa[k], wb[k]) for k in wa))
            fixed_init = tmp / "fixed_init"
            main(["baseline", "--csv", str(csv), "--max-per-class", "60", "--epochs", "2",
                  "--seeds", "1", "2", "--init-seed", "5", "--neighbors", "4",
                  "--output-dir", str(fixed_init), "--cpu"])
            with np.load(fixed_init / "data1_init5" / "pilot_split.npz", allow_pickle=False) as c, \
                    np.load(fixed_init / "data2_init5" / "pilot_split.npz", allow_pickle=False) as d:
                self.assertFalse(np.array_equal(c["x_test"], d["x_test"]))


if __name__ == "__main__":
    unittest.main()


class FeatureAttackTest(unittest.TestCase):
    COLUMNS = ["Header_Length", "Protocol Type", "Time_To_Live", "Rate", "syn_flag_number", "TCP",
               "Tot sum", "Min", "Max", "AVG", "Std", "Tot size", "IAT", "Number", "Variance"]

    def _raw(self, n=40, seed=0):
        rng = np.random.default_rng(seed)
        avg = rng.uniform(60, 500, n)
        std = rng.uniform(0, 50, n)
        number = rng.choice([10.0, 100.0], n)
        cols = {"Header_Length": rng.uniform(0, 40, n), "Protocol Type": rng.choice([6.0, 17.0], n),
                "Time_To_Live": rng.uniform(30, 128, n), "Rate": rng.uniform(1, 1e4, n),
                "syn_flag_number": rng.uniform(0, 1, n), "TCP": rng.uniform(0, 1, n),
                "Tot sum": avg * number, "Min": avg - rng.uniform(0, 10, n), "Max": avg + rng.uniform(0, 10, n),
                "AVG": avg, "Std": std, "Tot size": avg, "IAT": rng.uniform(0, 1e-3, n),
                "Number": number, "Variance": std ** 2}
        return np.column_stack([cols[c] for c in self.COLUMNS])

    def test_edits_keep_flow_identities_and_fixed_fields(self):
        from xai_robustness.feature_attacks import perturb_features
        raw = self._raw()
        pre = FeaturePreprocessor().fit(raw, self.COLUMNS)
        x = pre.transform(raw)
        mask = np.arange(len(raw)) % 2 == 0
        new, meta = perturb_features(x, pre.state_dict(), mask, epsilon=1.0, seed=3)
        back = new.astype(np.float64) * pre.scaler.scale_ + pre.scaler.mean_
        c = {name: i for i, name in enumerate(pre.columns)}
        np.testing.assert_allclose(back[:, c["Variance"]], back[:, c["Std"]] ** 2, rtol=1e-3, atol=1e-2)
        np.testing.assert_allclose(back[:, c["Tot sum"]], back[:, c["AVG"]] * back[:, c["Number"]], rtol=1e-3)
        np.testing.assert_allclose(back[:, c["Tot size"]], back[:, c["AVG"]], rtol=1e-3)
        self.assertTrue((back[:, c["Min"]] <= back[:, c["AVG"]] + 1e-3).all())
        self.assertTrue((back[:, c["AVG"]] <= back[:, c["Max"]] + 1e-3).all())
        for fixed in ("Protocol Type", "syn_flag_number", "TCP", "Number"):
            np.testing.assert_allclose(back[:, c[fixed]], raw[:, c[fixed]], rtol=1e-4, atol=1e-4)
        np.testing.assert_array_equal(new[~mask], x[~mask])  # unselected flows untouched
        self.assertTrue((back[mask, c["AVG"]] >= raw[mask, c["AVG"]] - 1e-3).all())  # padding only grows
        self.assertGreater(meta["mean_l2_shift_std"], 0)
        same, _ = perturb_features(x, pre.state_dict(), mask, epsilon=0.0, seed=3)
        np.testing.assert_array_equal(same, x)


class FaithfulnessTest(unittest.TestCase):
    def test_batched_subgraph_logits_match_full_graph_deletion(self):
        from xai_robustness.faithfulness import _incoming, batched_target_logits
        torch.manual_seed(0)
        x = torch.randn(60, 5)
        edges = build_knn_edge_index(x.numpy(), neighbors=4)
        model = GATClassifier(5, hidden_channels=8, heads=2, dropout=0.0).eval()
        incoming = _incoming(edges)
        removals = [(node, incoming[node][0][:2]) for node in (0, 7, 33)]
        got = batched_target_logits(model, x, edges, removals, batch_size=2)
        for (node, removed), logits in zip(removals, got):
            keep = torch.ones(edges.shape[1], dtype=torch.bool)
            keep[torch.as_tensor(removed)] = False
            with torch.no_grad():
                expected = model(x, edges[:, keep])[node].numpy()
            np.testing.assert_allclose(logits, expected, atol=1e-5)

    def test_deletion_test_ranks_by_attention(self):
        from xai_robustness.faithfulness import deletion_test, summarize_deletion
        torch.manual_seed(1)
        x = torch.randn(50, 5)
        edges = build_knn_edge_index(x.numpy(), neighbors=4)
        model = GATClassifier(5, hidden_channels=8, heads=2, dropout=0.0).eval()
        per_node = deletion_test(model, x, edges, k_values=(1,), random_repeats=3)
        self.assertEqual(set(per_node["kind"]), {"top_l2", "top_l1", "bottom_l2", "random"})
        top = per_node[per_node.kind == "top_l2"].set_index("node")["removed_l2_attention"]
        bottom = per_node[per_node.kind == "bottom_l2"].set_index("node")["removed_l2_attention"]
        self.assertTrue((top >= bottom).all())
        self.assertIn("k1_top_l2_minus_random", summarize_deletion(per_node))


class PaperModelTest(unittest.TestCase):
    def test_anchored_gat_floors_self_weight_and_matches_format(self):
        from xai_robustness.model import AnchoredGATConv
        torch.manual_seed(0)
        conv = AnchoredGATConv(5, 4, heads=2, beta_min=0.6).eval()
        x = torch.randn(6, 5)
        edges = torch.tensor([[0, 1, 2, 3, 4], [1, 0, 1, 1, 0]])  # node 5 has no neighbours
        out, (e, a) = conv(x, edges, return_attention_weights=True)
        self.assertEqual(out.shape, (6, 8))
        beta = conv.beta().item()
        self.assertGreaterEqual(beta, 0.6)
        weights = {}
        for (s, d), w in zip(e.t().tolist(), a.mean(-1).tolist()):
            weights.setdefault(d, {})[s] = w
        for node in (0, 1):  # incoming weights (neighbours + self) sum to 1, self >= beta_min
            self.assertAlmostEqual(sum(weights[node].values()), 1.0, places=5)
            self.assertAlmostEqual(weights[node][node], beta, places=5)
        self.assertAlmostEqual(weights[5][5], 1.0)  # isolated node keeps its own message
        with torch.no_grad():
            own = conv.conv.lin(x[5:6]).view(1, 8) + conv.bias
        torch.testing.assert_close(out[5:6], own)

    def test_injected_neighbours_cannot_exceed_one_minus_beta(self):
        from xai_robustness.model import AnchoredGATConv
        torch.manual_seed(1)
        conv = AnchoredGATConv(3, 2, heads=1, beta_min=0.7).eval()
        x = torch.randn(30, 3)
        edges = torch.stack([torch.arange(1, 30), torch.zeros(29, dtype=torch.long)])  # 29 neighbours -> node 0
        _, (e, a) = conv(x, edges, return_attention_weights=True)
        incoming = a[(e[1] == 0) & (e[0] != 0)].sum().item()
        self.assertLessEqual(incoming, 0.3 + 1e-6)

    def test_batched_deletion_matches_full_graph_for_sa_gat(self):
        from xai_robustness.faithfulness import _incoming, batched_target_logits
        from xai_robustness.model import build_model
        torch.manual_seed(2)
        x = torch.randn(60, 5)
        edges = build_knn_edge_index(x.numpy(), neighbors=4)
        model = build_model("sa-gat", 5, 8, 2, 0.0, 0.5).eval()
        incoming = _incoming(edges)
        removals = [(node, incoming[node][0][:2]) for node in (0, 11, 40)]
        got = batched_target_logits(model, x, edges, removals)
        for (node, removed), logits in zip(removals, got):
            keep = torch.ones(edges.shape[1], dtype=torch.bool)
            keep[torch.as_tensor(removed)] = False
            with torch.no_grad():
                np.testing.assert_allclose(logits, model(x, edges[:, keep])[node].numpy(), atol=1e-5)

    def test_cross_mode_links_attack_to_benign_only(self):
        x = np.random.default_rng(0).normal(size=(40, 4)).astype(np.float32)
        labels = np.array([0] * 20 + [1] * 20)
        edges = build_knn_edge_index(x, neighbors=3)
        attacked, meta = perturb_edges(edges, 40, 0.2, "cross", seed=1, labels=labels)
        new = edge_index_to_pairs(attacked) - edge_index_to_pairs(edges)
        self.assertEqual(len(new), meta["changed_pairs"])
        self.assertGreater(len(new), 0)
        self.assertTrue(all(labels[a] != labels[b] for a, b in new))

    def test_multi_csv_drop_columns_minmax_and_all_models(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            a, b = tmp / "a.csv", tmp / "b.csv"
            _synthetic_csv(a, n_per_class=40, seed=1)
            _synthetic_csv(b, n_per_class=40, seed=2)
            for path in (a, b):  # add a leaking binary label column that must be dropped
                frame = pd.read_csv(path)
                frame["label_bin"] = (frame["Label"] != "BENIGN").astype(int)
                frame.to_csv(path, index=False)
            x, y, meta = load_binary_sample([a, b], max_per_class=60, seed=0, drop_columns=("label_bin",))
            self.assertEqual(meta["dropped_columns"], ["label_bin"])
            self.assertNotIn("label_bin", meta["raw_feature_columns"])
            self.assertEqual(sorted(np.bincount(y).tolist()), [60, 60])  # needs rows from both files
            pre = FeaturePreprocessor("minmax").fit(x, meta["raw_feature_columns"])
            scaled = pre.transform(x)
            self.assertAlmostEqual(float(scaled.min()), 0.0, places=5)
            self.assertAlmostEqual(float(scaled.max()), 1.0, places=5)
            state = pre.state_dict()
            back = scaled.astype(np.float64) * np.array(state["scaler_scale"]) + np.array(state["scaler_mean"])
            np.testing.assert_allclose(back, pre._impute(x), rtol=1e-4, atol=1e-4)
            for kind in ("sa-gat", "sage", "mlp"):
                out = tmp / kind
                main(["baseline", "--csv", str(a), str(b), "--drop-columns", "label_bin", "--max-per-class", "60",
                      "--epochs", "2", "--seeds", "1", "--neighbors", "4", "--model", kind, "--scaler", "minmax",
                      "--test-size", "0.15", "--val-size", "0.1765", "--output-dir", str(out), "--cpu"])
                ckpt = torch.load(out / "seed_1" / "model.pt", weights_only=False)
                self.assertEqual(ckpt["model_kind"], kind)
                main(["evaluate-attacks", "--run-dir", str(out), "--modes", "add", "cross", "--budgets", "0.05",
                      "--attack-seeds", "1", "--output-dir", str(tmp / f"{kind}_att"), "--cpu"])
                records = json.loads((tmp / f"{kind}_att" / "attack_metrics.json").read_text())
                self.assertEqual({r["mode"] for r in records}, {"add", "cross"})
                self.assertEqual({r["model"] for r in records}, {kind})


class EncodingTest(unittest.TestCase):
    def test_byte_order_mark_does_not_rename_dropped_id_column(self):
        with tempfile.TemporaryDirectory() as tmp:
            csv = Path(tmp) / "bom.csv"
            rows = ["id,f1,f2,attack_cat,label"]
            rows += [f"{i},{i % 7},{(i * 3) % 5},{'Normal' if i % 2 else 'DoS'},{0 if i % 2 else 1}" for i in range(40)]
            csv.write_text("﻿" + "\n".join(rows) + "\n", encoding="utf-8")
            _, _, meta = load_binary_sample(csv, label_column="attack_cat", max_per_class=20,
                                            drop_columns=("label", "id"))
            self.assertEqual(sorted(meta["dropped_columns"]), ["id", "label"])
            self.assertEqual(meta["raw_feature_columns"], ["f1", "f2"])


class DistanceGateTest(unittest.TestCase):
    def test_long_edges_get_almost_no_attention(self):
        from xai_robustness.model import build_model
        torch.manual_seed(0)
        x = torch.randn(30, 4) * 0.1
        x[29] += 10.0  # a far-away flow
        edges = build_knn_edge_index(x[:29].numpy(), neighbors=4)
        model = build_model("dg-gat", 4, 8, 2, 0.0, gate_gamma=1.0).eval()
        model.calibrate(x, edges)
        injected = torch.cat([edges, torch.tensor([[29, 0], [0, 29]])], dim=1)
        _, (_, (e2, a2)) = model(x, injected, return_attention=True)
        far = a2[(e2[0] == 29) & (e2[1] == 0)].mean().item()
        self.assertLess(far, 1e-6)

    def test_batched_deletion_matches_full_graph_for_dgsa_gat(self):
        from xai_robustness.faithfulness import _incoming, batched_target_logits
        from xai_robustness.model import build_model
        torch.manual_seed(3)
        x = torch.randn(60, 5)
        edges = build_knn_edge_index(x.numpy(), neighbors=4)
        model = build_model("dgsa-gat", 5, 8, 2, 0.0, 0.5, 1.0).eval()
        model.calibrate(x, edges)
        incoming = _incoming(edges)
        removals = [(node, incoming[node][0][:2]) for node in (1, 20, 59)]
        got = batched_target_logits(model, x, edges, removals)
        for (node, removed), logits in zip(removals, got):
            keep = torch.ones(edges.shape[1], dtype=torch.bool)
            keep[torch.as_tensor(removed)] = False
            with torch.no_grad():
                np.testing.assert_allclose(logits, model(x, edges[:, keep])[node].numpy(), atol=1e-5)

    def test_cross_near_injects_short_cross_class_edges(self):
        rng = np.random.default_rng(0)
        x = np.vstack([rng.normal(0, 1, (40, 3)), rng.normal(3, 1, (40, 3))]).astype(np.float32)
        labels = np.array([0] * 40 + [1] * 40)
        edges = build_knn_edge_index(x, neighbors=4, metric="euclidean")
        base = edge_index_to_pairs(edges)
        lengths = {}
        for mode in ("cross", "cross_near"):
            attacked, meta = perturb_edges(edges, 80, 0.1, mode, seed=2, labels=labels, features=x)
            new = edge_index_to_pairs(attacked) - base
            self.assertEqual(len(new), meta["changed_pairs"])
            self.assertTrue(all(labels[a] != labels[b] for a, b in new))
            lengths[mode] = np.mean([np.linalg.norm(x[a] - x[b]) for a, b in new])
        self.assertLess(lengths["cross_near"], lengths["cross"])

    def test_old_checkpoint_without_tau_still_loads(self):
        from xai_robustness.model import build_model, model_from_checkpoint
        model = build_model("gat", 5, 8, 2, 0.0)
        state = {k: v for k, v in model.state_dict().items() if k != "tau"}
        loaded = model_from_checkpoint({"model_state": state, "in_channels": 5, "hidden_channels": 8,
                                        "heads": 2, "dropout": 0.0})
        self.assertEqual(float(loaded.tau), 1.0)

    def test_cli_trains_and_attacks_dgsa_gat(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            csv = tmp / "toy.csv"
            _synthetic_csv(csv, n_per_class=60)
            out = tmp / "dgsa"
            main(["baseline", "--csv", str(csv), "--max-per-class", "50", "--epochs", "2", "--seeds", "1",
                  "--neighbors", "4", "--metric", "euclidean", "--model", "dgsa-gat", "--output-dir", str(out), "--cpu"])
            ckpt = torch.load(out / "seed_1" / "model.pt", weights_only=False)
            self.assertEqual((ckpt["model_kind"], ckpt["gate_gamma"], ckpt["anchor_min"]), ("dgsa-gat", 1.0, 0.5))
            self.assertNotEqual(float(ckpt["model_state"]["tau"]), 1.0)  # calibrated on the training graph
            main(["evaluate-attacks", "--run-dir", str(out), "--modes", "cross_near", "--budgets", "0.1",
                  "--attack-seeds", "1", "--output-dir", str(tmp / "att"), "--cpu"])
            main(["evaluate-faithfulness", "--run-dir", str(out), "--faith-k", "1", "--faith-repeats", "2",
                  "--faith-conditions", "clean", "edge_cross_near:0.1", "--faith-seeds", "1",
                  "--output-dir", str(tmp / "faith"), "--cpu"])
            self.assertTrue((tmp / "faith" / "faithfulness_metrics.json").exists())
            main(["baseline", "--csv", str(csv), "--max-per-class", "50", "--epochs", "2", "--seeds", "1",
                  "--neighbors", "4", "--model", "dg-gat", "--output-dir", str(tmp / "dg"), "--cpu"])
            dg = json.loads((tmp / "dg" / "seed_1" / "metrics.json").read_text())["run"]
            self.assertEqual((dg["learned_beta"], dg["anchor_min"], dg["gate_gamma"]), ([], None, 1.0))


class JSDistanceTest(unittest.TestCase):
    def test_matches_scipy_and_never_nan_for_near_identical_inputs(self):
        from scipy.spatial.distance import jensenshannon
        from xai_robustness.metrics import js_distance
        rng = np.random.default_rng(0)
        for _ in range(50):
            p, q = rng.random(12), rng.random(12)
            self.assertAlmostEqual(js_distance(p, q), float(jensenshannon(p / p.sum(), q / q.sum(), base=2.0)), places=9)
        p = np.array([4.79894243e-06, 4.43146098e-04, 1.19859114e-01, 2.4e-09, 0.0, 1.24450885e-02, 6.63033724e-02])
        q = p.copy()
        q[5] = 1.24450875e-02  # float32 rounding difference seen on GPU
        value = js_distance(p, q)
        self.assertTrue(np.isfinite(value))
        self.assertGreaterEqual(value, 0.0)
        self.assertLess(value, 1e-4)


class SelfOnlyAttentionTest(unittest.TestCase):
    def test_nodes_with_zero_neighbour_attention_are_counted_not_nan(self):
        edges = torch.tensor([[1, 2, 0, 0, 3], [0, 0, 1, 3, 0]])
        clean = torch.tensor([[0.0], [0.0], [1.0], [1.0], [0.0]])  # node 0: all neighbour weights 0
        attacked_edges = torch.tensor([[1, 2, 0, 0, 3, 4], [0, 0, 1, 3, 0, 0]])
        attacked = torch.tensor([[0.0], [0.0], [1.0], [1.0], [0.0], [0.0]])
        result = node_attention_stability(edges, clean, attacked_edges, attacked)
        self.assertEqual(result["n_nodes_self_only"], 1)
        self.assertTrue(all(v is None or np.isfinite(v) for k, v in result.items() if k.startswith("node_")))


class OfficialSplitTest(unittest.TestCase):
    def test_test_rows_come_only_from_the_test_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            train_csv, test_csv = tmp / "train.csv", tmp / "test.csv"
            _synthetic_csv(train_csv, n_per_class=80, seed=1)
            _synthetic_csv(test_csv, n_per_class=80, seed=2)
            out = tmp / "official"
            main(["baseline", "--csv", str(train_csv), "--test-csv", str(test_csv), "--max-per-class", "60",
                  "--max-per-class-test", "20", "--val-size", "0.2", "--epochs", "2", "--seeds", "1",
                  "--neighbors", "4", "--output-dir", str(out), "--cpu"])
            with np.load(out / "seed_1" / "pilot_split.npz", allow_pickle=False) as split:
                self.assertEqual(sorted(np.bincount(split["y_test"]).tolist()), [20, 20])
                meta = json.loads((out / "seed_1" / "metrics.json").read_text())
                self.assertEqual(meta["metadata"]["test_source"]["source_csv"], str(test_csv))
                self.assertIn("official partition", meta["run"]["split"])
                # Test features must be the test-file rows (after the train-fitted scaling).
                ckpt = torch.load(out / "seed_1" / "model.pt", weights_only=False)
                pre = ckpt["preprocessor"]
                test_raw = pd.read_csv(test_csv)[pre["kept_columns"]].replace([np.inf, -np.inf], np.nan)
                test_raw = test_raw.fillna(pd.Series(pre["medians"], index=pre["kept_columns"])).to_numpy()
                scaled = (test_raw - np.array(pre["scaler_mean"])) / np.array(pre["scaler_scale"])
                for row in split["x_test"]:
                    self.assertTrue(np.isclose(scaled, row, atol=1e-4).all(axis=1).any())


class DedupTest(unittest.TestCase):
    def test_duplicate_rows_are_dropped_across_chunks(self):
        with tempfile.TemporaryDirectory() as tmp:
            csv = Path(tmp) / "dup.csv"
            rows = [{"f1": i % 5, "f2": (i % 5) * 2, "Label": "DDOS" if i % 2 else "BENIGN", "id": i} for i in range(200)]
            pd.DataFrame(rows).to_csv(csv, index=False)
            x, y, meta = load_binary_sample(csv, max_per_class=100, chunk_size=30, drop_columns=("id",), dedup=True)
            self.assertEqual(len(np.unique(x, axis=0)), len(x))  # no repeated feature rows left
            self.assertEqual(meta["dedup"]["rows_read"], 200)
            self.assertEqual(meta["dedup"]["duplicates_dropped"], 200 - len(x))
            x_all, _, _ = load_binary_sample(csv, max_per_class=100, chunk_size=30, drop_columns=("id",))
            self.assertEqual(len(x_all), 200)  # default behaviour unchanged


class FeaturePGDTest(unittest.TestCase):
    def _setup(self):
        from xai_robustness.model import build_model
        raw = FeatureAttackTest()._raw(n=60, seed=4)
        labels = np.array([0] * 30 + [1] * 30)
        raw[labels == 1, FeatureAttackTest.COLUMNS.index("Rate")] *= 5  # make classes separable
        pre = FeaturePreprocessor("minmax").fit(raw, FeatureAttackTest.COLUMNS)
        x = torch.from_numpy(pre.transform(raw))
        edges = build_knn_edge_index(x.numpy(), neighbors=4, metric="euclidean")
        torch.manual_seed(0)
        model = build_model("dgsa-gat", x.shape[1], 8, 2, 0.0, 0.5, 1.0)
        model.calibrate(x, edges)
        optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
        y = torch.from_numpy(labels)
        for _ in range(100):
            optimizer.zero_grad()
            torch.nn.functional.cross_entropy(model(x, edges), y).backward()
            optimizer.step()
        return pre, raw, labels, x, edges, model.eval()

    def test_zero_edit_is_identity_and_attack_respects_constraints(self):
        from xai_robustness.feature_pgd import FlowEditor, pgd_feature_attack
        pre, raw, labels, x, edges, model = self._setup()
        rows = np.flatnonzero(labels == 1)
        editor = FlowEditor(pre.state_dict(), torch.device("cpu"))
        zero = {"log_f": torch.zeros(len(rows)), "g": torch.ones(len(rows)), "u_ttl": torch.zeros(len(rows)),
                "v_hdr": torch.zeros(len(rows))}
        torch.testing.assert_close(editor.apply(x, torch.as_tensor(rows), zero, 1.0), x, atol=1e-5, rtol=1e-5)
        x_adv, meta = pgd_feature_attack(model, x, edges, rows, pre.state_dict(), epsilon=1.0, steps=20)
        torch.testing.assert_close(x_adv[labels == 0], x[labels == 0])  # benign flows untouched
        state = pre.state_dict()
        back = x_adv.numpy().astype(np.float64) * np.array(state["scaler_scale"]) + np.array(state["scaler_mean"])
        c = {name: i for i, name in enumerate(pre.columns)}
        np.testing.assert_allclose(back[:, c["Variance"]], back[:, c["Std"]] ** 2, rtol=1e-3, atol=1e-2)
        np.testing.assert_allclose(back[:, c["Tot sum"]], back[:, c["AVG"]] * back[:, c["Number"]], rtol=1e-3)
        for fixed in ("Protocol Type", "syn_flag_number", "TCP", "Number"):
            np.testing.assert_allclose(back[:, c[fixed]], raw[:, c[fixed]], rtol=1e-4, atol=1e-4)
        ratio = back[rows, c["AVG"]] / raw[rows, c["AVG"]]
        self.assertTrue(((ratio > 1 - 1e-4) & (ratio < 2 + 1e-4)).all())  # padding within [1, 1 + eps]
        with torch.no_grad():
            clean = model(x, edges)[rows]
            adv = model(x_adv, edges)[rows]
        self.assertGreater(float((adv[:, 0] - adv[:, 1]).mean()), float((clean[:, 0] - clean[:, 1]).mean()))

    def test_cli_runs_pgd_with_graph_rebuild(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            csv = tmp / "toy.csv"
            _synthetic_csv(csv, n_per_class=60)
            out = tmp / "base"
            main(["baseline", "--csv", str(csv), "--max-per-class", "50", "--epochs", "2", "--seeds", "1",
                  "--neighbors", "4", "--model", "gat", "--output-dir", str(out), "--cpu"])
            main(["evaluate-feature-pgd", "--run-dir", str(out), "--pgd-epsilons", "0.5", "--pgd-steps", "3",
                  "--output-dir", str(tmp / "pgd"), "--cpu"])
            records = json.loads((tmp / "pgd" / "attack_metrics.json").read_text())
            self.assertEqual({r["mode"] for r in records}, {"pgd_fixed", "pgd_rebuild"})


class DefenceTest(unittest.TestCase):
    def test_purify_edges_drops_long_edges_only(self):
        from xai_robustness.graph import edge_lengths, purify_edges
        x = torch.tensor([[0.0, 0.0], [0.1, 0.0], [5.0, 0.0]])
        edges = torch.tensor([[0, 1, 0, 2], [1, 0, 2, 0]])
        kept = purify_edges(x, edges, 1.0)
        self.assertEqual(kept.t().tolist(), [[0, 1], [1, 0]])
        self.assertTrue((edge_lengths(x, kept) <= 1.0).all())

    def test_linf_pgd_stays_in_radius_and_only_moves_rows(self):
        from xai_robustness.feature_pgd import pgd_linf
        from xai_robustness.model import build_model
        torch.manual_seed(0)
        x = torch.rand(40, 5)
        edges = build_knn_edge_index(x.numpy(), neighbors=4)
        model = build_model("gat", 5, 8, 2, 0.0).eval()
        rows = np.arange(20, 40)
        x_adv = pgd_linf(model, x, edges, rows, epsilon=0.1, steps=5)
        torch.testing.assert_close(x_adv[:20], x[:20])
        self.assertLessEqual(float((x_adv - x).abs().max()), 0.1 + 1e-6)

    def test_adversarial_training_and_purified_evaluation_run_end_to_end(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            csv = tmp / "toy.csv"
            _synthetic_csv(csv, n_per_class=60)
            out = tmp / "adv"
            main(["baseline", "--csv", str(csv), "--max-per-class", "50", "--epochs", "3", "--seeds", "1",
                  "--neighbors", "4", "--metric", "euclidean", "--model", "gat", "--adv-edge-budget", "0.05",
                  "--adv-feature-eps", "0.1", "--adv-feature-steps", "2", "--output-dir", str(out), "--cpu"])
            run = json.loads((out / "seed_1" / "metrics.json").read_text())["run"]
            self.assertEqual((run["adv_edge_budget"], run["adv_feature_eps"]), (0.05, 0.1))
            self.assertIn("q99", run["train_edge_length_quantiles"])
            main(["evaluate-attacks", "--run-dir", str(out), "--modes", "cross", "--budgets", "0.1",
                  "--attack-seeds", "1", "--purify-quantile", "0.99", "--output-dir", str(tmp / "att"), "--cpu"])
            records = json.loads((tmp / "att" / "attack_metrics.json").read_text())
            self.assertEqual(records[0]["purify_quantile"], 0.99)
            main(["evaluate-feature-pgd", "--run-dir", str(out), "--attack-space", "linf", "--pgd-epsilons", "0.1",
                  "--pgd-steps", "2", "--graph-modes", "rebuild", "--purify-quantile", "0.99",
                  "--output-dir", str(tmp / "pgd"), "--cpu"])
            self.assertEqual(json.loads((tmp / "pgd" / "attack_metrics.json").read_text())[0]["mode"], "linf_rebuild")


class KnnBackendTest(unittest.TestCase):
    def test_torch_backend_matches_sklearn(self):
        x = np.random.default_rng(3).normal(size=(300, 7)).astype(np.float32)
        for metric in ("euclidean", "cosine"):
            for symmetric in (True, False):
                a = build_knn_edge_index(x, neighbors=10, metric=metric, symmetric=symmetric)
                b = build_knn_edge_index(x, neighbors=10, metric=metric, symmetric=symmetric, backend="torch")
                self.assertTrue(torch.equal(a, b), (metric, symmetric))
        self.assertEqual(build_knn_edge_index(x, neighbors=10, metric="euclidean", symmetric=False).shape[1], 300 * 11)
