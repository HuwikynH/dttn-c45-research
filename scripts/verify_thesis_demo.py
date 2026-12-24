#!/usr/bin/env python3
"""Independently check saved logits, graph reconstruction and per-flow joint outcomes."""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import pandas as pd
import torch

from xai_robustness.thesis_runtime import ThesisBundle, attention_profiles, compare_profiles, sha256, write_json
from xai_robustness.graph import edge_index_to_pairs, pairs_to_edge_index


def verify(bundle_path: Path, run_path: Path) -> dict:
    bundle = ThesisBundle(bundle_path)
    manifest = json.loads((run_path / "manifest.json").read_text())
    if manifest["status"] != "complete":
        raise ValueError("Evaluation did not complete")
    if manifest["bundle_sha256"] != sha256(bundle_path / "bundle.json"):
        raise ValueError("Evaluation references another bundle")
    for name, expected in manifest["files"].items():
        if sha256(run_path / name) != expected:
            raise ValueError(f"Evaluation checksum mismatch: {name}")
    x = torch.from_numpy(bundle.reference["x"])
    logit_checks = {}
    for name, entry in bundle.meta["models"].items():
        saved = torch.from_numpy(bundle.reference["edges_" + entry["spec"]["graph"]])
        rebuilt = bundle.graph(x, name)
        if not torch.equal(saved, rebuilt):
            raise ValueError(f"Saved and rebuilt clean graph differ for {name}")
        with torch.no_grad():
            logits = bundle.load_model(name)(x, saved).numpy()
        reference = bundle.reference["logits_" + name]
        if not np.allclose(logits, reference, atol=1e-6, rtol=1e-5):
            raise ValueError(f"Restored model logits differ for {name}")
        logit_checks[name] = float(np.max(np.abs(logits - reference)))
    counters, seen, invariant_max_js = defaultdict(Counter), set(), defaultdict(float)
    # Reconstruct adaptive graphs from the recorded edits, without reusing the
    # search routine, and verify its actual objective and prediction outputs.
    adaptive_checks = {}
    for identity, details in manifest.get("attack_details", {}).items():
        name, scenario, defense = identity.split("/")
        if scenario != "edge_adaptive":
            raise ValueError("Unexpected adaptive-attack audit identity")
        spec = bundle.meta["models"][name]["spec"]
        original = torch.from_numpy(bundle.reference["edges_" + spec["graph"]])
        base_pairs = edge_index_to_pairs(original)
        edits = [tuple(pair) for pair in details["inserted_pairs"]]
        labels = bundle.reference["y"]
        if len(edits) != len(set(edits)) or details["changed_pairs"] != len(edits):
            raise ValueError("Adaptive edit list contains duplicates or has the wrong count")
        budget = int(round(len(base_pairs) * manifest["parameters"]["edge_budget"]))
        if details["budget_pairs"] != budget or len(edits) > budget or details["base_pairs"] != len(base_pairs):
            raise ValueError("Adaptive edge budget mismatch")
        for pair in edits:
            if len(pair) != 2 or not 0 <= pair[0] < pair[1] < len(x) or pair in base_pairs:
                raise ValueError("Adaptive edge is not a new canonical pair")
            if labels[pair[0]] == labels[pair[1]]:
                raise ValueError("Adaptive edge does not join attack and benign flows")
        raw = pairs_to_edge_index(base_pairs | set(edits))
        clean = bundle.effective_graph(x, original, name, defense)
        attacked = bundle.effective_graph(x, raw, name, defense)
        model = bundle.load_model(name)
        with torch.no_grad():
            lc, ac = model(x, clean, return_attention=True)
            la, aa = model(x, attacked, return_attention=True)
            pc, pa = lc.softmax(-1)[:, 1].numpy(), la.softmax(-1)[:, 1].numpy()
        rows = np.flatnonzero((labels == 1) & (pc > manifest["parameters"]["threshold"]))
        if len(rows) != details["n_clean_detected_attack_targets"]:
            raise ValueError("Adaptive objective denominator mismatch")
        if len(rows):
            # Independent cross entropy using stable NumPy log-sum-exp.
            def objective(logits):
                values = logits.numpy()[rows].astype(np.float64)
                maximum = values.max(axis=1)
                return float(np.mean(maximum + np.log(np.exp(values-maximum[:, None]).sum(axis=1)) - values[:, 1]))
            before, after = objective(lc), objective(la)
            if not np.isclose(before, details["objective_start"], atol=1e-6, rtol=1e-5) or not np.isclose(after, details["objective_end"], atol=1e-6, rtol=1e-5):
                raise ValueError("Adaptive objective does not match reconstructed model outputs")
            if after + 1e-6 < before:
                raise ValueError("Adaptive search reduced its stated objective")
            values = [item["objective"] for item in details["trace"]]
            if any(b <= a for a, b in zip(values, values[1:])):
                raise ValueError("Accepted adaptive-search trace is not strictly improving")
        profiles0, profiles1 = attention_profiles(ac, len(x)), attention_profiles(aa, len(x))
        adaptive_checks[(name, scenario, defense)] = {
            "clean_probabilities": pc, "attacked_probabilities": pa,
            "clean_pairs": len(edge_index_to_pairs(clean)), "attacked_pairs": len(edge_index_to_pairs(attacked)),
            "explanations": [compare_profiles(a,b) for a,b in zip(profiles0, profiles1)]}
    n_records = 0
    immutable = {bundle.columns[i] for i in bundle.meta["invariant_columns"]}
    with (run_path / "per_flow.jsonl").open() as f:
        for line in f:
            r = json.loads(line)
            key = (r["model"], r["scenario"], r["defense"])
            identity = key + (r["flow_id"],)
            if identity in seen:
                raise ValueError(f"Duplicate flow record: {identity}")
            seen.add(identity)
            n_records += 1
            counters[key]["n_flows"] += 1
            before = {n["flow_id"] for n in r["clean"]["top3"]}
            after = {n["flow_id"] for n in r["attacked"]["top3"]}
            changed = before != after
            if changed != r["explanation"]["top3_changed"]:
                raise ValueError(f"Wrong top-3 change flag: {identity}")
            counters[key]["n_top3_changed"] += changed
            jaccard = len(before & after) / len(before | after) if before | after else 1.0
            if not np.isclose(jaccard, r["explanation"]["top3_jaccard"]):
                raise ValueError(f"Wrong top-3 Jaccard: {identity}")
            for state in ("clean", "attacked"):
                probability = r[state]["attack_probability"]
                if not 0 <= probability <= 1 or r[state]["prediction"] != int(probability > manifest["parameters"]["threshold"]):
                    raise ValueError(f"Wrong probability/prediction: {identity}")
            truth = r["truth"]
            expected = None
            if truth is not None and truth["binary"] == 1 and r["clean"]["prediction"] == 1:
                counters[key]["n_detected_clean"] += 1
                escaped = r["attacked"]["prediction"] == 0
                counters[key]["n_evaded"] += escaped
                expected = ("evaded" if escaped else "retained") + ("_changed" if changed else "_unchanged")
                counters[key]["n_" + expected] += 1
            if expected != r["joint_group"]:
                raise ValueError(f"Wrong joint group: {identity}")
            if truth is not None and truth["binary"] == 0 and r["clean"]["prediction"] == 0:
                counters[key]["n_benign_turned_attack"] += r["attacked"]["prediction"] == 1
            js = r["explanation"]["js"]
            if js is not None and not 0 <= js <= 1 + 1e-10:
                raise ValueError(f"Invalid JS: {identity}")
            if r["scenario"] == "edge_adaptive":
                if key not in adaptive_checks or r["feature_edits"]:
                    raise ValueError("Adaptive edge attack is missing its audit or edited node features")
                check = adaptive_checks[key]
                node = int(r["flow_id"].removeprefix("flow-"))
                for state in ("clean", "attacked"):
                    if not np.isclose(r[state]["attack_probability"],check[state+"_probabilities"][node],atol=1e-6):
                        raise ValueError("Adaptive prediction does not match reconstructed graph")
                expected_js = check["explanations"][node]["js"]
                if (js is None) != (expected_js is None) or (js is not None and not np.isclose(js,expected_js,atol=1e-9)):
                    raise ValueError("Adaptive attention does not match reconstructed graph")
            scoped = r["scenario"] in ("valid_pgd", "linf_m", "explain_m")
            if scoped and immutable.intersection(e["feature"] for e in r["feature_edits"]):
                raise ValueError(f"Feature edit changed an invariant column: {identity}")
            if scoped and bundle.meta["models"][r["model"]]["spec"]["att"] == "inv":
                if r["explanation"]["neighbour_set_changed"] or (js is not None and js > 1e-6):
                    raise ValueError(f"Protected IA explanation changed: {identity}")
                invariant_max_js[r["model"]] = max(invariant_max_js[r["model"]], js or 0.0)
    summary = pd.read_csv(run_path / "summary.csv")
    if len(summary) != manifest["n_comparisons"] or n_records != manifest["n_records"]:
        raise ValueError("Manifest and output counts differ")
    if len(summary) != len(counters):
        raise ValueError("Summary and per-flow comparisons differ")
    count_fields = ["n_flows", "n_top3_changed"]
    if manifest["ground_truth_available"]:
        count_fields += ["n_detected_clean", "n_evaded", "n_benign_turned_attack",
                         "n_retained_unchanged", "n_retained_changed", "n_evaded_unchanged", "n_evaded_changed"]
    for row in summary.to_dict("records"):
        key = row["model"], row["scenario"], row["defense"]
        for field in count_fields:
            if int(row[field]) != counters[key][field]:
                raise ValueError(f"Summary count differs: {key} / {field}")
        if key in adaptive_checks:
            details=manifest["attack_details"]["/".join(key)]
            for field,expected in [("adaptive_model_queries",details["n_model_queries"]),
                                   ("adaptive_inserted_pairs",details["changed_pairs"]),
                                   ("n_clean_edge_pairs",adaptive_checks[key]["clean_pairs"]),
                                   ("n_attacked_edge_pairs",adaptive_checks[key]["attacked_pairs"])]:
                if int(row[field])!=expected:
                    raise ValueError(f"Adaptive summary audit differs: {key} / {field}")
    result = {"status": "passed", "n_records": n_records, "n_comparisons": len(summary),
              "adaptive_comparisons_reconstructed": len(adaptive_checks),
              "max_restored_logit_error": logit_checks, "max_ia_feature_attack_js": dict(invariant_max_js),
              "bundle_sha256": manifest["bundle_sha256"],
              "checks": ["file hashes", "reference graph reconstruction", "restored logits",
                         "per-flow identities", "probability thresholds", "top-3 sets/Jaccard",
                         "joint outcomes and summary counts", "fixed feature columns", "IA feature invariance"]
              + (["adaptive edit budgets/endpoints", "adaptive graph/logit/attention reconstruction",
                  "adaptive objective and monotonic accepted trace"] if adaptive_checks else [])}
    write_json(run_path / "validation.json", result)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bundle", required=True, type=Path)
    p.add_argument("--run", required=True, type=Path)
    args = p.parse_args()
    torch.set_num_threads(2)
    try:
        result = verify(args.bundle, args.run)
        print(json.dumps(result, indent=2))
        return 0
    except Exception as exc:
        print(f"Validation failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
