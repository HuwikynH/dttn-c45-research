#!/usr/bin/env python3
"""Measure IA consistency on one fixed split; reuse init 6 and fit only init 101/102."""
from __future__ import annotations

import argparse
import csv
import itertools
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
import numpy as np
import torch
from xai_robustness.metrics import classification_metrics
from xai_robustness.thesis_experiments import fixed_lab
from xai_robustness.thesis_runtime import assemble_lab_model, sha256, write_json
from summarize_init_consistency import profiles, compare


def csv_out(path,rows):
    with path.open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bundle",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    torch.set_num_threads(2)
    if args.out.exists():raise ValueError("Use a new output directory")
    args.out.mkdir(parents=True)
    design={"data_seed":6,"init_seeds":[6,101,102],"reuse_init_6":True,
            "interpretation":"Within IA only; three dependent pairs, descriptive, no baseline superiority claim"}
    write_json(args.out/"design.json",design)
    bundle,lab,identity=fixed_lab(args.bundle)
    write_json(args.out/"split_identity.json",identity)
    x,y=lab.data["test"];edges=lab.edges("test","inv")
    spec=bundle.meta["models"]["ia"]["spec"]
    results={};seed_rows=[];checks=[]
    for seed in design["init_seeds"]:
        print(f"[consistency] init={seed}; data seed fixed at 6",flush=True)
        if seed==6:
            model=bundle.load_model("ia")
            info={**bundle.meta["models"]["ia"]["training"],"reused":True}
        else:
            lab.args.seeds=[seed]
            model,info=lab.train(dict(spec));info["reused"]=False
        model.eval()
        with torch.no_grad():logits,attention=model(x,edges,return_attention=True)
        if seed==6 and not np.allclose(logits.numpy(),bundle.reference["logits_ia"],atol=1e-6,rtol=1e-5):
            raise ValueError("Reused checkpoint does not reproduce saved logits")
        state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
        torch.save(state,args.out/f"model_init_{seed}.pt")
        torch.save([(e.cpu(),a.cpu()) for e,a in attention],args.out/f"attention_init_{seed}.pt")
        np.save(args.out/f"logits_init_{seed}.npy",logits.numpy())
        if seed!=6:
            csv_out(args.out/f"curve_init_{seed}.csv",[{"epoch":a,"train_loss":b,"validation_loss":c} for a,b,c in lab.last_curve])
        restored=assemble_lab_model(spec,lab.args,len(lab.columns),lab.inv_cols).eval()
        restored.load_state_dict(torch.load(args.out/f"model_init_{seed}.pt",weights_only=True))
        with torch.no_grad():restored_logits,restored_attention=restored(x,edges,return_attention=True)
        if not torch.equal(restored_logits,logits):raise ValueError("Checkpoint reload changed logits")
        if any(not torch.equal(a,b) or not torch.equal(c,d) for (a,c),(b,d) in zip(attention,restored_attention)):
            raise ValueError("Checkpoint reload changed attention")
        e,a=attention[-1]
        pred=logits.argmax(-1).numpy()
        results[seed]={"profiles":profiles(e.numpy(),a.numpy(),len(x)),"pred":pred}
        seed_rows.append({"init_seed":seed,**classification_metrics(y,pred),**info})
        checks.append({"init_seed":seed,"reload_exact":True,"checkpoint_sha256":sha256(args.out/f"model_init_{seed}.pt")})
        write_json(args.out/"progress.json",{"finished_init_seeds":list(results)})
    pairs=[]
    for a,b in itertools.combinations(results,2):
        metric=compare(results[a]["profiles"],results[b]["profiles"])
        pairs.append({"init_a":a,"init_b":b,**metric,"prediction_agreement":float(np.mean(results[a]["pred"]==results[b]["pred"]))})
    metrics=["js_mean","top3_jaccard_mean","top3_changed_fraction","tie_inclusive_jaccard_mean",
             "tie_fraction_either","js_mean_no_tie","top3_jaccard_mean_no_tie","prediction_agreement"]
    summary=[]
    for metric in metrics:
        vals=[r[metric] for r in pairs if r[metric] is not None]
        summary.append({"metric":metric,"n_dependent_pairs":len(vals),"mean":float(np.mean(vals)) if vals else None,
                        "sd_across_dependent_pairs":float(np.std(vals,ddof=1)) if len(vals)>1 else None,
                        "min":min(vals) if vals else None,"max":max(vals) if vals else None})
    csv_out(args.out/"per_init.csv",seed_rows);csv_out(args.out/"per_pair.csv",pairs);csv_out(args.out/"summary.csv",summary)
    write_json(args.out/"validation.json",{"status":"passed","split_identical":True,"data_prepared_once":True,
               "n_test_flows":len(x),"n_init":len(results),"n_dependent_pairs":len(pairs),"checkpoints":checks})
    write_json(args.out/"provenance.json",{"source_bundle_sha256":sha256(args.bundle/"bundle.json"),"design":design,
               "split_identity":identity,"script_sha256":sha256(Path(__file__)),"gpu":False,
               "files_sha256":{f.name:sha256(f) for f in args.out.iterdir() if f.is_file() and f.name!="provenance.json"}})
    print(json.dumps(summary,indent=2))


if __name__=="__main__":main()
