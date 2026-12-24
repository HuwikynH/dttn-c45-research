#!/usr/bin/env python3
"""Train/evaluate a supplementary edge-labeled GAT; do not alter IA or its checkpoints."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
import numpy as np
import torch
from torch.nn import functional as F
from xai_robustness.metrics import classification_metrics
from xai_robustness.thesis_experiments import fixed_lab
from xai_robustness.thesis_relations import ProtocolRelationGAT,protocol_relations,attributes,topology,flip_relations,gradient_relabel
from xai_robustness.thesis_runtime import attention_profiles,compare_profiles,joint_group,sha256,write_json


def csv_out(path,rows):
    with path.open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def prepare(reference,out,epochs,patience):
    if out.exists():raise ValueError("Bundle output exists")
    out.mkdir(parents=True)
    write_json(out/"status.json",{"status":"running"})
    bundle,lab,identity=fixed_lab(reference)
    protocol=lab.columns.index("Protocol Type")
    splits={name:{"x":x,"y":y,"edges":lab.edges(name,"all")} for name,(x,y) in lab.data.items()}
    for v in splits.values():
        v["relations"]=protocol_relations(v["x"],v["edges"],protocol)
        v["attrs"]=attributes(v["relations"])
    tr,va,te=(splits[k] for k in ["train","val","test"])
    structure=topology(tr["edges"])
    entries={};init=106
    for name,at in [("relation-gat",False),("relation-gat-at",True)]:
        print(f"[train] {name}; fixed data seed 6; init={init}",flush=True)
        torch.manual_seed(init);np.random.seed(init)
        model=ProtocolRelationGAT(len(lab.columns))
        opt=torch.optim.Adam(model.parameters(),lr=.003,weight_decay=.0001)
        best=None;best_loss=float("inf");stale=0;curve=[];started=time.monotonic()
        ytr=torch.from_numpy(tr["y"]);yva=torch.from_numpy(va["y"])
        for epoch in range(1,epochs+1):
            adv=None
            if at:
                adv,_=gradient_relabel(model,tr["x"],tr["edges"],tr["relations"],tr["y"],structure,.1,init*10000+epoch)
            model.train();opt.zero_grad()
            loss=F.cross_entropy(model(tr["x"],tr["edges"],tr["attrs"]),ytr)
            if adv is not None:
                loss=.5*loss+.5*F.cross_entropy(model(tr["x"],tr["edges"],attributes(adv)),ytr)
            loss.backward();opt.step();model.eval()
            with torch.no_grad():val=float(F.cross_entropy(model(va["x"],va["edges"],va["attrs"]),yva))
            curve.append({"epoch":epoch,"train_loss":float(loss.detach()),"validation_loss":val})
            if val<best_loss:
                best_loss=val;best_epoch=epoch;stale=0
                best={k:v.detach().clone() for k,v in model.state_dict().items()}
            else:stale+=1
            if epoch%25==0:print(f"  {name} epoch={epoch} val={val:.5f}",flush=True)
            if stale>=patience:break
        model.load_state_dict(best);model.eval()
        torch.save(best,out/f"{name}.pt")
        with torch.no_grad():logits,att=model(te["x"],te["edges"],te["attrs"],return_attention=True)
        np.save(out/f"{name}_clean_logits.npy",logits.numpy())
        csv_out(out/f"{name}_curve.csv",curve)
        entries[name]={"checkpoint":f"{name}.pt","init_seed":init,"best_epoch":best_epoch,"epochs":epoch,
                       "train_seconds":time.monotonic()-started,"adversarial_training":at,
                       "clean_metrics":classification_metrics(te["y"],logits.argmax(-1).numpy())}
    np.savez_compressed(out/"test_split.npz",x=te["x"].numpy(),y=te["y"],family=np.asarray(lab.raw_test).astype(str),
                        edges=te["edges"].numpy(),relations=te["relations"].numpy())
    names=["test_split.npz"]+[v["checkpoint"] for v in entries.values()]+[f"{n}_clean_logits.npy" for n in entries]
    write_json(out/"metadata.json",{"schema_version":1,"purpose":"supplementary_protocol_relation_graph",
               "reference_bundle_sha256":sha256(reference/"bundle.json"),"data_seed":6,"split_identity":identity,
               "columns":lab.columns,"protocol_column":protocol,"models":entries,
               "labels":{"0":"same_protocol","1":"different_protocol"},
               "threat":"Attacker can modify edge relation metadata on test; node features, topology and true node labels fixed",
               "repair_assumption":"Node Protocol Type is trusted; recompute endpoint relation to clean corrupted metadata",
               "files":{n:sha256(out/n) for n in names}})
    write_json(out/"status.json",{"status":"complete"})


def evaluate(path,out):
    if out.exists():raise ValueError("Evaluation output exists")
    meta=json.loads((path/"metadata.json").read_text())
    for n,h in meta["files"].items():
        if sha256(path/n)!=h:raise ValueError(f"Bundle changed: {n}")
    with np.load(path/"test_split.npz",allow_pickle=False) as f:d={k:f[k] for k in f.files}
    x,edges=torch.from_numpy(d["x"]),torch.from_numpy(d["edges"])
    y=d["y"];relations=torch.from_numpy(d["relations"])
    canonical=protocol_relations(x,edges,meta["protocol_column"])
    if not torch.equal(relations,canonical):raise ValueError("Clean relation metadata inconsistent")
    original_x=x.clone();original_edges=edges.clone();original_y=y.copy()
    structure=topology(edges);out.mkdir(parents=True)
    write_json(out/"manifest.json",{"status":"running"})
    rows=[];edits=[];n_records=0;repair_exact=True;max_effect=0.;reload_gap=0.
    with (out/"per_flow.jsonl").open("w") as stream:
        for name,entry in meta["models"].items():
            model=ProtocolRelationGAT(x.size(1)).eval()
            model.load_state_dict(torch.load(path/entry["checkpoint"],weights_only=True))
            with torch.no_grad():clean_logits,clean_attention=model(x,edges,attributes(relations),return_attention=True)
            saved=np.load(path/f"{name}_clean_logits.npy",allow_pickle=False)
            gap=float(np.max(np.abs(saved-clean_logits.numpy())))
            reload_gap=max(reload_gap,gap)
            if not np.allclose(saved,clean_logits.numpy(),atol=1e-6,rtol=1e-5):raise ValueError("Checkpoint logits mismatch")
            pc=torch.softmax(clean_logits,-1)[:,1].numpy();predc=(pc>.5).astype(int)
            profilec=attention_profiles(clean_attention,len(x))
            # Adaptive selection is deterministic, so do not count identical seed labels as replicates.
            scenarios=([("clean",0.,11)]
                       +[("relabel_random",budget,seed) for budget in [.05,.1] for seed in [11,12,13]]
                       +[("relabel_adaptive",budget,11) for budget in [.05,.1]])
            for scenario,budget,seed in scenarios:
                if scenario=="clean":changed,info=flip_relations(relations,structure,0,seed)
                elif scenario=="relabel_random":changed,info=flip_relations(relations,structure,budget,seed)
                else:changed,info=gradient_relabel(model,x,edges,relations,y,structure,budget,seed)
                if (not torch.equal(x,original_x) or not torch.equal(edges,original_edges) or not np.array_equal(y,original_y)):
                    raise ValueError("Relabel attack changed x/topology/node truth")
                if info["changed_pairs"]>info["budget_pairs"] or int((changed!=relations).sum())!=2*info["changed_pairs"]:
                    raise ValueError("Wrong relation flip budget")
                edit_id=f"{name}_{scenario}_{budget}_{seed}"
                edits.append({"id":edit_id,"scenario":scenario,"model":name,"budget":budget,"seed":seed,**info})
                for defense in ["none","relation_repair"]:
                    use=changed if defense=="none" else protocol_relations(x,edges,meta["protocol_column"])
                    with torch.no_grad():logits,att=model(x,edges,attributes(use),return_attention=True)
                    if defense=="relation_repair" and (not torch.equal(logits,clean_logits)
                            or any(not torch.equal(a,b) or not torch.equal(c,d) for (a,c),(b,d) in zip(att,clean_attention))):
                        repair_exact=False
                        raise ValueError("Repair did not restore clean outputs exactly")
                    pa=torch.softmax(logits,-1)[:,1].numpy();preda=(pa>.5).astype(int)
                    profiles=attention_profiles(att,len(x));groups={g:0 for g in ["retained_unchanged","retained_changed","evaded_unchanged","evaded_changed"]}
                    js=[];jac=[];unavailable=0
                    for i in range(len(x)):
                        comp=compare_profiles(profilec[i],profiles[i]);group=joint_group(int(y[i]),int(predc[i]),int(preda[i]),comp["top3_changed"])
                        if group:groups[group]+=1
                        if comp["js"] is not None:js.append(comp["js"])
                        else:unavailable+=1
                        jac.append(comp["top3_jaccard"])
                        record={"flow_id":f"flow-{i:06d}","model":name,"scenario":scenario,"defense":defense,"budget":budget,"attack_seed":seed,
                                "truth":{"binary":int(y[i]),"family":str(d["family"][i]),"evaluation_only":True},
                                "clean":{"prediction":int(predc[i]),"attack_probability":float(pc[i]),"top3":profilec[i]["top"]},
                                "attacked":{"prediction":int(preda[i]),"attack_probability":float(pa[i]),"top3":profiles[i]["top"]},
                                "explanation":comp,"joint_group":group,"relation_edit_id":edit_id}
                        stream.write(json.dumps(record,allow_nan=False)+"\n");n_records+=1
                    cleanmetrics=classification_metrics(y,predc);metrics=classification_metrics(y,preda)
                    detected=int(((y==1)&(predc==1)).sum());evaded=int(((y==1)&(predc==1)&(preda==0)).sum())
                    meanjs=float(np.mean(js)) if js else None
                    if scenario!="clean" and defense=="none":max_effect=max(max_effect,meanjs or 0)
                    row={"model":name,"scenario":scenario,"budget":budget,"attack_seed":seed,"defense":defense,
                         "n_flows":len(x),"budget_pairs":info["budget_pairs"],"changed_pairs":info["changed_pairs"],
                         "clean_accuracy":cleanmetrics["accuracy"],"attacked_accuracy":metrics["accuracy"],
                         "clean_macro_f1":cleanmetrics["macro_f1"],"attacked_macro_f1":metrics["macro_f1"],
                         "attacked_precision":metrics["attack_precision"],"attacked_recall":metrics["attack_recall"],
                         "attacked_fpr":float(np.mean(preda[y==0]==1)),"n_detected_clean":detected,"n_evaded":evaded,
                         "evasion_rate":evaded/detected if detected else None,"mean_js":meanjs,"mean_jaccard":float(np.mean(jac)),
                         "n_unavailable_attention":unavailable,**{"n_"+k:v for k,v in groups.items()}}
                    if sum(groups.values())!=detected:raise ValueError("Joint counts wrong")
                    rows.append(row)
            print(f"[evaluate] {name} complete",flush=True)
    if max_effect<=1e-8:raise ValueError("No measurable label effect; do not call unused labels a completed attack")
    csv_out(out/"summary.csv",rows);write_json(out/"relation_edits.json",{"edits":edits,"undirected_pairs":structure["pairs"].tolist()})
    write_json(out/"validation.json",{"status":"passed","n_records":n_records,"n_comparisons":len(rows),
               "node_features_topology_and_truth_unchanged":True,"symmetric_label_budget_checked":True,
               "max_restored_logit_error":reload_gap,"repair_restores_exact_outputs":repair_exact,
               "max_measured_mean_js_without_repair":max_effect,"labels_used_by_model":True})
    write_json(out/"manifest.json",{"status":"complete","schema_version":"supplementary_relations_1",
               "bundle_sha256":sha256(path/"metadata.json"),"relation_definition":meta["labels"],"threat":meta["threat"],
               "repair_assumption":meta["repair_assumption"],"n_comparisons":len(rows),"n_records":n_records,
               "not_main_ia_results":True,"files":{n:sha256(out/n) for n in ["summary.csv","per_flow.jsonl","relation_edits.json","validation.json"]}})


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("command",choices=["prepare","evaluate","run"])
    p.add_argument("--reference-bundle",type=Path);p.add_argument("--bundle",type=Path);p.add_argument("--out",type=Path,required=True)
    p.add_argument("--epochs",type=int,default=300);p.add_argument("--patience",type=int,default=20)
    a=p.parse_args();torch.set_num_threads(2)
    if a.command in ["prepare","run"]:
        if a.reference_bundle is None:p.error("--reference-bundle required for training")
        if a.out.exists():raise ValueError("Use new output")
        prepare(a.reference_bundle,a.out if a.command=="prepare" else a.out/"bundle",a.epochs,a.patience)
    if a.command in ["evaluate","run"]:
        path=a.bundle if a.command=="evaluate" else a.out/"bundle"
        if path is None:p.error("--bundle required")
        evaluate(path,a.out if a.command=="evaluate" else a.out/"evaluation")


if __name__=="__main__":main()
