#!/usr/bin/env python3
"""Independently reconstruct saved relation attacks and check every per-flow result."""
from __future__ import annotations
import argparse,csv,json,sys
from collections import defaultdict
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
import numpy as np
import torch
from xai_robustness.thesis_relations import ProtocolRelationGAT
from xai_robustness.thesis_runtime import ThesisBundle,attention_profiles,compare_profiles,sha256,write_json


def verify(bundle,run,reference):
    meta=json.loads((bundle/"metadata.json").read_text());manifest=json.loads((run/"manifest.json").read_text())
    if manifest['status']!='complete' or manifest['bundle_sha256']!=sha256(bundle/"metadata.json"):
        raise ValueError('Incomplete or wrong bundle')
    for directory,files in [(bundle,meta['files']),(run,manifest['files'])]:
        for n,h in files.items():
            if sha256(directory/n)!=h:raise ValueError('File changed: '+n)
    original=ThesisBundle(reference)
    if meta['reference_bundle_sha256']!=sha256(reference/"bundle.json"):raise ValueError('Wrong original source bundle')
    with np.load(bundle/"test_split.npz",allow_pickle=False) as f:d={k:f[k] for k in f.files}
    for a,b in [('x','x'),('y','y'),('family','family'),('edges','edges_all')]:
        if not np.array_equal(d[a],original.reference[b]):raise ValueError('Supplementary split changed: '+a)
    x=torch.from_numpy(d['x']);edges=torch.from_numpy(d['edges']);y=d['y'];n=len(x)
    canonical=(d['x'][d['edges'][0],meta['protocol_column']]!=d['x'][d['edges'][1],meta['protocol_column']]).astype(np.int64)
    if not np.array_equal(canonical,d['relations']):raise ValueError('Incorrect clean relation labels')
    edits=json.loads((run/"relation_edits.json").read_text())
    pairs=[tuple(p) for p in edits['undirected_pairs']]
    actual=sorted({tuple(sorted(p)) for p in d['edges'].T.tolist()})
    if pairs!=actual:raise ValueError('Saved pair identity differs from graph')
    inverse={p:i for i,p in enumerate(pairs)}
    group=np.array([inverse[tuple(sorted(p))] for p in d['edges'].T.tolist()])
    by_id={r['id']:r for r in edits['edits']}
    models={};cache={};counts=defaultdict(lambda:defaultdict(int));seen=set();shifts=defaultdict(list);jac=defaultdict(list)
    reload_gap=0.;max_probability_gap=0.;max_js_gap=0.;attacked_label_sets={}

    def state(r):
        nonlocal reload_gap
        k=(r['relation_edit_id'],r['defense'])
        if k in cache:return cache[k]
        info=by_id[r['relation_edit_id']]
        chosen=info['pair_indices']
        if len(set(chosen))!=len(chosen) or len(chosen)>info['budget_pairs'] or any(i<0 or i>=len(pairs) for i in chosen):
            raise ValueError('Wrong pair budget')
        labels=canonical.copy();mask=np.isin(group,chosen);labels[mask]=1-labels[mask]
        if int(mask.sum())!=2*info['changed_pairs']:raise ValueError('Asymmetric flip accounting')
        if r['scenario']=='clean' and chosen:raise ValueError('Clean scenario changes labels')
        attacked_label_sets[info['id']]=int(mask.sum())
        if r['defense']=='relation_repair':labels=canonical.copy()
        if r['model'] not in models:
            model=ProtocolRelationGAT(x.size(1)).eval()
            model.load_state_dict(torch.load(bundle/meta['models'][r['model']]['checkpoint'],weights_only=True))
            with torch.no_grad():lc,ac=model(x,edges,torch.eye(2)[torch.from_numpy(canonical)],True)
            expected=np.load(bundle/f"{r['model']}_clean_logits.npy")
            gap=float(np.max(np.abs(lc.numpy()-expected)));reload_gap=max(reload_gap,gap)
            if not np.allclose(lc.numpy(),expected,atol=1e-6,rtol=1e-5):raise ValueError('Reloaded model changed clean logits')
            models[r['model']]=(model,torch.softmax(lc,-1)[:,1].numpy(),attention_profiles(ac,n))
        model,pc,ac=models[r['model']]
        with torch.no_grad():la,aa=model(x,edges,torch.eye(2)[torch.from_numpy(labels)],True)
        pa=torch.softmax(la,-1)[:,1].numpy();ap=attention_profiles(aa,n)
        if r['defense']=='relation_repair' and (not np.array_equal(pc,pa) or ac!=ap):
            raise ValueError('Repair does not restore original predictions/attention')
        cache[k]=(pc,pa,ac,ap)
        return cache[k]

    records=0
    with (run/"per_flow.jsonl").open() as f:
        for line in f:
            r=json.loads(line);pc,pa,ac,ap=state(r);i=int(r['flow_id'].split('-')[-1])
            key=(r['model'],r['scenario'],float(r['budget']),int(r['attack_seed']),r['defense'])
            identity=key+(i,)
            if identity in seen or not 0<=i<n:raise ValueError('Duplicate/invalid node ID')
            seen.add(identity);records+=1
            if int(y[i])!=r['truth']['binary'] or str(d['family'][i])!=r['truth']['family']:raise ValueError('True node label altered')
            for label,p,profile in [('clean',pc[i],ac[i]),('attacked',pa[i],ap[i])]:
                saved=r[label]
                gap=abs(float(p)-saved['attack_probability']);max_probability_gap=max(max_probability_gap,gap)
                if gap>1e-5 or int(p>.5)!=saved['prediction']:raise ValueError('Prediction inconsistent with saved model')
                if [j for j,w in profile['top']]!=[j for j,w in saved['top3']]:raise ValueError('Top-3 ID ordering differs')
                if not np.allclose([w for j,w in profile['top']],[w for j,w in saved['top3']],atol=1e-6):raise ValueError('Attention weights differ')
            comp=compare_profiles(ac[i],ap[i]);gap=abs(comp['js']-r['explanation']['js']);max_js_gap=max(max_js_gap,gap)
            if gap>1e-5 or comp['top3_jaccard']!=r['explanation']['top3_jaccard']:raise ValueError('Explanation metric differs')
            c=counts[key];c['n_flows']+=1;c['correct']+=int((pa[i]>.5)==bool(y[i]))
            expected=None
            if y[i]==1 and pc[i]>.5:
                c['n_detected_clean']+=1
                expected=('evaded' if pa[i]<=.5 else 'retained')+('_changed' if comp['top3_changed'] else '_unchanged')
                c['n_'+expected]+=1;c['n_evaded']+=int(pa[i]<=.5)
            if expected!=r['joint_group']:raise ValueError('Incorrect joint outcome')
            shifts[key].append(comp['js']);jac[key].append(comp['top3_jaccard'])
    with (run/"summary.csv").open() as f:summary=list(csv.DictReader(f))
    if len(summary)!=len(counts) or len(summary)!=manifest['n_comparisons'] or records!=manifest['n_records']:
        raise ValueError('Comparison or record coverage mismatch')
    for r in summary:
        key=(r['model'],r['scenario'],float(r['budget']),int(r['attack_seed']),r['defense']);c=counts[key]
        for field in ['n_flows','n_detected_clean','n_evaded','n_retained_unchanged','n_retained_changed','n_evaded_unchanged','n_evaded_changed']:
            if int(r[field])!=c[field]:raise ValueError('Summary count wrong: '+field)
        if abs(c['correct']/n-float(r['attacked_accuracy']))>1e-10:raise ValueError('Incorrect accuracy')
        if abs(np.mean(shifts[key])-float(r['mean_js']))>1e-5 or abs(np.mean(jac[key])-float(r['mean_jaccard']))>1e-10:
            raise ValueError('Summary explanation metric wrong')
    result={'status':'passed','independent_forward_checks':True,'node_features_topology_truth_match_original_bundle':True,
            'n_records':records,'n_comparisons':len(summary),'n_reconstructed_relation_edits':len(attacked_label_sets),
            'max_restored_logit_error':reload_gap,'max_probability_gap':max_probability_gap,'max_js_gap':max_js_gap,
            'relation_repair_restores_exact_outputs':True,'manifest_sha256':sha256(run/'manifest.json')}
    write_json(run/'independent_validation.json',result)
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--bundle',type=Path,required=True)
    p.add_argument('--run',type=Path,required=True);p.add_argument('--reference-bundle',type=Path,required=True)
    a=p.parse_args();torch.set_num_threads(2)
    print(json.dumps(verify(a.bundle,a.run,a.reference_bundle),indent=2))


if __name__=='__main__':main()
