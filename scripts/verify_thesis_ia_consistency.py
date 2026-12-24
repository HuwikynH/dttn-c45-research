#!/usr/bin/env python3
"""Reload IA checkpoints and independently recalculate cross-init JS/Jaccard."""
import argparse,csv,itertools,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
import numpy as np
import torch
from xai_robustness.thesis_runtime import ThesisBundle,assemble_lab_model,sha256,write_json
from xai_robustness.metrics import node_attention_stability,classification_metrics


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--reference-bundle',type=Path,required=True);p.add_argument('--run',type=Path,required=True)
    a=p.parse_args();torch.set_num_threads(2)
    provenance=json.loads((a.run/'provenance.json').read_text());design=provenance['design']
    if provenance['source_bundle_sha256']!=sha256(a.reference_bundle/'bundle.json'):raise ValueError('Wrong source bundle')
    for n,h in provenance['files_sha256'].items():
        if sha256(a.run/n)!=h:raise ValueError('Consistency output changed: '+n)
    bundle=ThesisBundle(a.reference_bundle);x=torch.from_numpy(bundle.reference['x']);e=torch.from_numpy(bundle.reference['edges_inv'])
    model_args=argparse.Namespace(**bundle.meta['args']);spec=bundle.meta['models']['ia']['spec']
    outputs={};max_reload_gap=0.
    with (a.run/'per_init.csv').open() as f:init_rows={int(r['init_seed']):r for r in csv.DictReader(f)}
    for seed in design['init_seeds']:
        model=assemble_lab_model(spec,model_args,len(bundle.columns),bundle.meta['invariant_columns']).eval()
        model.load_state_dict(torch.load(a.run/f'model_init_{seed}.pt',weights_only=True))
        with torch.no_grad():logits,att=model(x,e,return_attention=True)
        gap=float(np.max(np.abs(logits.numpy()-np.load(a.run/f'logits_init_{seed}.npy'))));max_reload_gap=max(max_reload_gap,gap)
        if gap>1e-6:raise ValueError('Reloaded logits changed')
        saved=torch.load(a.run/f'attention_init_{seed}.pt',weights_only=True)
        if any(not torch.equal(aa,bb) or not torch.allclose(cc,dd,atol=1e-6) for (aa,cc),(bb,dd) in zip(att,saved)):
            raise ValueError('Saved attention differs from checkpoint')
        metrics=classification_metrics(bundle.reference['y'],logits.argmax(-1).numpy())
        if any(abs(metrics[k]-float(init_rows[seed][k]))>1e-10 for k in metrics):raise ValueError('Per-init metrics wrong')
        outputs[seed]=(att[-1],logits.argmax(-1).numpy())
    with (a.run/'per_pair.csv').open() as f:pairs={(int(r['init_a']),int(r['init_b'])):r for r in csv.DictReader(f)}
    if len(pairs)!=len(list(itertools.combinations(outputs,2))):raise ValueError('Pair coverage wrong')
    max_js_gap=max_jaccard_gap=0.
    for u,v in itertools.combinations(outputs,2):
        (ea,aa),pa=outputs[u];(eb,ab),pb=outputs[v]
        independent=node_attention_stability(ea,aa,eb,ab)
        row=pairs[(u,v)]
        js_gap=abs(independent['node_js_mean']-float(row['js_mean']))
        jac_gap=abs(independent['node_topk_jaccard_mean']-float(row['top3_jaccard_mean']))
        if max(js_gap,jac_gap)>1e-10:raise ValueError('Independent JS/Jaccard disagree')
        if abs(np.mean(pa==pb)-float(row['prediction_agreement']))>1e-10:raise ValueError('Agreement wrong')
        max_js_gap=max(max_js_gap,js_gap);max_jaccard_gap=max(max_jaccard_gap,jac_gap)
    result={'status':'passed','n_init':len(outputs),'n_dependent_pairs':len(pairs),'n_test_flows':len(x),
            'max_restored_logit_error':max_reload_gap,'max_independent_js_gap':max_js_gap,'max_independent_jaccard_gap':max_jaccard_gap,
            'method':'Checkpoint reload plus independent core node_attention_stability for all init pairs'}
    write_json(a.run/'independent_validation.json',result);print(json.dumps(result,indent=2))


if __name__=='__main__':main()
