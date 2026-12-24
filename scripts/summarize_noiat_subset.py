"""Compare existing five-seed CICIoT results with and without IAT for five models."""
from __future__ import annotations
import csv, json, statistics
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'docs/paper/iccies2027_ia/supplement_noiat_subset.csv'
models={
 'gat':'GAT', 'dgsa':'DGSA-GAT', 'ia-nz-skip':'IA-DGSA-GAT', 'mlp':'MLP', 'sage':'GraphSAGE'
}
metrics={
 ('clean','clean_macro_f1'):'clean_macro_f1',
 ('clean','clean_attack_precision'):'attack_precision',
 ('clean','clean_attack_recall'):'attack_recall',
 ('edge_cross','induced_error'):'edge_cross_induced_error',
 ('linfM_rebuild','evasion'):'feature_PGD_evasion',
 ('linfM_rebuild','l2_js'):'feature_PGD_attention_JS',
 ('explM_rebuild','evasion'):'explanation_attack_evasion',
 ('explM_rebuild','l2_js'):'explanation_attack_attention_JS',
 ('faith','k1_top_l2_minus_random'):'faithfulness_k1_margin_gap',
}

def collect(folder: str):
 vals={}
 for seed in range(6,11):
  data=json.loads((ROOT/f'defence_lab/results/{folder}/records_seed{seed}.json').read_text())
  for row in data:
   v=row['variant']
   if v not in models: continue
   for (attack,key),name in metrics.items():
    if row['attack']==attack and key in row and row[key] is not None:
     vals.setdefault((models[v],name,seed),float(row[key]))
 return vals

full=collect('R12_final_ciciot')
noiat=collect('R16_noiat_ciciot')
keys=sorted(set(full)&set(noiat))
groups={}
for model,metric,seed in keys:
 groups.setdefault((model,metric),[]).append((seed,full[model,metric,seed],noiat[model,metric,seed]))
rows=[]
for (model,metric),items in sorted(groups.items()):
 base=[x[1] for x in items]; removed=[x[2] for x in items]; paired=[x[2]-x[1] for x in items]
 rows.append({
  'dataset':'CICIoT2023','model':model,'metric':metric,'n_paired_seeds':len(items),'seed_ids':'6-10',
  'with_IAT_mean':statistics.mean(base),'without_IAT_mean':statistics.mean(removed),
  'without_IAT_sd':statistics.stdev(removed) if len(removed)>1 else '',
  'paired_change_mean':statistics.mean(paired),'paired_change_sd':statistics.stdev(paired) if len(paired)>1 else ''
 })
with OUT.open('w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=['dataset','model','metric','n_paired_seeds','seed_ids','with_IAT_mean','without_IAT_mean','without_IAT_sd','paired_change_mean','paired_change_sd']); w.writeheader(); w.writerows(rows)
print(f'Wrote {len(rows)} paired metric comparisons to {OUT}')
