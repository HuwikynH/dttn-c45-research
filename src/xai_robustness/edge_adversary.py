"""Discrete model-query edge insertion for the graduation-thesis offline demo.

Unlike random insertion or nearest-neighbour-only heuristics, every accepted
batch is selected using the attacked model's actual loss after its selected
defence. No gradient-through-topology or global optimality claim is made.
"""
from __future__ import annotations

import math
import numpy as np
import torch
from torch.nn import functional as F

from .graph import edge_index_to_pairs, pairs_to_edge_index


def adaptive_edge_insertion(model, x, original_edges, labels, *, space=None,
                            effective_graph=None, budget_fraction=.05, rounds=5,
                            proposals=6, candidate_limit=4096, seed=11, threshold=.5):
    """Greedy batched, score-query evasion on existing attack-to-benign pairs.

    Each round queries alternative edge batches and accepts only a strict loss
    improvement on the same initially detected attack flows. Features, labels
    and existing pairs never change. The edge budget is an upper bound, not a
    requirement to insert detrimental edges. Oracle binary labels are used to
    choose endpoints; direct graph-write access is required.
    """
    if not 0 <= budget_fraction <= 1 or not 0 < threshold < 1:
        raise ValueError('Invalid edge budget or prediction threshold')
    if rounds < 1 or proposals < 1 or candidate_limit < 1:
        raise ValueError('Search counts must be positive')
    y=np.asarray(labels)
    if len(y)!=len(x) or not np.isin(y,[0,1]).all():
        raise ValueError('Adaptive edge insertion requires one binary label per flow')
    attack,benign=np.flatnonzero(y==1),np.flatnonzero(y==0)
    if not len(attack) or not len(benign):
        raise ValueError('Adaptive edge insertion needs both attack and benign flows')
    base=edge_index_to_pairs(original_edges)
    budget=int(round(len(base)*budget_fraction))
    effective_graph=effective_graph or (lambda edges:edges)
    z=x if space is None else space
    rng=np.random.default_rng(seed)
    was_training=model.training
    model.eval()
    metadata={'method':'adaptive_model_query','objective':'mean_attack_class_cross_entropy_on_clean_detected_attack_flows',
              'oracle_labels':True,'graph_write_required':True,'uses_gradients':False,
              'defence_aware':True,'base_pairs':len(base),'budget_pairs':budget,
              'rounds_requested':rounds,'proposals_per_round':proposals,'candidate_limit':candidate_limit,
              'n_model_queries':0,'trace':[],'inserted_pairs':[]}
    try:
        with torch.inference_mode():
            logits=model(x,effective_graph(original_edges))
            metadata['n_model_queries']+=1
            probabilities=logits.softmax(-1)[:,1].cpu().numpy()
            targets=attack[probabilities[attack]>threshold]
            metadata['n_clean_detected_attack_targets']=len(targets)
            if len(targets):
                rows=torch.tensor(targets,device=x.device)
                truth=torch.ones(len(rows),dtype=torch.long,device=x.device)
                def objective(values):return float(F.cross_entropy(values[rows],truth))
                loss=objective(logits)
            else:
                metadata.update(candidate_pool_size=0,objective_start=None,objective_end=None,
                                changed_pairs=0,stop_reason='no_clean_detected_attack_targets')
                return original_edges.clone(),metadata
            metadata['objective_start']=loss
            metadata['trace'].append({'round':0,'objective':loss,'inserted_pairs':0})
            if not budget:
                metadata.update(candidate_pool_size=0,objective_end=loss,changed_pairs=0,stop_reason='zero_budget')
                return original_edges.clone(),metadata
            # A bounded candidate pool mixes close benign peers with random ones.
            # Distance proposes candidates; model responses choose the edits.
            z_np=z.detach().cpu().numpy()
            distances=torch.cdist(z[targets],z[benign]).cpu().numpy()
            pool=set()
            for k,node in enumerate(targets):
                near=np.argsort(distances[k],kind='stable')[:min(16,len(benign))]
                random=rng.choice(len(benign),size=min(8,len(benign)),replace=False)
                for pos in np.unique(np.concatenate([near,random])):
                    pair=tuple(sorted((int(node),int(benign[pos]))))
                    if pair not in base:pool.add(pair)
            ordered=np.array(sorted(pool),dtype=np.int64).reshape(-1,2)
            if len(ordered):
                proposed=torch.from_numpy(ordered.T.copy()).to(original_edges.device)
                survives=effective_graph(proposed).cpu()
                allowed={tuple(sorted(map(int,p))) for p in survives.t().tolist()}
                ordered=np.array([p for p in ordered.tolist() if tuple(p) in allowed],dtype=np.int64).reshape(-1,2)
            if len(ordered)>candidate_limit:
                keep=rng.choice(len(ordered),size=candidate_limit,replace=False)
                ordered=ordered[np.sort(keep)]
            metadata['candidate_pool_size']=len(ordered)
            if not len(ordered):
                metadata.update(objective_end=loss,changed_pairs=0,stop_reason='no_feasible_new_pairs')
                return original_edges.clone(),metadata
            current=set(base)
            inserted=set()
            chunk=max(1,math.ceil(budget/rounds))
            metadata['stop_reason']='round_limit'
            for step in range(rounds):
                remaining=np.array([p for p in ordered.tolist() if tuple(p) not in current],dtype=np.int64).reshape(-1,2)
                if not len(remaining) or len(inserted)>=budget:
                    metadata['stop_reason']='candidate_or_budget_limit'
                    break
                count=min(chunk,budget-len(inserted),len(remaining))
                a=remaining[:,0];b=remaining[:,1]
                target_nodes=np.where(y[a]==1,a,b)
                source_nodes=np.where(y[a]==0,a,b)
                current_prob=logits.softmax(-1).cpu().numpy()
                hardness=-np.log(np.maximum(current_prob[target_nodes,1],1e-12))
                lengths=np.linalg.norm(z_np[a]-z_np[b],axis=1)
                weights=(.02+hardness)*(.02+current_prob[source_nodes,0])/(1+lengths)
                rank=np.argsort(-weights,kind='stable')
                best_loss=loss
                best_pairs=None
                best_logits=None
                seen=set()
                for proposal in range(proposals):
                    if count==1:
                        indexes=rank[[proposal%len(rank)]]
                    elif proposal==0:
                        indexes=rank[:count]
                    else:
                        probs=None if proposal%3==1 else weights/weights.sum()
                        indexes=rng.choice(len(remaining),size=count,replace=False,p=probs)
                    additions={tuple(map(int,p)) for p in remaining[indexes]}
                    identity=tuple(sorted(additions))
                    if identity in seen:continue
                    seen.add(identity)
                    candidate=pairs_to_edge_index(current|additions).to(original_edges.device)
                    trial=model(x,effective_graph(candidate))
                    trial_loss=objective(trial)
                    metadata['n_model_queries']+=1
                    if trial_loss>best_loss+1e-12:
                        best_loss,best_pairs,best_logits=trial_loss,additions,trial
                if best_pairs is None:
                    metadata['stop_reason']='no_improving_proposal'
                    break
                current.update(best_pairs);inserted.update(best_pairs)
                loss,logits=best_loss,best_logits
                metadata['trace'].append({'round':step+1,'objective':loss,'inserted_pairs':len(inserted)})
            metadata.update(objective_end=loss,changed_pairs=len(inserted),
                            inserted_pairs=[list(p) for p in sorted(inserted)])
            return pairs_to_edge_index(current).to(original_edges.device),metadata
    finally:
        model.train(was_training)
