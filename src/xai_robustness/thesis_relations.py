"""Supplementary relation-aware GAT and genuine edge-label corruption, separate from IA.

Labels describe equality of the observed Protocol Type at the two endpoints. No class
labels are used to construct them. Corruption changes relation metadata, never node truth.
"""
from __future__ import annotations

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch_geometric.nn import GATConv


class ProtocolRelationGAT(nn.Module):
    def __init__(self, n_features, hidden=64, heads=2, dropout=.2):
        super().__init__()
        self.dropout=dropout
        self.first=GATConv(n_features,hidden,heads=heads,dropout=dropout,edge_dim=2,
                           fill_value=torch.tensor([1.,0.]))
        self.second=GATConv(hidden*heads,2,heads=1,concat=False,dropout=dropout,edge_dim=2,
                            fill_value=torch.tensor([1.,0.]))

    def forward(self,x,edge_index,edge_attr,return_attention=False):
        h,a=self.first(x,edge_index,edge_attr,return_attention_weights=True)
        h=F.dropout(F.elu(h),p=self.dropout,training=self.training)
        logits,b=self.second(h,edge_index,edge_attr,return_attention_weights=True)
        return (logits,[a,b]) if return_attention else logits


def protocol_relations(x,edges,protocol_column):
    if not torch.isfinite(x[:,protocol_column]).all():raise ValueError("Nonfinite protocol value")
    return (x[edges[0],protocol_column]!=x[edges[1],protocol_column]).long()


def attributes(relations):
    if relations.ndim!=1 or not torch.all((relations==0)|(relations==1)):
        raise ValueError("Expected binary edge relation IDs")
    return F.one_hot(relations.long(),num_classes=2).float()


def topology(edges):
    a=edges.detach().cpu().numpy().T
    if np.any(a[:,0]==a[:,1]):raise ValueError("Attack topology must exclude self loops")
    pairs,inverse=np.unique(np.sort(a,axis=1),axis=0,return_inverse=True)
    if not np.all(np.bincount(inverse)==2):raise ValueError("Expected symmetric undirected graph without duplicates")
    return {"pairs":pairs,"inverse":torch.from_numpy(inverse).long()}


def flip_relations(relations,structure,budget,seed,eligible=None,scores=None):
    if not 0<=budget<=1:raise ValueError("Budget must be within [0,1]")
    n=len(structure["pairs"])
    eligible=np.arange(n) if eligible is None else np.asarray(eligible,dtype=int)
    if len(np.unique(eligible))!=len(eligible) or np.any(eligible<0) or np.any(eligible>=n):
        raise ValueError("Invalid eligible pair IDs")
    count=min(int(round(n*budget)),len(eligible))
    if scores is None:
        chosen=np.random.default_rng(seed).choice(eligible,size=count,replace=False)
    else:
        s=np.asarray(scores,dtype=float)
        if s.shape!=(n,) or not np.isfinite(s).all():raise ValueError("Invalid flip scores")
        ranked=sorted(eligible,key=lambda i:(-s[i],i))
        chosen=np.asarray([i for i in ranked if s[i]>0][:count],dtype=int)
    mask=torch.zeros(n,dtype=torch.bool)
    mask[torch.as_tensor(chosen,dtype=torch.long)]=True
    directed=mask[structure["inverse"]]
    result=relations.clone()
    result[directed]=1-result[directed]
    return result,{"budget_pairs":int(round(n*budget)),"changed_pairs":len(chosen),
                   "changed_directed_edges":int(directed.sum()),"pair_indices":sorted(map(int,chosen))}


def gradient_relabel(model,x,edges,relations,y,structure,budget,seed):
    """One-step white-box discrete ascent of attack-class CE, keeping x/edges/y fixed."""
    model.eval()
    attrs=attributes(relations).requires_grad_(True)
    attack=torch.as_tensor(y==1)
    if not attack.any():
        return flip_relations(relations,structure,0,seed)
    loss=F.cross_entropy(model(x,edges,attrs)[attack],torch.ones(int(attack.sum()),dtype=torch.long))
    grad,=torch.autograd.grad(loss,attrs)
    idx=torch.arange(len(relations))
    directional=grad[idx,1-relations]-grad[idx,relations]
    pair_scores=torch.zeros(len(structure["pairs"])).index_add_(0,structure["inverse"],directional.detach())
    pairs=structure["pairs"]
    eligible=np.flatnonzero((y[pairs[:,0]]==1)|(y[pairs[:,1]]==1))
    return flip_relations(relations,structure,budget,seed,eligible,pair_scores.numpy())
