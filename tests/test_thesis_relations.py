"""Edge labels must be real model inputs; flips preserve topology and node labels."""
import unittest
import numpy as np
import torch
from xai_robustness.thesis_relations import ProtocolRelationGAT,protocol_relations,attributes,topology,flip_relations,gradient_relabel


class RelationAttackTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(23)
        self.x=torch.tensor([[.1,0.],[.7,0.],[.3,1.],[.9,1.]])
        self.edges=torch.tensor([(a,b) for a in range(4) for b in range(4) if a!=b]).T.contiguous()
        self.labels=protocol_relations(self.x,self.edges,1)
        self.structure=topology(self.edges)

    def test_relation_uses_protocol_not_ground_truth_and_flips_both_directions(self):
        expected=torch.tensor([int(self.x[a,1]!=self.x[b,1]) for a,b in self.edges.T])
        self.assertTrue(torch.equal(self.labels,expected))
        changed,meta=flip_relations(self.labels,self.structure,.5,11)
        self.assertEqual(meta['changed_pairs'],3)
        self.assertEqual(int((changed!=self.labels).sum()),6)
        for a,b in self.edges.T:
            left=changed[(self.edges[0]==a)&(self.edges[1]==b)]
            right=changed[(self.edges[0]==b)&(self.edges[1]==a)]
            self.assertTrue(torch.equal(left,right))
        self.assertTrue(torch.equal(self.labels,protocol_relations(self.x,self.edges,1)))

    def test_model_consumes_edge_labels_and_repair_restores_outputs(self):
        model=ProtocolRelationGAT(2,hidden=4,heads=2,dropout=0).eval()
        changed,_=flip_relations(self.labels,self.structure,.5,11)
        with torch.no_grad():
            clean,attention=model(self.x,self.edges,attributes(self.labels),True)
            attacked,other=model(self.x,self.edges,attributes(changed),True)
            repaired,again=model(self.x,self.edges,attributes(protocol_relations(self.x,self.edges,1)),True)
        self.assertGreater(float((attention[-1][1]-other[-1][1]).abs().max()),1e-6)
        self.assertTrue(torch.equal(clean,repaired))
        self.assertTrue(torch.equal(attention[-1][1],again[-1][1]))

    def test_adaptive_attack_keeps_node_data_and_budget(self):
        model=ProtocolRelationGAT(2,hidden=4,heads=2,dropout=0)
        y=np.array([0,1,0,1]);x=self.x.clone();edges=self.edges.clone();truth=y.copy()
        changed,meta=gradient_relabel(model,self.x,self.edges,self.labels,y,self.structure,.5,11)
        self.assertLessEqual(meta['changed_pairs'],3)
        self.assertTrue(torch.equal(x,self.x));self.assertTrue(torch.equal(edges,self.edges))
        np.testing.assert_array_equal(truth,y)
        self.assertTrue(torch.all((changed==0)|(changed==1)))

    def test_invalid_graph_or_budget_is_rejected(self):
        with self.assertRaises(ValueError):topology(self.edges[:,:-1])
        with self.assertRaises(ValueError):flip_relations(self.labels,self.structure,-.1,1)


if __name__=='__main__':unittest.main()
