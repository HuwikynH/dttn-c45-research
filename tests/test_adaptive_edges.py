"""Model-query selection, defence adaptation and discrete edit constraints."""
import unittest
import numpy as np
import torch

from xai_robustness.edge_adversary import adaptive_edge_insertion
from xai_robustness.graph import edge_index_to_pairs, pairs_to_edge_index


class PairSensitiveClassifier(torch.nn.Module):
    def __init__(self,preferred):
        super().__init__()
        self.preferred=preferred

    def forward(self,x,edges):
        scores=torch.tensor([3.,-3.,-3.,-3.])
        if (0,self.preferred) in edge_index_to_pairs(edges):scores[0]=-2.
        return torch.stack([torch.zeros_like(scores),scores],dim=1)


class AdaptiveEdgesTest(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        self.x=torch.tensor([[1.,0.],[0.,1.],[.2,.8],[.8,.2]])
        self.y=np.array([1,0,0,0])
        self.original=pairs_to_edge_index({(1,2),(2,3)})

    def run_attack(self,model,**kwargs):
        return adaptive_edge_insertion(model,self.x,self.original,self.y,
                budget_fraction=.5,rounds=3,proposals=6,seed=11,**kwargs)

    def test_actual_model_response_changes_the_selected_pair(self):
        for preferred in [1,2,3]:
            model=PairSensitiveClassifier(preferred)
            result,meta=self.run_attack(model)
            self.assertEqual(edge_index_to_pairs(result)-edge_index_to_pairs(self.original),{(0,preferred)})
            self.assertEqual(meta['changed_pairs'],1)
            self.assertGreater(meta['objective_end'],meta['objective_start'])
            self.assertGreater(meta['n_model_queries'],1)
            self.assertTrue(model.training)  # The search restores the caller's mode.

    def test_defence_is_applied_during_selection_not_only_at_the_end(self):
        def remove_preferred(edges):
            keep=~(((edges[0]==0)&(edges[1]==1))|((edges[0]==1)&(edges[1]==0)))
            return edges[:,keep]
        result,meta=self.run_attack(PairSensitiveClassifier(1),effective_graph=remove_preferred)
        self.assertEqual(edge_index_to_pairs(result),edge_index_to_pairs(self.original))
        self.assertEqual(meta['changed_pairs'],0)
        self.assertAlmostEqual(meta['objective_start'],meta['objective_end'])

    def test_deterministic_and_keeps_original_edges_features_labels_and_budget(self):
        before_x,before_y=self.x.clone(),self.y.copy()
        a,ma=self.run_attack(PairSensitiveClassifier(2))
        b,mb=self.run_attack(PairSensitiveClassifier(2))
        torch.testing.assert_close(a,b)
        self.assertEqual(ma,mb)
        self.assertTrue(edge_index_to_pairs(self.original)<=edge_index_to_pairs(a))
        self.assertLessEqual(ma['changed_pairs'],ma['budget_pairs'])
        torch.testing.assert_close(self.x,before_x)
        np.testing.assert_array_equal(self.y,before_y)
        self.assertTrue(all(self.y[i]!=self.y[j] for i,j in ma['inserted_pairs']))

    def test_zero_budget_and_missing_classes(self):
        result,meta=adaptive_edge_insertion(PairSensitiveClassifier(1),self.x,self.original,self.y,budget_fraction=0)
        torch.testing.assert_close(result,self.original)
        self.assertEqual(meta['changed_pairs'],0)
        with self.assertRaises(ValueError):
            adaptive_edge_insertion(PairSensitiveClassifier(1),self.x,self.original,np.ones(4))


if __name__=='__main__':unittest.main()
