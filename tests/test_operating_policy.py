import unittest
import numpy as np
from xai_robustness.operating_policy import select_threshold


class OperatingPolicyTest(unittest.TestCase):
    def test_recall_first_uses_the_fpr_budget_without_sacrificing_recall_for_accuracy(self):
        y=np.array([1]*10+[0]*90)
        p=np.array([.4]*10+[.45]*5+[.01]*85)
        result=select_threshold([(y,p)],.1)
        self.assertEqual(result['validation_min_recall'],1.)
        self.assertAlmostEqual(result['validation_max_fpr'],5/90)
        self.assertLess(result['threshold'],.4)
        strict=select_threshold([(y,p)],.05)
        self.assertEqual(strict['validation_min_recall'],0.)
        self.assertFalse(strict['reference_recall_99_met'])

    def test_cap_and_recall_are_checked_on_every_validation_observation(self):
        y=np.array([1,1,0,0])
        observations=[(y,np.array([.8,.4,.3,.1])),(y,np.array([.7,.2,.25,.05]))]
        strict=select_threshold(observations,0.)
        self.assertEqual(strict['validation_min_recall'],.5)
        self.assertEqual(strict['validation_max_fpr'],0.)
        relaxed=select_threshold(observations,.5)
        self.assertEqual(relaxed['validation_min_recall'],1.)
        self.assertEqual(relaxed['validation_max_fpr'],.5)

    def test_no_feasible_cutoff_is_reported_honestly(self):
        result=select_threshold([(np.array([0,1]),np.array([1.,.5]))],0.)
        self.assertFalse(result['feasible'])
        with self.assertRaises(ValueError):select_threshold([], .05)
        with self.assertRaises(ValueError):select_threshold([(np.array([0,1]),np.array([0.,np.nan]))], .05)
