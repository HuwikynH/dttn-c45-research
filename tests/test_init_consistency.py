"""Checks for alignment rejection and ranking ambiguity in cross-training comparisons."""
import unittest

import numpy as np

from scripts.summarize_init_consistency import compare, profiles, require_same_split


class InitConsistencyTests(unittest.TestCase):
    def test_reordered_rows_are_rejected_even_with_same_labels(self):
        ref = {"x_test": np.array([[1., 2.], [3., 4.]]), "y_test": np.array([1, 1])}
        other = {"x_test": ref["x_test"][::-1], "y_test": ref["y_test"].copy()}
        with self.assertRaisesRegex(ValueError, "x_test"):
            require_same_split(ref, other)

    def test_tiny_rank_swap_can_change_top3_with_near_zero_js(self):
        edges = np.array([[0, 1, 2, 3], [4, 4, 4, 4]])
        a = profiles(edges, np.array([[.4], [.3], [.1500001], [.1499999]]), 5)
        b = profiles(edges, np.array([[.4], [.3], [.1499999], [.1500001]]), 5)
        result = compare(a, b)
        self.assertLess(result["js_mean"], 1e-5)
        self.assertEqual(result["top3_jaccard_mean"], .5)
        self.assertEqual(result["top3_changed_fraction"], 1.)
        self.assertEqual(result["tie_inclusive_jaccard_mean"], 1.)
        self.assertEqual(result["n_no_tie"], 0)
        self.assertIsNone(result["js_mean_no_tie"])

    def test_self_weight_is_excluded_and_empty_profiles_are_not_zero_js(self):
        edges = np.array([[0, 1, 2], [2, 2, 2]])
        profile = profiles(edges, np.array([[.1], [.3], [.6]]), 3)
        self.assertEqual(set(profile[2]["weights"]), {0, 1})
        self.assertAlmostEqual(profile[2]["weights"][1], .75)
        self.assertAlmostEqual(profile[2]["weights"][0], .25)
        result = compare(profile, profile)
        self.assertEqual(result["n_comparable"], 1)
        self.assertEqual(result["n_unavailable"], 2)
        self.assertEqual(result["js_mean"], 0.)


if __name__ == "__main__":
    unittest.main()
