"""Small, invented examples exercise the study functions without a data download."""
import unittest

import numpy as np
import pandas as pd

from study.audit import avg
from study.panels.ranking.sampling import quota, simulate, bootstrap_pairs
from tools.screening_example import example


class Scoring(unittest.TestCase):
    def test_tasks_have_equal_weight(self):
        rows = []
        for setting in ['A', 'B']:
            for assay in range(6):
                for _ in range(1 if setting == 'A' else 8):
                    scores = (0., 1.) if setting == 'A' else (1., 0.)
                    rows.extend((setting, assay, y, score) for y, score in enumerate(scores))
        data = pd.DataFrame(rows, columns=['setting', 'assay', 'y', 'score'])
        self.assertEqual(avg(data, 'score'), 0.5)

    def test_missing_task_fails(self):
        data = pd.DataFrame(dict(setting=['A']*2, assay=['x']*2, y=[0, 1], score=[.1, .2]))
        with self.assertRaises(AssertionError):
            avg(data, 'score')

    def test_integer_quota_conserves_tests(self):
        sizes = np.array([[5, 5, 5, 5, 5], [1, 0, 9, 10, 1]])
        allocated = quota(sizes)
        np.testing.assert_array_equal(allocated[0], [1, 1, 1, 0, 0])
        self.assertTrue((allocated <= sizes).all())
        np.testing.assert_array_equal(allocated.sum(1), [3, 3])

    def test_rerank_only_the_window(self):
        self.assertEqual(example(), (1, 3, 4))
        # Only the first chemical is locked. Positives outside the window
        # cannot be rescued even if the secondary score ranks them first.
        order = np.array([[0, 1, 2, 3, 4], [4, 3, 2, 1, 0]], dtype=np.int32)
        hits, _, profiles = simulate(
            np.ones((1, 5), dtype=np.int32), np.array([1, 0, 0, 1, 1], dtype=np.int32),
            order, np.array([2]), np.array([0.0]))
        np.testing.assert_array_equal(hits, [[1, 1]])
        self.assertEqual(profiles[0], 2)

    def test_pair_multiplicity_and_empty_resample(self):
        weights = np.array([[2, 1, 1, 1], [1, 0, 0, 1]])
        result = bootstrap_pairs(weights, np.array([0, 2]), np.array([1, 3]),
                                 np.array([[1.], [0.]]))
        self.assertAlmostEqual(result[0, 0], 2/3)
        self.assertTrue(np.isnan(result[1, 0]))


if __name__ == '__main__':
    unittest.main()
