"""Synthetic checks, independent of all project datasets."""

import itertools
import unittest

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

import paired as p


def example():
    k = np.arange(30)
    return pd.DataFrame(
        dict(
            context="HepaRG",
            endpoint="LDH",
            parent_key="p" + pd.Series(k).astype(str),
            split_group="g" + pd.Series(k // 2).astype(str),
            outer_fold=(k // 2) % 5 + 1,
            y=k % 2,
            q=0.5,
            qv=k % 2,
        )
    )


class Inference(unittest.TestCase):
    def test_contrasts_and_seed(self):
        df = example()
        a = p.evaluate(df, df)
        b = p.evaluate(df.sample(frac=1, random_state=40))
        pd.testing.assert_frame_equal(a, b)
        x = a.iloc[0]
        self.assertEqual(x.status, "estimated")
        self.assertEqual(x.q_auroc, 0.5)
        self.assertEqual(x.q_ap, 0.5)
        self.assertEqual(x.q_brier, 0.25)
        self.assertEqual((x.q_sensitivity, x.q_specificity), (1, 0))
        self.assertEqual((x.qv_auroc, x.qv_ap, x.qv_brier), (1, 1, 0))
        self.assertEqual((x.delta_auroc_qv_minus_q_lo, x.delta_auroc_qv_minus_q_hi), (0.5, 0.5))
        self.assertEqual(x.valid_bootstraps, 2000)
        self.assertEqual(x.permutations, 10000)
        self.assertAlmostEqual(x.p_holm, min(1, 12 * x.p_permutation))
        self.assertEqual(p.evaluate(df.assign(qv=0.5)).iloc[0].p_permutation, 1)

    def test_holm_and_omissions(self):
        np.testing.assert_allclose(
            p.holm([0.003, np.nan, 0.001, 0.002, 0.0021, 0.6]),
            [0.027, np.nan, 0.012, 0.022, 0.022, 1.0],
        )

    def test_descriptive_and_single_class(self):
        df = example()
        x = p.evaluate(df.iloc[:18]).iloc[0]
        self.assertEqual(x.status, "descriptive")
        self.assertTrue(np.isnan(x.p_holm) and np.isnan(x.qv_auroc_lo))
        self.assertEqual(x.qv_auroc, 1)
        x = p.evaluate(df[df.y.eq(1)]).iloc[0]
        self.assertEqual(x.status, "one_class")
        self.assertTrue(np.isnan(x.qv_auroc) and np.isnan(x.p_holm))

    def test_integrity(self):
        df = example()
        corrupt = [
            df.assign(qv=1.01),
            df.assign(q=np.nan),
            pd.concat([df, df]),
            df.assign(outer_fold=1 + np.arange(30) % 5),
            pd.concat([df, df.assign(context="MCF7", y=1 - df.y)]),
            pd.concat([df, df.assign(context="MCF7", split_group="new")]),
        ]
        for data in corrupt:
            with self.assertRaises(ValueError):
                p.evaluate(data)
        with self.assertRaises(ValueError):
            p.evaluate(df, df.assign(outer_fold=1))

    def test_permutation_identity_and_cluster_bootstrap(self):
        y = np.array([0, 1, 0, 0, 1, 1, 1])
        q = np.array([0.1, 0.7, 0.3, 0.6, 0.7, 0.4, 0.1])
        v = np.array([0.2, 0.3, 0.3, 0.1, 0.7, 0.6, 0.1])
        g = np.array([0, 0, 1, 1, 1, 2, 3])
        weights = p.group_effects(y, q, v, g)
        for signs in itertools.product([-1, 1], repeat=4):
            swap = np.asarray(signs)[g] < 0
            delta = roc_auc_score(y, np.where(swap, q, v)) - roc_auc_score(y, np.where(swap, v, q))
            self.assertAlmostEqual(np.dot(weights, signs) / 48, delta)
        rows = []
        for sample in np.random.default_rng(3).integers(4, size=(80, 4)):
            idx = np.concatenate([np.flatnonzero(g == i) for i in sample])
            if len(np.unique(y[idx])) > 1:
                a, b = [roc_auc_score(y[idx], s[idx]) for s in (q, v)]
                rows.append([a, b, b - a])
        np.testing.assert_allclose(
            p.bootstrap(y, q, v, g, np.random.default_rng(3), 80), rows, atol=1e-14
        )


if __name__ == "__main__":
    unittest.main()
