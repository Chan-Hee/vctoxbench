"""Partition mean within-pathway Spearman agreement along a training-only axis.

Both the pathway list and the axis are frozen before evaluating the outer
test fold. This diagnostic uses no assay calls. A direction is a contrast
between pathway scores and has no assigned mechanism.
"""
import os
import numpy as np
import pandas as pd
from numba import config, njit, prange, set_num_threads
from scipy.stats import rankdata

from repeatability import (R, BENCH, CELLS, MODELS, SOURCE, B, SEED, OUT,
                           Resample, ci, pathway_order)


def axis(reference, labels):
    u = rankdata(reference, axis=0)
    u -= u.mean(0)
    norm = np.linalg.norm(u, axis=0)
    assert np.all(norm > 0)
    u /= norm
    eig, vectors = np.linalg.eigh(u.T @ u)
    v = vectors[:, -1]
    # Orientation is for displaying coefficients only. The products are invariant.
    anchor = np.flatnonzero(labels == 'TNFA_SIGNALING_VIA_NFKB')
    i = anchor[0] if len(anchor) else np.argmax(np.abs(v))
    if v[i] < 0:
        v = -v
    return v, eig[-1] / len(v), eig[-2] / len(v)


@njit(cache=True, parallel=True)
def weighted_components(order, ends, weights, axes, masks):
    """Unit-norm, centred midranks and projection products with repeated parents."""
    ns, p, n = order.shape
    result = np.zeros((len(weights), len(axes), 10, 4))
    for b in prange(len(weights)):
        w = weights[b]
        total = w.sum()
        if np.count_nonzero(w) < 2:
            continue
        ranks = np.empty((ns, p, n), dtype=np.float64)
        for s in range(ns):
            for j in range(p):
                o = order[s, j]
                r = ranks[s, j]
                k = 0
                shift = -total
                squared = 0.
                while k < n:
                    h = ends[s, j, k]
                    mass = w[o[k]]
                    for z in range(k+1, h):
                        mass += w[o[z]]
                    val = mass + shift
                    squared += val * val * mass
                    for z in range(k, h):
                        r[o[z]] = val
                    shift += 2 * mass
                    k = h
                factor = 1. / np.sqrt(squared) if squared > 0 else 0.
                for i in range(n):
                    r[i] *= factor
        for a in range(len(axes)):
            proj = np.zeros((ns, n), dtype=np.float64)
            p_count = masks[a].sum()
            for j in range(p):
                if not masks[a, j]:
                    continue
                for s in range(ns):
                    for i in range(n):
                        proj[s, i] += ranks[s, j, i] * axes[a, j]
            for r in range(3):
                for j in range(10):
                    s = (r + 1) % 3 if j == 0 else (r + 3 if j == 1 else 4 + j)
                    whole = 0.
                    for q in range(p):
                        if masks[a, q]:
                            for i in range(n):
                                whole += ranks[r, q, i] * ranks[s, q, i] * w[i]
                    along = vsource = vref = 0.
                    for i in range(n):
                        along += proj[r, i] * proj[s, i] * w[i]
                        vsource += proj[s, i] ** 2 * w[i]
                        vref += proj[r, i] ** 2 * w[i]
                    result[b, a, j, 0] += whole / (3 * p_count)
                    result[b, a, j, 1] += along / (3 * p_count)
                    result[b, a, j, 2] += vsource / (3 * p_count)
                    result[b, a, j, 3] += vref / (3 * p_count)
    return result


def direct_test(data, w, mask, v, expected):
    """Use explicitly repeated rows and the orthogonal projector as a check."""
    if np.count_nonzero(w) < 2:
        assert np.max(np.abs(expected)) == 0
        return
    x = rankdata(np.repeat(data[:, mask], w.astype(int), axis=2), axis=2)
    x -= x.mean(axis=2, keepdims=True)
    den = np.linalg.norm(x, axis=2, keepdims=True)
    x = np.divide(x, den, out=np.zeros_like(x), where=den > 0)
    projector = np.outer(v[mask], v[mask])
    other = np.eye(mask.sum()) - projector
    z = projector @ x
    u = other @ x
    for j in range(10):
        ix = [(r + 1) % 3 if j == 0 else (r + 3 if j == 1 else 4 + j) for r in range(3)]
        def product(m):
            return (m[:3] * m[ix]).sum() / (3 * mask.sum())
        full, common, contrast = product(x), product(z), product(u)
        np.testing.assert_allclose(expected[j], [full, common, (z[ix] ** 2).sum() / (3 * mask.sum()),
                                                  (z[:3] ** 2).sum() / (3 * mask.sum())], atol=1e-11)
        assert abs(contrast + common - full) < 1.e-11


def standardized(data, weights, directions, masks):
    assert np.isfinite(data).all() and data.shape[0] == 14
    order = np.argsort(data, axis=-1, kind='stable').astype('i4')
    values = np.take_along_axis(data, order, axis=-1)
    n = order.shape[-1]
    ends = np.broadcast_to(np.arange(1, n+1, dtype='i4'), order.shape).copy()
    ends[..., :-1][values[..., :-1] == values[..., 1:]] = n
    ends = np.minimum.accumulate(ends[..., ::-1], axis=-1)[..., ::-1].copy()
    z = weighted_components(order, ends, weights, directions, masks)
    for r in [0, 26, 1903]:
        for a in range(len(directions)):
            direct_test(data, weights[r], masks[a], directions[a], z[r, a])
    return np.concatenate((z, z[:, :, 2:, :].mean(2, keepdims=True)), axis=2)


def summarize(data, cell, omitted):
    rows = []
    for a, label in enumerate(('all', 'top16')):
        remainder = data[:, a, :, 0] - data[:, a, :, 1]
        for j, source in enumerate(SOURCE):
            rows.append(dict(setting=cell, group=label, source=source, omit=omitted,
                             **ci(data[:, a, j, 0], 'total'), **ci(data[:, a, j, 1], 'first'),
                             **ci(remainder[:, j], 'other'),
                             **ci(remainder[:, 1] - remainder[:, j], 'other_gap'),
                             **ci(data[:, a, j, 2], 'source_share'),
                             **ci(data[:, a, j, 3], 'reference_share')))
    return rows


def evaluate(omit):
    parents = pd.read_table(BENCH / 'study/analysis/panel/compounds.tsv',
                            usecols=['parent_key', 'split_group', 'outer_fold'], keep_default_na=False)
    panels, used = {}, {}
    for cell in CELLS:
        with np.load(R / f'input/{cell}.npz') as a:
            base = parents.iloc[a['index'][a['complete']]]
        used[cell] = (base.split_group != 'c1ccccc1').to_numpy() if omit else np.ones(len(base), bool)
        panels[cell] = base[used[cell]]
    bootstrap = Resample(pd.concat(panels.values()).split_group, B, seed=SEED)
    records, rows, both = [], [], []
    for cell in CELLS:
        df = panels[cell]
        weights = bootstrap(df.split_group)
        with np.load(R / f'input/{cell}.npz') as a:
            names = a['names'].astype(str)
            refs = np.stack([a['Ref_' + str(i)][used[cell]] for i in [1, 2, 3]])
            meas = np.stack([a['X_' + k][used[cell]] for k in ['23', '13', '12']])
            pred = np.stack([a['X_' + k][a['complete']][used[cell]] for k in MODELS])
        result = np.zeros((B+1, 2, len(SOURCE), 4))
        denom = np.zeros(B+1)
        for fold in range(1, 6):
            test = df.outer_fold.to_numpy() == fold
            tr = refs[:, ~test]
            assert not set(df.split_group[test]).intersection(df.split_group[~test])
            _, _, bins = pathway_order(tr, names)
            masks = np.stack((np.ones(62, bool), bins == 0))
            vectors = np.zeros(masks.shape)
            for i, mask in enumerate(masks):
                v, f1, f2 = axis(tr[:, :, mask].mean(0), names[mask])
                vectors[i, mask] = v
                for label, coef in zip(names[mask], v):
                    records.append(dict(setting=cell, fold=fold, omit=omit,
                                        group=['all', 'top16'][i], pathway=label,
                                        weight=coef, train_PC1=f1, train_PC2=f2))
            data = np.ascontiguousarray(np.concatenate((refs[:, test], meas[:, test],
                                                        pred[:, test])).transpose(0, 2, 1))
            w = np.ascontiguousarray(weights[:, test])
            scores = standardized(data, w, vectors, masks)
            effective = w.sum(1) * (np.count_nonzero(w, axis=1) >= 2)
            denom += effective
            result += scores * effective[:, None, None, None]
            print(cell, 'omit', omit, 'fold', fold, flush=True)
        assert denom[0] == len(df) and denom.min() > 0
        result /= denom[:, None, None, None]
        both.append(result)
        rows.extend(summarize(result, cell, omit))
    rows.extend(summarize(np.mean(both, axis=0), 'combined', omit))
    summary = pd.DataFrame(rows)
    suffix = '_omit' if omit else ''
    initial = pd.read_table(OUT / f'repeatability{suffix}.tsv')
    original = initial.query("level == 'integrated' and group in ['all','top16']")
    x = summary.merge(original, on=['setting','source','group'], validate='one_to_one')
    assert len(x) == len(summary) == 66
    np.testing.assert_allclose(x[['total','total_lo','total_hi']], x[['rho','rho_lo','rho_hi']],
                               atol=1e-11, rtol=0)
    return summary, pd.DataFrame(records)


if __name__ == '__main__':
    set_num_threads(min(config.NUMBA_NUM_THREADS, max(1, int(os.getenv('THREADS', '4')))))
    summaries, directions = zip(*(evaluate(flag) for flag in [False, True]))
    for name, tables in [('components', summaries), ('directions', directions)]:
        pd.concat(tables).to_csv(OUT / f'{name}.tsv', sep='\t', index=False)
    print('Verified agreement, its two components and reference confidence intervals.')
