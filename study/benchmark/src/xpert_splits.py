"""Apply the original structural splits to the XPert support. Repair an empty training validation class with a single whole group move.
Keep the original outer tests immutable. Use training outcomes only and share any repair across assays.
"""

from base import *
from itertools import product

sel = {c: index.isin(pd.read_table(W / "raw/xpert" / f"{c}.tsv").parent_key) for c in cells}
labels = np.vstack(
    [m & f[e].eq(q).values for m in sel.values() for e in eps for q in [0, 1]]
).astype(int)
iseed = int(sys.argv[1]) if len(sys.argv) > 1 else 0
assert 0 <= iseed <= 3
if iseed:
    folds = altpanel("r" + str(iseed))[foldnames].to_numpy(int)
cat = "_r" + str(iseed) if iseed else ""
z = folds.copy()
log = []
for i in range(1, 6):
    code = z[:, i]
    columns = [np.flatnonzero(code == j) for j in range(1, 5)]
    counts = np.stack([labels[:, x].sum(1) for x in columns])
    if counts.min() > 0:
        continue
    for j, cl in np.argwhere(counts == 0):
        eligible = []
        for a in sorted(set(groups[(labels[cl] > 0) & (code > 0)])):
            idx = np.flatnonzero(groups == a)
            old = code[idx[0]] - 1
            if old == j:
                continue
            change = labels[:, idx].sum(1)
            if (counts[old] - change < 1).any():
                continue
            eligible.append((change.sum(), len(idx), int(a), int(old), idx, change))
        assert len(eligible) > 0
        _, n, g, old, idx, change = min(eligible, key=lambda q: q[:3])
        counts[old] -= change
        counts[j] += change
        code[idx] = j + 1
        log.append(
            dict(
                outer=i,
                from_block=old + 1,
                to_block=j + 1,
                structural_group=g,
                rows=n,
                affected_class=cl,
            )
        )
    assert counts.min() > 0
assert np.array_equal(z[:, 0], folds[:, 0]) and np.array_equal(z == 0, folds == 0)
arr = pd.DataFrame(z, index=ids, columns=foldnames)
arr.index.name = "parent_key"
arr.to_csv(W / "raw/xpert" / ("inner" + cat + ".tsv"), sep="\t")
print(log, flush=True)
save_json(W / "validation" / ("xpert_reassign" + cat + ".json"), log)
for c in cells:
    for e in eps:
        k = "xp" + (str(iseed) if iseed else "") + c
        for i in range(1, 6):
            s = Split(k, e, i)
            assert np.array_equal(s.sel, np.flatnonzero(sel[c] & f[e].notna().values))
print("test eligibility OK")
