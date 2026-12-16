"""Independent 24-h HepaRG transfer using public GSE296254 test samples only.
Reconstruct responses from the exported counts and original vehicle controls. No outcome data are used."""

from base import *
from prep_panel import identity, scaffold, rdBase
from pack_profiles import reduce_rows

D = P / "outputs/finetuning_v13/GSE296254"
E = W / "profiles/external"


def prepare():
    E.mkdir(exist_ok=True, parents=True)
    x = pd.read_table(D / "pairs.tsv")
    samples = pd.read_table(D / "all_samples_audit.tsv")
    lm = pd.read_table(D / "gene_mapping.tsv").sort_values("model_gene_index")
    with np.load(D / "dedup_observed_landmark_counts.npz") as z:
        assert np.array_equal(samples.sample_id, z["sample_id"])
        present = lm.present.to_numpy(bool)
        print("mapped targets", len(z["genes"]), np.sum(present), flush=True)
        assert np.array_equal(lm.gene_symbol[present], z["genes"]) or np.array_equal(
            lm.observed_gene_symbol[present], z["genes"]
        )
        count = z["counts"]
        assert np.isfinite(count).all()
        norm = (count / samples.size_factor_C0_reference_only.to_numpy()[:, None]).astype("f4")
    ind = pd.Index(samples.sample_id)
    vehicle = samples.treatment.eq("vehicle control").to_numpy()
    assert vehicle.sum() == 118 and ind.is_unique
    m = ind.get_indexer(x.treated_sample_id)
    assert np.all(m >= 0)
    query = x.treatment_role.eq("test sample")
    with np.load(D / "paired_raw.npz") as src:
        assert np.array_equal(src["row_key"], x.row_key) and np.array_equal(
            src["genes"], lm.gene_symbol
        )
        assert np.allclose(src["raw_target"][:, present], norm[m], rtol=1e-5)
        bg = src["raw_basal"][:, present]
    controls = {k: ind.get_indexer(k.split(";")) for k in x.control_ids.unique()}
    assert min([q.min() for q in controls.values()]) >= 0 and all(
        vehicle[ix].all() for ix in controls.values()
    )
    b = np.stack([norm[controls[cs]].mean(0) for cs in x.control_ids])
    assert np.allclose(bg, b, rtol=2e-5)
    z = np.log2(norm + 0.5)
    delta = z[m] - np.stack([z[controls[cs]].mean(0) for cs in x.control_ids])
    landmark = pd.read_table(A / "rna/landmark_map.tsv")
    assert np.array_equal(landmark.gene_symbol, lm.gene_symbol)
    keep = landmark.both_observed.to_numpy(bool)[present]
    assert keep.sum() == 835, keep.sum()
    delta = delta[:, keep]
    genes = lm.gene_symbol[present].to_numpy(str)[keep]
    z = x.loc[query].copy().rename(columns={"compound_structure_key": "parent_key"})
    assert (
        z.QCstatus.eq("pass_technical_QC").all() and z.time_h.eq(24).all() and z.dose_uM.gt(0).all()
    )
    with rdBase.BlockLogs():
        assert all(
            identity(q.smiles)[0] == q.parent_key
            for q in z.drop_duplicates("parent_key").itertuples()
        )
    assert z.groupby("parent_key").smiles.nunique().max() == 1
    # Distinct plate groups are separate series for the 22 parents assayed more than once.
    group = ["parent_key", "plate_group", "dose_uM"]
    meta = (
        z.groupby(group)
        .agg(smiles=("smiles", "first"), n=("culture", "size"), n_cultures=("culture", "nunique"))
        .reset_index()
    )
    assert meta[["parent_key", "plate_group"]].drop_duplicates().shape[0] == 332
    meta = meta.loc[meta.n_cultures >= 2].copy()
    meta["high_rank"] = meta.groupby(["parent_key", "plate_group"]).dose_uM.rank(
        ascending=False, method="dense"
    )
    meta = meta[meta.high_rank <= 3].copy()
    assert meta.groupby(["parent_key", "plate_group"]).size().eq(3).all()
    meta["dose_level"] = meta.high_rank.map({1.0: 8, 2.0: 6, 3.0: 4})
    meta["seed"] = 719261214 + np.arange(len(meta)) * 8
    meta["exposure_h"] = 24
    meta["cell"] = "HepaRG"
    meta["epa_sample_id"] = meta.plate_group.astype(str)
    meta = meta.reset_index(drop=True)
    loc = pd.MultiIndex.from_frame(meta[group]).get_indexer(pd.MultiIndex.from_frame(z[group]))
    sel = loc >= 0
    assert np.array_equal(np.bincount(loc[sel]), meta.n.values)
    avg = np.zeros((len(meta), len(genes)))
    np.add.at(avg, loc[sel], delta[z.index[sel]])
    avg /= meta.n.values[:, None]
    labels, d = reduce_rows(meta, avg, [4, 6, 8])
    assert len(labels) == 310
    ext = pd.read_table(DD / "validation/external_flags_three_models.tsv")
    flags = ext[ext.excluded_panel == "either"].set_index("parent_key").loc[labels]
    assert int(flags.unseen_parent_and_scaffold.sum()) == 51
    overlap = pd.read_table(DD / "validation/overlap_flags.tsv")
    ov = overlap[overlap.cohort == "GSE296254"].set_index("parent_key").loc[labels]
    prof = np.flatnonzero(cohort_mask("HepaRG") | cohort_mask("MCF7"))
    ov["unique_parent"] = ~ov.index.isin(ids[prof])
    ov["unique_scaffold"] = ov.unique_parent & ~ov.scaffold_key.isin(f.scaffold_key.iloc[prof])
    ov["strict_three"] = flags.unseen_parent_and_scaffold
    ov["strict_two"] = ov.unique_scaffold & ov[
        ["PRnet_parent", "PRnet_scaffold", "LDM_parent", "LDM_scaffold"]
    ].eq(0).all(axis=1)
    assert (
        ov.unique_parent.sum() == 237 and ov.strict_two.sum() == 70 and ov.strict_three.sum() == 51
    )
    ov.to_csv(E / "flags.tsv", sep="\t")
    meta.to_csv(W / "raw/external_HepaRG.tsv", sep="\t", index=False)
    save_npz(E / "M.npz", ids=labels, genes=genes, delta=d, rows=avg.astype("f4"))
    print(
        "study",
        len(z),
        "included",
        sel.sum(),
        "unique concentrations/stock",
        len(meta),
        "parents",
        len(labels),
        "glyphs",
        len(genes),
    )
    print(meta.groupby("dose_level").dose_uM.agg(["size", "min", "median", "max"]))
    manifest = {
        f.name: sha(f)
        for f in [
            D / k
            for k in (
                "pairs.tsv",
                "all_samples_audit.tsv",
                "dedup_observed_landmark_counts.npz",
                "gene_mapping.tsv",
                "paired_raw.npz",
            )
        ]
    }
    save_json(W / "validation/external_sources.json", manifest)


if __name__ == "__main__":
    prepare()
