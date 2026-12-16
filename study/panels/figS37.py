"""Predicting activity from genes or pathway scores across the two screens."""
from followup import *

ORDER = MODELS + ['M']


def ranks(p):
    heading(p, .85, 3.12, 'a', 'Recovery of assay-associated pathways')
    x = table(B, 'pathway_effects').query("metric=='AUROC' and reference=='Q'").merge(
        table(B, 'pathway_recovery'), validate='one_to_one')
    z = table(B, 'pathway_link')
    r = unique(z, reference='Q', weighting='salience', metric='AUROC', assay='macro')
    assert len(x) == 96
    x['rank'] = x.groupby(['setting','assay']).salience.rank(ascending=False)
    a = p.axes(15.5, 16.1, 67.5, 50.23)
    hzero(a)
    a.set(xlim=(8.56,.47), xticks=range(1,9), ylim=(-.085,.067),
          yticks=[-.08,-.06,-.04,-.02,0,.02,.04,.06],
          xlabel='Model rank by pathway recovery (1 = best)', ylabel='ΔAUROC over single QSAR')
    a.yaxis.set_major_formatter(decimals(2))
    key(p, 21.2, 9.34, 'HepaRG', SCREEN['HepaRG'], 'o', 3.76)
    key(p, 42.33, 9.34, 'MCF-7', SCREEN['MCF7'], 's', 3.76)
    key(p, 63.75, 9.34, 'Mean', INK, '_', 6.45)
    a.text(.035,.95,'Mean within-task ρ = '+nice(r.rho,2), ha='left', va='top',
           transform=a.transAxes, bbox=dict(facecolor='white', edgecolor='none', pad=.22))
    for i in range(1,9):
        s = x[x['rank']==i]
        for k, cell in enumerate(CELLS):
            d = s.query("setting==@cell").sort_values('gain')
            assert len(d) == 6
            a.scatter(i+(k-.5)*.295+np.array([-.072,.072,-.015,.095,-.088,.035]),
                      d.gain, color=SCREEN[cell], marker=['o','s'][k], s=11.3, alpha=.77,
                      edgecolor=[edge(SCREEN[cell])], lw=0.32, zorder=3)
        a.plot([i-.315,i+.315], [s.gain.mean()]*2, color=INK, lw=1.04,
               zorder=5, solid_capstyle='butt')


def readouts(p, u):
    heading(p, 88.4, 3.12, 'b', 'RNA features added to the QSAR ensemble')
    features = [('genes', '969 genes', VIOLET,'o'), ('all62','62 pathways', COOL,'s'),
                ('repeat16', 'Top 16', ORANGE, '^')]
    a = p.axes(109.23, 16.1, 61.86, 50.23)
    a.set(xlim=(-.021,.032), xticks=[-.02,-.01,0,.01,.02,.03], xlabel='Mean ΔAUROC')
    a.xaxis.set_major_formatter(decimals(2))
    rows(a, ORDER)
    a.axhline(7.5, lw=.44, color='#CED4DB')
    for k, (tag, label, col, mark) in enumerate(features):
        key(p, [94.36,121.6,152.25][k], 9.34, label, col, mark)
        for j, source in enumerate(ORDER):
            interval(a, u.loc[source], tag, j+(k-1)*.26, col, mark, size=3.26)


def matched_sets(p, u):
    heading(p, .85, 85.33, 'c', 'Selecting 16 pathways by repeatability')
    key(p, 14.3, 92.4, 'Random sets', '#A6B4C7', 'o')
    key(p, 50.37, 92.4, 'Top 16', ORANGE, '^')
    z = table(B, 'pathway_random').query("reference=='QS'").groupby(['source','sample']).delta_auroc.mean()
    a = p.axes(21.24, 98.4, 61.76, 62.10)
    a.set(xlim=(-.015,.022), xticks=[-.01,0,.01,.02], xlabel='Mean ΔAUROC over ensemble')
    a.xaxis.set_major_formatter(decimals(2))
    rows(a, ORDER)
    rng = np.random.default_rng(179)
    a.axhline(7.5, lw=.45, color='#CED4DB')
    for i, src in enumerate(ORDER):
        t = z.loc[src]
        assert len(t)==50
        np.testing.assert_allclose([t.min(), t.median(), t.max()],
                                   u.loc[src,['null_min','null_median','null_max']].astype(float), atol=1.e-9)
        a.scatter(t, i+rng.uniform(-.198,.198,len(t)), color='#67819D',
                  edgecolor='none', s=6.6, alpha=.32)
        a.plot(u.loc[src,'repeat16'], i, '^', ms=4.56, mfc=ORANGE, mec=edge(ORANGE), mew=0.32)


def matched_samples(p):
    heading(p, 88.4, 85.33, 'd', 'Paired evaluation in 1,745 chemicals')
    d = table(B, 'matched_response').query("assay=='macro' and setting=='combined'").set_index('source')
    assert d.n.eq(1745).all()
    for j, (k, low, high, ticks, txt, lab) in enumerate([
            ('rho', -.022, .139, [0,.05,.10], 'Rank recovery', 'Mean ρ'),
            ('delta_auroc', -.016,.020, [-.01,0,.01,.02], 'Added to QSAR', 'Mean ΔAUROC')]):
        a = p.axes(109.36+32.7*j, 98.4, 29.02, 62.1)
        a.set_title(txt, pad=4.22)
        rows(a, ORDER, ['']*len(ORDER) if j else None)
        a.set(xlim=(low, high), xticks=ticks, xlabel=lab)
        a.xaxis.set_major_formatter(decimals(2))
        a.axhline(7.5, lw=.45, color='#CED4DB')
        for i, name in enumerate(ORDER):
            interval(a, d.loc[name], k, i, *channel(name))


def draw():
    p = Plate('FigS37', 173.15)
    u = table(B, 'pathway_utility').query(
        "reference=='QS' and setting=='combined' and assay=='macro' and metric=='auroc'").set_index('source')
    ranks(p)
    readouts(p, u)
    matched_sets(p, u)
    matched_samples(p)
    export(p, 'Pathway selection and discrimination in individual screens')


if __name__ == '__main__':
    draw()
