"""Rank and discrimination with identical train and test chemicals in the two screens."""
from followup import *
from matplotlib.colors import LinearSegmentedColormap
ORDER = MODELS+['M']


def alone(p):
    heading(p, .85, 3.23, 'a', 'Assay classifiers using 16 common pathways without QSAR')
    key(p, 132.15, 3.42, 'HepaRG', SCREEN['HepaRG'], 'o')
    key(p, 154.6, 3.42, 'MCF-7', SCREEN['MCF7'], 's')
    z = table(B, 'readout_order').query("assay=='macro' and panel=='common16'")
    assert z.pairs.eq(47546).all() and z.close_pairs.eq(2158).all()
    check = table(B, 'within_call').query("assay=='macro' and panel=='common16'")
    assert check.records.eq(2952).all() and check.eligible.eq(2952).all()
    z = z.drop(columns=['n']).merge(check, on=['panel','setting','assay','source'], validate='one_to_one')
    np.testing.assert_allclose(z.structure_rho,z.overall,atol=1e-12)
    for j, (metric, title, xlabel, limits, ticks, mult) in enumerate([
        ('correct', 'All pairs (47,546)', 'Correct rankings (%)', (47.8,72.55), [50,55,60,65,70], 100),
        ('close', 'QSAR gap ≤0.01 (2,158)', 'Correct rankings (%)', (36.2,72.7), [40,50,60,70], 100),
        ('within_call','Within each assay class','Correlation with QSAR (ρ)',(-.05,.567),[0,.1,.2,.3,.4,.5],1)]):
        a = p.axes(21.79+51.15*j, 15.22, 46.8, 65.6)
        a.set_title(title, pad=4.2)
        a.set(xlim=limits, xticks=ticks, xlabel=xlabel, ylim=(8.52,-.52), yticks=range(len(ORDER)),
              yticklabels=[TEXT[m] for m in ORDER] if j==0 else ['']*len(ORDER))
        a.tick_params(axis='y', length=0, pad=3.42)
        a.spines['left'].set_visible(False)
        vzero(a, 50 if j<2 else 0)
        a.axhline(7.5, color='#CDCFD4', lw=.42)
        for k, cell in enumerate(CELLS):
            t = z[z.setting==cell].set_index('source')
            for i, name in enumerate(ORDER):
                interval(a, t.loc[name], metric, i+(k-.5)*.328, SCREEN[cell], ['o','s'][k], mult)
        if j==2:
            a.xaxis.set_major_formatter(decimals(1))


def panel_size(p):
    heading(p, .85, 99.02, 'b', 'Choice of pathways for ranking and prediction')
    z = table(B, 'controlled_effects').query("assay=='macro' and setting!='MCF7_minus_HepaRG'")
    cm = LinearSegmentedColormap.from_list('ranks', ['#92BDD9','#FBFBFC','#F29972'], N=256)
    for j, (metric, title, size, multi, dec) in enumerate([
        ('rho','Chemical ranking (100 × ρ)', 11.5,100,1),
        ('delta_auroc','ΔAUROC (pp)', 1.66,100,1),
        ('delta_ap','ΔAP (pp)', 5.98,100,1)]):
        t = z.pivot(index='source',columns=['setting','panel'], values=metric)
        ix = [(c,f) for c in CELLS for f in ['common16','screen16','all62']]
        mat = t.loc[ORDER, ix].to_numpy()*multi
        assert np.isfinite(mat).all() and np.abs(mat).max() < size
        x = 21.79+51.15*j
        w = 46.83
        p.txt(x+w/2, 107.12, title, 7.32, INK)
        for k, (cell, name) in enumerate(CELLNAME.items()):
            p.txt(x+w*(.25+.5*k), 113.34, name, 7., INK)
            left = x+(w/2)*k
            p.ax.plot([left+.21, left+w/2-.21],[116.25]*2, color=SCREEN[cell], lw=.91)
        a = p.axes(x, 116.80, w, 52.0)
        a.pcolormesh(np.arange(7)-.5,np.arange(10)-.5,mat,cmap=cm,
                     vmin=-size,vmax=size, lw=0.32, edgecolors='face', antialiased=False)
        a.set(xlim=(-.5,5.5), ylim=(8.5,-.5), xticks=range(6), yticks=range(9),
              xticklabels=['Both','One','All']*2,
              yticklabels=[TEXT[m] for m in ORDER] if j==0 else ['']*9)
        for s in a.spines.values():
            s.set_visible(False)
        a.tick_params(length=0, pad=3.7)
        for r in range(9):
            for c in range(6):
                v = mat[r,c]
                a.text(c, r, nice(0. if abs(v)<.05 else v,dec), ha='center', va='center',
                       color=INK, fontsize=7.25)
        for k in range(5):
            a.axvline(k+.5,c='white',lw=2.46 if k==2 else .62)
        for k in range(8):
            a.axhline(k+.5,c='white',lw=2.24 if k==7 else .63)


def draw():
    p = Plate('FigS38', 177.74)
    alone(p)
    panel_size(p)
    export(p, 'Pathway classifiers on common assay data from 677 chemicals')


if __name__ == '__main__':
    draw()
