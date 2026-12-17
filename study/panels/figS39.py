"""Response transfer and assay discrimination in a second HepaRG experiment."""
from followup import *


def pathway(p):
    heading(p, .85, 3.12, 'a', 'Ranking against non-landmark RNA in a separate HepaRG study')
    key(p, 116, 3.21, 'Pathways', '#B0BCCB', 'o', 3.45)
    key(p, 141, 3.21, 'Mean and 95% CI', INK, 'D', 3.79)
    z = table(T, 'transfer_ranks')
    h = table(T, 'transfer_paths')
    ties = table(T, 'transfer_resolution')
    rng = np.random.default_rng(168)
    for k, (pop, title, order, xlim, ticks) in enumerate([
        ('shared','Same chemicals in both studies (64)', MODELS+['M'],(-.48,.53),[-.4,-.2,0,.2,.4]),
        ('new','Chemicals on new scaffolds (193)',MODELS+['M'],(-.31,1.02),[-.2,0,.2,.4,.6,.8,1.])]):
        a = p.axes(22.5+86.9*k, 15.83, 61.34, 64.3)
        a.set_title(title, pad=4.6)
        a.set(xlim=xlim, xticks=ticks, xlabel='Chemical rank correlation (ρ)')
        a.xaxis.set_major_formatter(decimals(1))
        rows(a, order, [*LABELS, ['Study 1 RNA','Study 2 RNA'][k]])
        a.axhline(7.5, color='#BDC6CE', lw=.47)
        a.axhspan(7.52,8.48, color='#F0F2FA', zorder=-3, lw=0)
        for i, source in enumerate(order):
            args = dict(population=pop, source=source, level='integrated',
                        aggregation=['within','fold_mean'][k])
            y = unique(z, target='external_other', **args)
            d = unique(ties, **args)
            values = h.loc[(h.target=='external_other') & (h.population==pop) &
                           (h.level=='integrated') & (h.source==source) &
                           (h.aggregation==args['aggregation']), 'rho'].values
            assert len(values)==59 and abs(values.mean()-y.rho) < 1.e-9
            if d.undefined==d.observations:
                assert y.rho==0 and source=='LPM' and pop=='shared'
                a.text(0.022, i, 'All tied', va='center', ha='left', color=INK)
                continue
            a.scatter(values, i+rng.uniform(-.238,.238,len(values)), s=6.0, lw=0, alpha=.43,
                      c='#7397AE' if i<8 else M, zorder=2)
            interval(a, y, 'rho', i, INK, 'D', size=3.53)
            if source=='LPM':
                a.text(.21, i, f'{d.tied_fraction*100:.1f}% tied pairs', va='center', ha='left')


def classification(p):
    heading(p, .85, 99.1, 'b', 'Added assay discrimination on new scaffolds')
    z = table(T, 'external_effects').query("population=='all' and metric=='auroc' and reference=='QS'")
    key(p, 108, 99.23, 'Model', V, 'o')
    key(p, 126, 99.23, 'Selected', ACCENT, 'D')
    key(p, 148.5, 99.23, 'Measured', M, 's')
    for j, ep in enumerate(['ARE','MMP','p53']):
        t = z[z.assay==ep].set_index('source')
        pos = t.active.unique().item()
        n = t.n.unique().item()
        a = p.axes(22.24+51.22*j, 115.14, 46.37, 62.16)
        order = MODELS+['V8','M']
        rows(a, order, ['']*len(order) if j else None)
        a.set(xlim=(-.115,.235), xticks=[-.1,0,.1,.2], xlabel='ΔAUROC over ensemble')
        a.xaxis.set_major_formatter(decimals(1))
        a.set_title(f'{ep} ({pos} of {n} active)\nEnsemble AUROC {t.baseline.unique().item():.3f}', pad=4.74)
        a.axhline(7.5, color='#BDC6CE', lw=.46)
        for i, source in enumerate(order):
            if source=='V8' and ep=='p53':
                assert source not in t.index
                a.text(.019,i,'No selection', ha='left', va='center')
                continue
            col, mark = (ACCENT, 'D') if source=='V8' else ((M,'s') if source=='M' else (V,'o'))
            interval(a, t.loc[source], 'gain', i, col, mark)


def draw():
    p = Plate('FigS39', 190.15)
    pathway(p)
    classification(p)
    export(p, 'Transfer of chemical rankings to a second HepaRG study')


if __name__ == '__main__':
    draw()
