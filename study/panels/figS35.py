"""Matching chemicals and decomposing correct ranking by the original score gap."""
from followup import *

RULES = ['adjacent', 'mutual', 'greedy_0.3', 'greedy_0.5']
NAME = ['Adjacent scores', 'Mutual nearest', 'Tanimoto ≥0.3', 'Tanimoto ≥0.5']


def distributions(p):
    heading(p, .85, 3.18, 'a', 'Pairs formed by score or by chemical similarity')
    z = table(R, 'neighbours')
    z['gap'] = abs(z.structure_active - z.structure_inactive)
    assert len(z) == 2650 and z.gap.min() > 0
    keys = [('adjacent', M, '-', 'Adjacent scores'), ('mutual', ORANGE, '--', 'Mutual nearest')]
    for i, (_, col, ls, name) in enumerate(keys):
        linekey(p, 12.8 + 36.7*i, 10.14, name, col, ls)
    for j, (metric, label) in enumerate([('gap', 'QSAR score gap'), ('tanimoto', 'Tanimoto similarity')]):
        a = p.axes(13.7 + j*37.5, 16.75, 32.85, 39.5)
        for rule, col, ls, _ in keys:
            g = z.loc[z.rule == rule, metric].sort_values()
            a.step(g, np.arange(1,len(g)+1)/len(g), where='post', color=col, ls=ls, lw=1.22)
        a.set(ylim=(-.02, 1.035), yticks=[0,.25,.5,.75,1], xlabel=label)
        if j:
            a.set(xlim=(-.015,1.024), xticks=[0,.25,.5,.75,1])
            a.tick_params(axis='y', labelleft=False)
        else:
            a.set(xscale='log', xlim=(min(1.e-5, z.gap.min()*.85),1.05),
                  xticks=[1.e-5,.001,.1,1], ylabel='Cumulative fraction')
            a.set_xticklabels(['$10^{-5}$', '0.001', '0.1', '1'])
            a.minorticks_off()


def matching(p):
    heading(p, 87.75, 3.18, 'b', 'Effect of the pairing rule on ranking accuracy')
    key(p, 98.7, 10.14, 'Individual models', V)
    key(p, 137.35, 10.14, 'Selected model', M, 's')
    a = p.axes(124.05, 16.75, 46.85, 39.5)
    z = table(R, 'neighbour_effects').query("setting=='both'")
    assert set(z.rule) == set(RULES)
    a.set(xlim=(-9,20), xticks=[-5,0,5,10,15,20], xlabel='Measured − predicted (pp)')
    rows(a, RULES, [label + ' (' + f'{unique(z, rule=k, arm="measured").pairs:,}' + ')'
                    for k, label in zip(RULES, NAME)])
    for i, rule in enumerate(RULES):
        x = z[z.rule == rule].set_index('arm')
        y = x.loc['measured']
        v = np.sort((y.correct - x.loc[MODELS].correct.values) * 100)
        offsets = []
        for value in v:
            used = [j for v1, j in zip(v,offsets) if value-v1 < .76]
            offsets.append(next(t for t in [.018,-.126,-.27,-.414,-.558,-.702] if t not in used))
        a.scatter(v, i+np.array(offsets), color=V, edgecolor=edge(V), lw=0.32, s=10.25)
        interval(a, y, 'vs_eight', i+.235, M, 's', 100)


def reversals(p):
    heading(p, .85, 75.7, 'c', 'Reversals by QSAR score gap')
    heading(p, 88.1, 75.7, 'd', 'Accuracy of the new order')
    d = table(R, 'order_changes').query("context=='all' and rule!='adjacent'")
    for j, (col, ylabel, lower, upper, ticks) in enumerate([
        ('change', 'Pairs reversed (%)', -1, 47, range(0,41,10)),
        ('success', 'Correct among reversals (%)', 5, 100, [20,40,60,80,100])]):
        a = p.axes(14.01+87.1*j, 88.2, 69.7, 38.28)
        if j:
            hzero(a, 50)
        for i, (tag, name, co, mk, ls) in enumerate([('eight','Predicted',V,'o','--'),
                                                     ('measured','Measured',M,'s','-')]):
            z = d.loc[d.arm == tag]
            assert len(z)==7 and z.pairs.sum()==344916
            linekey(p, 19.5+87.1*j+31*i, 82.08, name+' RNA', co, ls, mk)
            valid = z[col].notna()
            y = z.loc[valid]
            x = np.arange(7)[valid] + (i-.5)*.10
            a.plot(x, 100*y[col], c=co, ls=ls, lw=1.01)
            for at, (_, row) in zip(x, y.iterrows()):
                interval(a, row, col, at, co, mk, 100, vertical=True)
        a.set(ylim=(lower,upper), yticks=list(ticks), ylabel=ylabel,
              xlim=(-.32,6.32), xticks=range(7), xticklabels=['0.01','0.025','0.05','0.10','0.20','0.40','1.00'],
              xlabel='Ensemble score gap (bin upper limit)')


def draw():
    p = Plate('FigS35', 140.5)
    distributions(p)
    matching(p)
    reversals(p)
    export(p, 'Chemical similarity and the consequences of reversing a structural ranking')


if __name__ == '__main__':
    draw()
