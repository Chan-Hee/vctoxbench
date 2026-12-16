"""Independent cultures distinguish response repeatability and compound ranking."""
from followup import *

ORDER = ['Repeat', 'M2', *MODELS]
CURVES = [('Repeat', 'Non-landmark repeat', ORANGE, '^', '-'), ('M2','Landmark RNA', M, 's', '-'),
          ('ExPO', 'ExPO', ACCENT, 'o', '--'), ('Mean8', 'Model mean', V, 'D', ':')]


def calibration(p, z):
    for j, t in enumerate(['Pathways ranked in training cultures', 'The 16 most repeatable pathways']):
        heading(p, .85+87.6*j, 3.12, 'ab'[j], t)
        a = p.axes(14.05+87.6*j, 15.97, 69.45, 40.8)
        for i, (name, txt, color, marker, ls) in enumerate(CURVES):
            if j == 0:
                linekey(p, [12.2,61.4,103.4,129.6][i], 9.22, txt, color, ls, marker)
                d = z.query("setting=='combined' and level=='integrated' and source==@name")
                d = d.set_index('group').loc[['top16','next16','next15','last15']]
            else:
                d = z.query("setting=='combined' and group=='top16' and source==@name")
                d = d.set_index('level').loc[['1','10','100']]
            x = np.arange(len(d)) + (i-1.5)*.084
            a.plot(x, d.rho, color=color, lw=.96, ls=ls)
            for at, (_,row) in zip(x,d.iterrows()):
                interval(a, row, 'rho', at, color, marker, vertical=True, size=4.)
        a.set(xticks=range(len(d)), xticklabels=[['1–16','17–32','33–47','48–62'],['1','10','100']][j],
              xlim=(-.3,len(d)-.7), ylim=(-.013,[.205,.298][j]),
              xlabel=['Rank by repeatability','Nominal concentration (µM)'][j],
              ylabel='Held-out rank correlation (ρ)')
        hzero(a)
        a.yaxis.set_major_formatter(decimals(2))


def screens(p, z):
    heading(p, .85, 76.2, 'c', 'Ranking chemicals in each screen')
    for j, cell in enumerate(CELLS):
        a = p.axes(21.6+j*31.9, 89.65, 29.7, 68.7)
        t = z.query("level=='integrated' and group=='top16' and setting==@cell").set_index('source')
        rows(a, ORDER, ['']*len(ORDER) if j else None)
        a.set(xlim=(-.046,.218), xticks=[0,.1,.2])
        a.set_title(CELLNAME[cell], pad=4)
        for i, name in enumerate(ORDER):
            interval(a, t.loc[name], 'rho', i, *channel(name))
        a.axhline(1.5, color='#CED4DB', lw=.45)
    p.txt(52.5, 166.0, 'Rank correlation (ρ)', 7.13, INK)


def components(p):
    heading(p, 88.55, 76.2, 'd', 'Partition of the rank correlation')
    key(p, 98.2, 84.6, 'First component', VIOLET, 's')
    key(p, 134.22, 84.6, 'Remaining axes', COOL, 'o')
    a = p.axes(110.74, 89.65, 60.34, 68.7)
    rows(a, ORDER)
    a.set(xlim=(-.021,.128), xticks=[0,.03,.06,.09,.12], xlabel='Contribution to ρ')
    a.xaxis.set_major_formatter(decimals(2))
    a.axhline(1.5, color='#CED4DB', lw=.45)
    t = table(B, 'components').query("group=='top16' and setting=='combined' and not omit").set_index('source')
    np.testing.assert_allclose(t.total, t['first']+t.other, atol=1e-12)
    for i, name in enumerate(ORDER):
        interval(a, t.loc[name], 'first', i-.156, VIOLET, 's', size=3.66)
        interval(a, t.loc[name], 'other', i+.156, COOL, 'o', size=3.85)


def draw():
    z = table(B, 'repeatability')
    p = Plate('FigS36', 171.3)
    calibration(p, z)
    screens(p, z)
    components(p)
    export(p, 'Pathway repeatability, concentration and shared response variation')


if __name__ == '__main__':
    draw()
