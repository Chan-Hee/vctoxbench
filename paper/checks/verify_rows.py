from pathlib import Path
import sys, numpy as np
def same(a,b): np.testing.assert_allclose(a,b,atol=1e-12,rtol=0)
def xy(l):return [l.get_xdata()[0],l.get_ydata()[0]]
if sys.argv[1]=='2':
    from plot_figure2 import draw,get
    ax=draw().fig.axes[7]
    y=ax.get_yticks()
    assert len(y)==13
    for mark,key in [('o','V8'),('s','M')]:
        x=get('Q',key).delta
        same([xy(t) for t in ax.lines if t.get_marker()==mark],np.column_stack((np.r_[x,x.mean()],y)))
    conn=[l for l in ax.lines if l.get_color()=='#929EAA']
    same([l.get_ydata() for l in conn],np.column_stack((y,y)))
    print('Figure 2c, 26 estimates on 13 original rows with 13 horizontal connectors. PASS')
else:
    import fig4 as m
    p=m.Plate('Fig4',195.3)
    m.adjacent(p)
    ax=p.fig.axes[2]
    pairs=m.rankdata('pairs').query("design=='paired' and rule=='adjacent'")
    r=m.rankdata('adjacent').query("design=='paired'")
    assert len(r)==1306
    assert [sum((r.delta_eight.gt(0)==x)&(r.delta_measured.gt(0)==y))for x,y in [(0,1),(1,1),(0,0),(1,0)]]==[378,469,239,220]
    rows=[(c,e) for c in m.CELLS for e in m.EP]
    plotted=[l for l in ax.lines if l.get_marker() in ('o','s')]
    assert len(plotted)==39
    conn=[l for l in ax.lines if l.get_color()=='#929DA8']
    assert len(conn)==12
    for i,arm in enumerate(['structure','eight','measured']):
        x=[]
        for k,(c,e) in enumerate(rows):
            t=r[(r.context==c)&(r.endpoint==e)]['delta_'+arm]
            assert (t!=0).all()
            q=m.unique(pairs,context=c,endpoint=e,arm=arm)
            assert len(t)==q.pairs
            x.append((t>0).mean()*100)
            same(x[-1],100*q.fraction)
            y=k+.53*(k>=6)+[-.210,.125,.125][i]
            pt=plotted[3*k+i]
            same(xy(pt),[x[-1],y])
            if i==0:assert pt.get_markerfacecolor()=='white'
            else:
                same(conn[k].get_ydata(),[y,y])
                same(conn[k].get_xdata()[i-1],x[-1])
        same(xy(plotted[36+i]),[np.mean(x),13.68+(i-1)*.62])
        print(arm,'task mean',round(np.mean(x),6))
    for v in m.pd.read_table(m.HERE/'ranking/results/examples.tsv').itertuples():
        q=r[(r.endpoint==v.assay)&(r.context==v.setting)&(r.active==v.active)&(r.inactive==v.inactive)].iloc[0]
        assert q.delta_eight<0 and (q.delta_measured>0)==(v.assay=='ARE')
        for arm in ('structure','eight','measured'):
            same(q['delta_'+arm],getattr(v,arm+'_active')-getattr(v,arm+'_inactive'))
    print('Fig. 4a,b,e. All quadrants, 1,306 pairs, 12 rows of 3 estimates, 3 means, 12 horizontal connectors and 2 examples. PASS')
