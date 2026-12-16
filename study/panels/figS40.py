"""One test per list versus two tests requested for the same chemical."""
from followup import *

ORDER = ['structure', *MODELS, 'eight', 'measured']
LAB = ['QSAR', *LABELS, 'Selected', 'Measured']


def turnover(p):
    heading(p, .85, 3.12, 'a', 'ARE and MMP in the original screen')
    z = table(R, 'paired_turnover').groupby(['source','other_call'])[['added','lost']].sum()
    for i,(txt,col) in enumerate([('Lost',ORANGE),('Gained',COOL)]):
        key(p, 26.2+26.6*i,9.94,txt,col,'s',4.57)
    for j, source in enumerate(['eight','measured']):
        v = z.loc[source].loc[[1,0,-1]]
        a = p.axes(21.76+j*32.22,21.95,29.8,40.7)
        a.set_title(['Predicted RNA','Measured RNA'][j],pad=4.5)
        a.set(xlim=(-30,30), xticks=[-20,0,20], xticklabels=['20','0','20'],
              ylim=(2.48,-.48), yticks=range(3),
              yticklabels=['Active','Inactive','Unknown'] if j==0 else ['']*3)
        a.spines['left'].set_visible(False)
        a.tick_params(axis='y', length=0, pad=4.1)
        a.axvline(0,c=Q,lw=.58)
        for k, (col, metric, sign) in enumerate([(ORANGE,'lost',-1),(COOL,'added',1)]):
            a.barh(range(3),v[metric]*sign, height=.57, color=col)
            for r,num in enumerate(v[metric]):
                if num:
                    a.text((num+.9)*sign,r,str(num),ha=['right','left'][k],va='center',
                           color=INK,fontsize=7.03)
    p.txt(52.55,71.43,'Active calls by status in the other assay',7.1,INK)


def allocation(p, t):
    heading(p, 87.8, 3.12, 'b', 'Allocation of 118 tests in 582 chemicals')
    for j,(txt,col) in enumerate([('One positive test', '#7DBDD0'), ('Two positive tests', M)]):
        key(p, 94.37+41.82*j, 9.94, txt, col, 's', 4.48)
    a = p.axes(101.75,21.95,69.46,40.7)
    a.set(xlim=(-.70,6.50), xticks=[0,1,2,3.8,4.8,5.8],
          xticklabels=['QSAR','+Pred','+Meas']*2, ylim=(0,77), yticks=[0,20,40,60],
          ylabel='Active chemicals found')
    a.tick_params(axis='x', length=0, pad=3.8)
    for x,label in [(1.,'Separate lists'),(4.8,'Joint list')]:
        a.text(x,79.1,label,ha='center',va='bottom',clip_on=False)
    for i,policy in enumerate(['separate','joint']):
        for j,method in enumerate(['structure','eight','measured']):
            d = t.query('policy==@policy and source==@method').set_index('metric').observed
            assert d.detected==d.single_hits+d.double_hits and d.calls==d.detected+d.double_hits
            x = (i*3.8)+j
            a.bar(x, d.single_hits, .72, color='#7DBDD0')
            a.bar(x, d.double_hits, .72, bottom=d.single_hits, color=M)
            a.text(x, d.detected+1.6, f'{d.detected:g}', ha='center', va='bottom', color=INK)


def effects(p,t):
    heading(p,.85,82.9,'c','Joint minus separate allocation per 100 tests')
    values = t.query("policy=='joint'")
    for j, (m,lab,lim,ticks) in enumerate([
            ('calls','Active assay calls',(-10,10),[-10,-5,0,5,10]),
            ('detected','Distinct active chemicals',(-18,2),[-15,-10,-5,0]),
            ('double_hits','Chemicals positive in both',(-2,18),[0,5,10,15])]):
        a = p.axes(21.9+51.25*j,95.7,46.64,68.4)
        a.set_title(lab,pad=5.1)
        a.set(xlim=lim,xticks=ticks)
        rows(a, ORDER, ['']*len(ORDER) if j else LAB)
        a.axhline(.5,color='#B2BDC7',lw=.45)
        a.axhline(8.5,color='#B2BDC7',lw=.45)
        for i, source in enumerate(ORDER):
            k = unique(values, source=source, metric=m)
            color, mark = {'structure':(Q,'D'), 'eight':(ACCENT,'o'), 'measured':(M,'s')}.get(source,(V,'o'))
            interval(a,k,'joint_minus_separate',i,color,mark)
    p.txt(96.45,172.75,'Change per 100 tests',7.15,INK)


def draw():
    t = table(R, 'paired_assays').query("sample=='common' and setting=='combined'")
    assert t.n_tests.eq(118).all() and t.n.eq(582).all()
    p = Plate('FigS40', 177.0)
    turnover(p)
    allocation(p,t)
    effects(p,t)
    export(p, 'Joint and separate allocation of ARE and mitochondrial membrane potential assays')


if __name__ == '__main__':
    draw()
