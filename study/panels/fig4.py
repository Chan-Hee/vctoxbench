"""Rank resolution and the contribution of a measured transcriptome."""
from style import *
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import NullLocator
def rankdata(name):
    return pd.read_table(HERE/'ranking/results'/(name+'.tsv.gz'),float_precision='round_trip')
def adjacent(p):
    heading(p,.85,3.1,'a','Adjacent ranks with opposite assay calls')
    heading(p,81.2,3.1,'b','Correct rankings in each task')
    r=rankdata('adjacent').query("design=='paired'").copy()
    assert len(r)==1306 and (r[['delta_eight','delta_measured']]!=0).all().all()
    p.txt(43.05,10.25,'1,306 pairs, active score minus inactive score',7.,INK)
    a=p.axes(15.75,15.2,54.8,54.8)
    hzero(a,0,'#8E969F');vzero(a,0,'#8E969F')
    # Symmetric transform preserves sign and resolves scores close to zero.
    for axis in ['x','y']:
        getattr(a,'set_'+axis+'scale')('asinh',linear_width=.018)
        ticks=[-.5,-.1,-.02,0,.02,.1,.5]
        getattr(a,'set_'+axis+'lim')(-1.37,1.37)
        getattr(a,'set_'+axis+'ticks')(ticks,labels=['−0.5','−0.1','−0.02','0','0.02','0.1','0.5'])
        getattr(a,axis+'axis').set_minor_locator(NullLocator())
    a.tick_params(labelsize=6.24)
    a.set_xlabel('Score difference with predicted RNA')
    a.set_ylabel('Score difference with measured RNA')
    cols=[['#868E94',M],[V,'#215475']]
    x,y=r.delta_eight,r.delta_measured
    for i in range(2):
        for j in range(2):
            m=((x>0)==i)&((y>0)==j)
            co=cols[i][j]
            a.scatter(x[m],y[m],c=co,s=5.55,alpha=.57,lw=0,edgecolor='none')
            label=[['Neither correct','Measured RNA only'],['Predicted RNA only','Both correct']][i][j]
            # Keep the outermost number bold and the adjoining description secondary.
            for is_count,text in [(True,str(m.sum())),(False,label)]:
                inset = 2.1 if is_count else 16.5
                a.annotate(text,(i,j),xycoords='axes fraction',
                                xytext=(inset*(1-2*i),2.20 if j==0 else -7.05),
                                textcoords='offset points',ha=['left','right'][i],va='baseline',
                                weight='bold' if is_count else 'normal',fontsize=7.4 if is_count else 6.25,
                                color=edge(co,.65),gid='quadrant')
    b=p.axes(113.8,15.2,57.55,54.8)
    z=rankdata('pairs').query("design=='paired' and rule=='adjacent'")
    b.set(xlim=(41.5,82.5),xticks=[45,50,55,60,65,70,75,80],ylim=(14.88,-.59),yticks=[],xlabel='Correct rankings (%)')
    vzero(b,50);b.spines['left'].set_visible(False)
    armkeys=[('structure',Q,'s','QSAR ensemble'),('eight',V,'o','+ Predicted RNA'),('measured',M,'s','+ Measured RNA')]
    for j,(arm,col,m,s) in enumerate(armkeys):
        key(p,[83.2,113.6,143.8][j],10.35,s,col,m,[3.27,3.30,4.12][j],j==0,6.7)
    for k,cell in enumerate(CELLS):
        p.lt(81.55,[17.32,40.55][k],CELLNAME[cell],6.7,INK,True)
        for j,e in enumerate(EP):
            y=k*6.53+j
            q=z[(z.context==cell)&(z.endpoint==e)].set_index('arm')
            assert q.pairs.nunique()==1
            b.text(40.7,y,ASSAY[e]+' ('+str(q.pairs.iloc[0])+')',ha='right',va='center',fontsize=6.52)
            b.plot([q.loc[h,'fraction']*100 for h in ['eight','measured']],[y+.125,y+.125],c='#929DA8',lw=.62,zorder=1)
            values=q.fraction*100
            # The open QSAR square sits above both RNA estimates. Ties share a centre.
            for i,(arm,c,m,s) in enumerate(armkeys):
                b.plot(values[arm],y+[-.210,.125,.125][i],m,ms=[3.27,3.30,4.12][i],
                       mfc='white' if i==0 else c,mec=edge(c) if i!=1 else '#126D66',
                       mew=.61 if i==0 else .31,zorder=[3,5,4][i])
    for y in (5.76,12.45):
        b.plot([20,82],[y,y],lw=.42,color='#D0D5DA',clip_on=False,zorder=-1)
    b.text(20.0,13.68,'Task mean',fontsize=6.75,weight='bold',va='center')
    for j,(arm,c,m,s) in enumerate(armkeys):
        q=unique(z,context='all',arm=arm)
        ci(b,13.68+(j-1)*.62,100*q.fraction,100*q.fraction_lo,100*q.fraction_hi,c,m,3.83,openmark=j==0,cap=1.33,lw=.65)

MODELS=['PR','LDM','DIC','CPA','ExPO','LPM','DCE','CG']
LABEL=['PRnet','LDM','DeepICER','chemCPA','ExPO','LPM','DeepCE','CellGemma']

def switches(p):
    heading(p,.85,86.1,'c','Reversals of adjacent QSAR ranks')
    for x,s,c in [(21.2,'Correction',V),(39.1,'New error',V)]:
        p.ax.plot([x,x+2.69],[93.16]*2,color=c,alpha=1. if x<30 else .30,lw=3.57,solid_capstyle='butt')
        p.lt(x+3.8,93.16,s,6.64,INK)
    p.rt(79.8,93.07,'Correct among\nreversals (%)',6.55,INK,True)
    a=p.axes(20.8,96.75,43.76,35.8)
    t=pd.read_table(HERE/'ranking/results/order_changes.tsv')
    q=t.query("context=='all' and rule=='adjacent'").set_index('arm').loc[MODELS+['eight','measured']]
    pos=np.r_[np.arange(8),8.32,9.47]
    a.set(xlim=(0,50),xticks=range(0,51,10),ylim=(10.12,-.64),yticks=pos,
          yticklabels=LABEL+['Selected','Measured'],xlabel='Adjacent pairs reversed (%)')
    a.tick_params(axis='y',length=0,labelsize=6.6,pad=2.)
    for ix,(y,row) in enumerate(zip(pos,q.itertuples())):
        c=V if ix<8 else ('#087E78' if ix==8 else M)
        assert np.isclose(row.corrected/row.change,row.success)
        a.barh(y,row.corrected*100,.67,color=c,edgecolor='none')
        a.barh(y,row.spoiled*100,.67,color=c,alpha=.30,left=100*row.corrected,edgecolor='none')
        a.hlines(y,row.change_lo*100,row.change_hi*100,color=INK,lw=.53)
        a.plot([row.change_lo*100,row.change_hi*100],[y,y],'|',color=INK,ms=2.15,mew=.4)
        a.text(64.55,y,f'{row.success*100:.1f}',ha='right',va='center',color=INK,weight='bold' if ix>=8 else 'normal',fontsize=6.65)
    a.axhline(7.63,c='#ABB7C5',lw=.41,xmin=-.426,xmax=1.35,clip_on=False)

def gaps(p):
    heading(p,81.2,86.1,'d','Gain across all 344,916 active–inactive pairs')
    z=rankdata('pairs').query("design=='paired' and rule!='adjacent' and context=='all'")
    groups=['0–0.01','0.01–0.025','0.025–0.05','0.05–0.1','0.1–0.2','0.2–0.4','0.4–1']
    assert z[z.arm=='measured'].pairs.sum()==344916
    linekey(p,101.7,93.1,'Predicted RNA',V,'--','o')
    linekey(p,137.2,93.1,'Measured RNA',M,'-','s')
    a=p.axes(99.6,98.2,71.4,34.35)
    hzero(a)
    for k,(m,col,ls,mk) in enumerate([('eight',V,'--','o'),('measured',M,'-','s')]):
        s=z[z.arm==m].set_index('rule').loc[groups]
        a.fill_between(range(7),s.gain_lo.to_numpy()*100,s.gain_hi.to_numpy()*100,fc=col,alpha=.185,edgecolor='none')
        a.plot(range(7),100*s.gain,ls=ls,c=col,lw=.98,marker=mk,mec=edge(col),ms=3.55,mew=0.32)
    a.set(xlim=(-.28,6.28),xticks=range(7),xticklabels=['0.01','0.025','0.05','0.10','0.20','0.40','1.00'],ylim=(-.047*100,14.2),yticks=[-4,0,4,8,12],
          xlabel='Ensemble score gap (bin upper limit)',ylabel='Gain in correct rankings (pp)')
    a.tick_params(axis='x',labelsize=6.54)

def structures(p):
    from structures import draw_molecule
    heading(p,.85,148.7,'e','Pairs with adjacent QSAR scores in the MCF-7 screen')
    d=pd.read_table(HERE/'ranking/results/examples.tsv')
    p.ax.plot([86.86,86.86],[154.2,193.08],lw=.43,c='#C5CAD0')
    for j,ep in enumerate(['ARE','MMP']):
        l=2.6+88.15*j
        v=unique(d,assay=ep)
        assert v.selected=='DIC'
        p.lt(l,156.1,('ARE activation' if j==0 else 'MMP loss'),7.19,INK,True)
        p.lt(l+24.9,156.1,'Tanimoto = '+nice(v.tanimoto,2),6.74,GREY)
        p.ax.plot([l,l+80.85],[159.2,159.2],c='#AAB0BA',lw=.46)
        for k,(key0,label,c) in enumerate([('structure','QSAR',Q),('eight','+Predicted',V),('measured','+Measured',M)]):
            p.txt(l+44.58+15.45*k,162.8,label,6.52,edge(c,.69),False)
        for k,role in enumerate(['active','inactive']):
            yy=171.74+14.25*k
            p.lt(l,yy,role.capitalize(),6.74,INK,False)
            draw_molecule(p,v[role+'_smiles'],ep,l+24.2,yy,25.92,13.7)
            for u,(h,c) in enumerate([('structure',Q),('eight',V),('measured',M)]):
                val=v[h+'_'+role]
                other=v[h+('_inactive' if k==0 else '_active')]
                p.txt(l+44.58+15.45*u,yy,nice(val,5 if u==0 and j==1 else 3),7.1 if u==0 and j==1 else 7.33,INK,val>other)
        p.ax.plot([l,l+80.85],[193.62,193.62],c='#AAB0BA',lw=.46)
def draw():
    p=Plate('Fig4',195.3)
    adjacent(p);switches(p);gaps(p);structures(p)
    export(p,'Chemical ranking with predicted and measured transcriptional responses')
if __name__=='__main__':draw()
