"""Screening decisions. Every plotted symbol comes from a fold-specific shortlist."""
from style import *
from matplotlib.patches import Rectangle
from scipy.stats import rankdata
D=HERE/'ranking/results'
def read(n):
    return pd.read_table(D/(n+'.tsv.gz'),float_precision='round_trip',low_memory=False)
NAMES=['PRnet','LDM','DeepICER','chemCPA','ExPO','LPM','DeepCE','CellGemma']
MODELS=['PR','LDM','DIC','CPA','ExPO','LPM','DCE','CG']
s=read('screens').query("design=='all'").copy()
def case(p):
    heading(p,.85,3.12,'a','MMP screening with MCF-7 RNA')
    key(p,58.72,3.3,'Active','#237C98','o',3.78,False,6.6)
    key(p,75,3.3,'Inactive',Q,'o',3.75,True,6.6)
    t=read('decisions').query("context=='MCF7' and endpoint=='MMP' and design=='all' and candidate").copy()
    assert len(t)==123
    assert list(s.query("context=='MCF7' and endpoint=='MMP' and arm in ['structure','eight','measured']").set_index('arm').loc[['structure','eight','measured'],'hits'])==[100,97,110]
    whole=read('decisions').query("context=='MCF7' and endpoint=='MMP' and design=='all'")
    assert int(whole.take_structure.sum())==123
    assert int(whole.loc[~whole.candidate,'take_structure'].sum())==61
    assert all(t['take_'+arm].sum()==62 for arm in ('structure','eight','measured'))
    p.txt(54.8,7.72,'123 tests with 61 fixed and 62 chosen from 123 candidates',6.73,INK)
    for j,(arm,name,co) in enumerate([('eight','Predicted RNA',V),('measured','Measured RNA',M)]):
        a=p.axes(13.5+45.9*j,15.3,40.84,42.65)
        a.set_title(name+[' (97 hits, −3)',' (110 hits, +10)'][j],fontsize=7.1,pad=4.35)
        a.set(xlim=(-.238,.224),ylim=(-.68,.596),yticks=[-.6,-.3,0,.3,.6],xticks=[-.2,-.1,0,.1,.2])
        a.xaxis.set_major_formatter(decimals(1));a.yaxis.set_major_formatter(decimals(1))
        if not j:a.set_ylabel('Combined score − cutoff')
        else:a.tick_params(axis='y',labelleft=False)
        x,y=t.margin_structure,t['margin_'+arm]
        assert ((x>0)==t.take_structure).all() and ((y>0)==t['take_'+arm]).all()
        add=(x<0)&(y>0);lost=(x>0)&(y<0)
        assert add.sum()==lost.sum()==17
        a.add_patch(Rectangle((-.238,0),.238,.596,fc='#E3F2F0',ec='none',zorder=-1))
        a.add_patch(Rectangle((0,-.68),.224,.68,fc='#FCF0EB',ec='none',zorder=-1))
        for r in ['top','right']:a.spines[r].set_visible(True)
        vzero(a,0,'#7B828A');hzero(a,0,'#7B828A')
        # Empty circles preserve inactive candidates against the shaded quadrants.
        sel=t.y==1
        a.scatter(x[~sel],y[~sel],s=10.0,facecolors='white',edgecolors='#8C949D',lw=.53,zorder=2)
        a.scatter(x[sel],y[sel],s=11.5,alpha=.82,c='#237C98',edgecolor='white',lw=0.32,zorder=3)
        for sel,lab,x0,y0,al,clr in [(add,'In',.033,.91,'left','#195C53'),(lost,'Out',.969,.062,'right','#993F28')]:
            a.text(x0,y0,('Gained ' if lab=='In' else 'Lost ')+str(t.loc[sel,'y'].sum())+'/17',transform=a.transAxes,ha=al,va='center',color=clr,fontsize=6.37,weight='bold')
    p.txt(56.84,66.1,'QSAR ensemble score − cutoff',7.12,INK)
def endpoint(p):
    heading(p,105.0,3.12,'b','Net gain at 10% capacity')
    arms=[('eight','Predicted RNA',V),('measured','Measured RNA',M)]
    for k,(_,tag,c) in enumerate(arms):
        x=111.8+k*29.38
        p.ax.plot([x,x+2.69],[10.06]*2,color=c,lw=3.57,solid_capstyle='butt')
        p.lt(x+3.8,10.05,tag,6.52,INK)
    for i,cell in enumerate(CELLS):
        a=p.axes(118.4+i*27.62,18.57,24.63,39.38)
        a.set(xlim=(-6.75,11.57),xticks=[-5,0,5,10],yticks=range(6),ylim=(5.56,-.58))
        a.set_title(CELLNAME[cell],pad=3.85,fontsize=7.09)
        a.spines['left'].set_visible(False)
        a.set_yticklabels([ASSAY[k] for k in EP] if not i else ['']*6)
        a.tick_params(axis='y',length=0,pad=1.84)
        a.tick_params(axis='x',labelsize=6.48)
        a.axvline(0,lw=.41,c='#354353')
        for j,(k,_,c) in enumerate(arms):
            q=s[(s.context==cell)&(s.arm==k)].set_index('endpoint').loc[EP]
            yy=np.arange(6)+(j-.5)*.35
            a.barh(yy,q.net,height=.315,color=c,edgecolor='none')
            # Explicit zero marks distinguish absence of a gain from missing data.
            zero=q.net.eq(0).values
            a.plot(np.zeros(zero.sum()),yy[zero],'|',color=c,mew=1.04,ms=3.5)
    p.txt(144.7,66.08,'Change in active calls',7.09,INK)
def models(p):
    heading(p,.85,74.85,'c','Active calls gained and lost in 1,114 tests')
    z=s.query("context=='all'").set_index('arm')
    assert z.loc['structure','hits']==717 and z.tests.eq(1114).all()
    names=NAMES+['Selected','Measured']
    cols=MODELS+['eight','measured']
    x=20.25;y=91.54;w=56.0;h=50.55
    a=p.axes(x,y,w,h)
    a.set(xlim=(-96,128),ylim=(9.98,-.61),xticks=[-80,-40,0,40,80,120],yticks=[])
    a.set_xticklabels(['80','40','0','40','80','120'])
    a.set_xlabel('Active calls')
    a.spines['left'].set_visible(False)
    a.axvline(0,c='#353A42',lw=.41)
    lost='#E3895A';gain='#36779D'
    p.txt(29.99,86.98,'Lost',7.01,edge(lost,.66),True)
    p.txt(60.11,86.98,'Gained',7.01,edge(gain,.85),True)
    p.rt(84.9,86.98,'Total',7.01,INK,True)
    p.lt(1.6,81.28,'Expanded QSAR ensemble',6.82,INK)
    p.rt(84.9,81.28,'717 active calls',6.9,INK,True)
    p.ax.plot([1.57,84.98],[83.64]*2,lw=.4,c='#A1A9AF')
    for j,k in enumerate(cols):
        q=z.loc[k]
        y0=j+(.32 if j>=8 else 0)
        a.barh(y0,-q.lost,color=lost,edgecolor='none',height=.62)
        a.barh(y0,q.gained,color=gain,edgecolor='none',height=.62)
        a.text(-q.lost-3.,y0,str(q.lost),ha='right',va='center',fontsize=6.58,c='#6D4634')
        a.text(q.gained+3.,y0,str(q.gained),ha='left',va='center',fontsize=6.58,c='#1E4E6C')
        yy=y+(y0+.61)/10.59*h
        p.rt(19.1,yy,names[j],6.66,INK,j>=8)
        p.rt(84.68,yy,f'{q.hits:,}',6.87,INK,j>=8)
    a.plot([-171,163],[7.66,7.66],lw=.45,color='#BEC3C9',clip_on=False)
def broad(p):
    heading(p,90.8,74.85,'d','Mean gain across 12 tasks')
    linekey(p,106.05,82.6,'Predicted RNA',V,'--','o')
    linekey(p,139.35,82.6,'Measured RNA',M,'-','s')
    x=read('budget').query('context=="all" and design=="all" and policy=="cutoff"')
    a=p.axes(104.87,88.25,65.86,53.84)
    a.set(xticks=[2,5,10,15,20,25,30],xlim=(1,31),yticks=[-4,-2,0,2,4,6],ylim=(-4.3,6.46),
          xlabel='Fraction of chemicals tested (%)',ylabel='Additional active calls per 100 tests')
    hzero(a)
    for k,col,m,ls in [('eight',V,'o','--'),('measured',M,'s','-')]:
        z=x[x.arm==k].sort_values('percent')
        a.fill_between(z.percent,z.gain_lo,z.gain_hi,alpha=.18,fc=col,edgecolor='none')
        a.plot(z.percent,z.gain,lw=1.,ls=ls,marker=m,ms=4.22,c=col,mec=edge(col),mew=.32)
        r=unique(z,percent=10)
        a.annotate(f'{r.gain:+.2f}'.replace('-','−'),(10,r.gain),xytext=(0,6 if k=='measured' else -9.5),textcoords='offset points',fontsize=6.66,weight='bold',color=edge(col,.60),ha='center')
def draw():
    p=Plate('Fig6',153.2)
    case(p);endpoint(p);models(p);broad(p)
    export(p,'Screening yield after reranking candidates near a structural cutoff')
if __name__=='__main__':draw()
