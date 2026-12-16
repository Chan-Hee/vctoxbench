"""Concentration, culture and plate controls. The 969-gene and marker inputs are measured."""
from style import *
from matplotlib.colors import LinearSegmentedColormap
def levels(p):
    heading(p,0.85,3.1,'a','Measured RNA across concentrations')
    d=tab(4,'c')
    z=d.query('context=="all"').set_index('arm')
    a=p.axes(15.6,15.85,67.8,43.1)
    hzero(a)
    rng=np.random.default_rng(16411)
    p.txt(34.35,10.14,'One concentration',6.89,INK)
    p.txt(70.15,10.14,'Combined',6.89,INK)
    pos=[0,1.05,2.1,3.58,4.74]
    for j,arm in enumerate(['QS+Low','QS+Mid','QS+High','QS+NoHigh','QS+M']):
        q=d.query("context!='all' and arm==@arm")
        s=z.loc[arm]
        assert len(q)==12 and abs(q.change.mean()-s.change)<1e-11
        c=M if j<3 else '#8465A4'
        # A compact strip shows all twelve observations without implying a continuous distribution.
        a.scatter(pos[j]+rng.uniform(-.235,.235,12),q.change,s=8.4,c=c,alpha=.39,lw=0.32,edgecolor=[edge(c)],zorder=2)
        ci(a,pos[j],s.change,s.change_lo,s.change_hi,c,'D',ms=4.52,cap=2.68,lw=.91,vert=True)
    a.axvline(2.84,c='#C7CDD1',lw=.50)
    a.set(xticks=pos,xticklabels=['1','10','100','1 + 10','All three'],xlim=(-.52,5.26),ylim=(-.026,.072),yticks=[-.02,0,.02,.04,.06],
          xlabel='Nominal concentration (µM)',ylabel='Change in AUROC')
    a.yaxis.set_major_formatter(decimals(2))
def plate(p):
    heading(p,.85,76.15,'c','Culture replicates')
    heading(p,67.8,76.15,'d','Contribution of the measured response')
    f=tab(4,'d')
    cm=LinearSegmentedColormap.from_list('replicate',['#F3F5FB','#B5C2E1','#475C96'])
    a=p.axes(15.75,88.7,34.3,36.5)
    mat=f.pivot(index='train',columns='test',values='change').to_numpy()
    assert mat.shape==(3,3)
    im=a.pcolormesh(np.arange(4)-.5,np.arange(4)-.5,mat,vmin=.005,vmax=.027,
                    edgecolors='face',lw=0.32,antialiased=False,cmap=cm)
    a.set(xlim=(-.5,2.5),ylim=(2.5,-.5))
    for i in range(3):
        for j in range(3):
            a.text(j,i,nice(mat[i,j]),ha='center',va='center',fontsize=6.96,color='white' if mat[i,j]>.021 else INK,weight='bold' if i==j else 'normal')
    for v in [.5,1.5]:
        a.axvline(v,c='white',lw=1.2)
        a.axhline(v,c='white',lw=1.2)
    for side in a.spines:a.spines[side].set_visible(False)
    a.set(xticks=[0,1,2],yticks=[0,1,2],xticklabels=[1,2,3],yticklabels=[1,2,3],xlabel='Test culture',ylabel='Training culture')
    a.tick_params(length=0)
    p.txt(33,83.6,'Change in AUROC',6.9,INK)
    bar=p.fig.colorbar(im,cax=p.axes(52.0,88.7,2.35,36.5),orientation='vertical',ticks=[.005,.01,.015,.02,.025])
    bar.outline.set_visible(False)
    bar.ax.tick_params(labelsize=6.2,length=1.4,pad=1.27,width=.34)
    key(p,75.25,83.6,'Shared plates',Q,'o',3.8,True)
    key(p,101.9,83.6,'Held-out plates',M,'s',3.66)
    z=tab(4,'summary_plate_effects').query("context=='all' and scope=='pooled'")
    inputs=['QS+Magnitude','QS+Sim','QS+Sim+Magnitude','QS+M','QS+Sim+Magnitude+M']
    names=['Magnitude','Similarity to mean','Both summaries','Gene score','Summaries + gene score']
    for j,(metric,lim,xt,title) in enumerate([('AUROC',.044,[0,.02,.04],'Change in AUROC'),('AP',.101,[0,.05,.10],'Change in average precision')]):
        b=p.axes(98.95+38.2*j,88.7,33.6,36.5)
        b.set(ylim=(4.6,-.6),xlim=(-.003,lim),yticks=[],xticks=xt,xlabel=title)
        b.xaxis.set_major_formatter(decimals(2))
        b.spines['left'].set_visible(False)
        vzero(b,0)
        for i,arm in enumerate(inputs):
            m=unique(z,arm=arm,reference='QS',metric=metric)
            if not j:b.text(-.0044,i,names[i],ha='right',va='center',fontsize=6.65)
            ci(b,i-.155,m.shared,m.shared_lo,m.shared_hi,Q,'o',ms=3.30,cap=1.2,lw=.58,openmark=True)
            ci(b,i+.155,m.held,m.held_lo,m.held_hi,M,'s',ms=3.32,cap=1.2,lw=.61)

def ahr(p):
    heading(p,89.6,3.1,'b','AhR discrimination by CYP1A1 expression')
    a=p.axes(102.22,15.85,68.76,43.1)
    t=tab(5,'g')
    u=tab(5,'g_doses')
    assert len(t)==8 and set(t.positive)=={93}
    a.set_xscale('log')
    a.set(xlim=(.021,137),ylim=(.39,.89),yticks=[.4,.5,.6,.7,.8],xticks=[.03,.1,.3,1,3,10,30,100],
          xticklabels=['0.03','0.1','0.3','1','3','10','30','100'],xlabel='Concentration (µM)',ylabel='AUROC')
    a.xaxis.set_minor_locator(mpl.ticker.NullLocator())
    hzero(a,.5)
    for j,cell in enumerate(CELLS):
        d=u.query('context==@cell and y==0').sort_values('level')
        x=d.median_uM.to_numpy()
        c=SCREEN[cell]
        linekey(p,114.7+26.1*j,10.13,CELLNAME[cell],c,['-','--'][j],['o','s'][j])
        a.fill_between(x,t[cell+'_lo'],t[cell+'_hi'],fc=c,alpha=.19,edgecolor='none')
        a.plot(x,t[cell],color=c,lw=.97,ls=['-','--'][j],marker=['o','s'][j],ms=4.25,mec=edge(c),mew=.32)
def draw():
    p=Plate('FigS33',136.8)
    levels(p);ahr(p);plate(p)
    export(p,'Concentration, culture and plate controls for measured RNA')
if __name__=='__main__':draw()
