"""Adaptation in the target screens, with a per-chemical control and matched objectives."""
from style import *
from matplotlib.colors import LinearSegmentedColormap,LogNorm,TwoSlopeNorm
MODELS=['PRnet','LDM','DeepICER']
NAMES=['PR','LDM','DIC']
pr=tab(3,'b')
means=tab('S3','a').query("level=='integrated' and model=='Mean'")
style=[('Frozen',Q,'s'),('Shuffled','#EA9058','^'),('Matched','#239E94','o')]
def profile(p):
    heading(p,.85,3.1,'a','Adapting to measured RNA')
    f=tab(3,'gains')
    assert len(pr)==18 and len(f)==12
    for i,(cell,label) in enumerate(CELLNAME.items()):
        x=[55.6,71.6][i]
        p.ax.plot([x-1.6,x+1.6],[3.2,3.2],c=SCREEN[cell],lw=3.26,solid_capstyle='butt')
        p.lt(x+2.65,3.23,label,6.69,INK)
    for j in range(2):
        x=[16.88,53.1][j]
        a=p.axes(x,13.12,30.15,36.9)
        a.set(ylim=(2.52,-.50),yticks=range(3),yticklabels=MODELS if j==0 else ['']*3)
        a.tick_params(axis='y',length=0,pad=3.1,labelsize=6.65)
        a.spines['left'].set_visible(False)
        a.set_title(['Matched − frozen','Matched − shuffled'][j],pad=3.8,fontsize=7.20)
        if j==0:
            a.set(xticks=[0,.04,.08,.12],xlim=(0,.148))
            a.xaxis.set_major_formatter(decimals(2))
            a.spines['left'].set_visible(True)
        else:
            a.set(xticks=[0,.01,.02],xlim=(-.0035,.025))
            a.xaxis.set_major_formatter(decimals(2))
            vzero(a,0,'#666D74')
        for i,k in enumerate(NAMES):
            for t,cell in enumerate(CELLS):
                q=unique(f,cell=cell,first='R'+k,second=k if not j else 'R'+k+'Perm')
                y=i+(t-.5)*.336
                col=SCREEN[cell]
                if j==0:
                    a.barh(y,q.rho,height=.301,fc=col,edgecolor='none',zorder=1)
                    a.errorbar(q.rho,y,xerr=[[q.rho-q.rho_lo],[q.rho_hi-q.rho]],fmt='none',ecolor='#36434C',elinewidth=.61,capsize=1.41,capthick=.53)
                else:ci(a,y,q.rho,q.rho_lo,q.rho_hi,col,'o',4.32,lw=.92,cap=1.64)
    p.txt(49.43,58.89,'Change in mean profile correlation (Δρ)',7.08,INK)
def specificity(p):
    heading(p,88.9,3.1,'b','Profile agreement by chemical')
    raw=pd.read_table(HERE/'source_data/Fig3/negative_control.tsv.gz')
    cm=LinearSegmentedColormap.from_list('nk',['#CAE2ED','#64B4C9','#3978AB','#1F346C'])
    limits=(-.36,.55)
    for i,cell in enumerate(CELLS):
        for j,(k,model) in enumerate(zip(NAMES,MODELS)):
            t=raw[(raw.cell==cell)&(raw.model==k)]
            assert len(t)==[1159,1621][i]
            for y in ['matched','shuffled']:
                ref=unique(pr,cell=cell,base=k,training=y.capitalize())
                np.testing.assert_allclose([t[y].mean(),t['id_'+y].mean()],[ref.rho,ref.id],atol=1e-13,rtol=0)
            x,y=101.1+21.75*j,12.75+20.35*i
            a=p.axes(x,y,18.6,18.6)
            h=a.hexbin(t.shuffled,t.matched,mincnt=1,gridsize=22,extent=(*limits,*limits),lw=0.32,edgecolors='face',norm=LogNorm(1,125),cmap=cm)
            assert int(h.get_array().sum())==len(t)
            a.plot(limits,limits,c='#53585B',lw=.45,ls=(0,(2,2)),zorder=1.5)
            a.set(xlim=limits,ylim=limits,xticks=[0,.4],yticks=[0,.4])
            a.tick_params(labelsize=6.2,length=1.65,pad=1.0)
            if i==0:
                a.tick_params(axis='x',labelbottom=False)
                a.set_title(model,pad=2.0,fontsize=6.85)
            if j:a.tick_params(axis='y',labelleft=False)
            rho=t.matched.corr(t.shuffled,method='spearman')
            a.text(.032,.957,'ρ = '+nice(rho,2),va='top',transform=a.transAxes,fontsize=6.32,
                   bbox=dict(facecolor='white',edgecolor='none',pad=.21))
            if j==2:p.txt(166.1,y+9.3,CELLNAME[cell],6.65,INK,rot=270)
    p.txt(93,32.2,'Matched training (ρ)',7.22,INK,rot=90)
    p.txt(132.0,58.65,'Shuffled training (ρ)',7.25,INK)
    bar=p.fig.colorbar(h,cax=p.axes(151.1,2.13,18.5,1.60),orientation='horizontal',ticks=[1,10,100])
    bar.ax.minorticks_off()
    bar.outline.set_visible(False)
    bar.set_ticklabels(['1','10','100'])
    bar.ax.tick_params(labelsize=6.28,pad=.54,length=1.4,width=.3)
    p.rt(149.7,3.0,'Count',6.49,INK)
def identification(p):
    heading(p,.85,66.4,'c','Chemical identification')
    p.rt(78.3,66.52,'Chance = 50%',6.87,INK)
    a=p.axes(16.45,76.7,68.95,33.15)
    cm=LinearSegmentedColormap.from_list('identification',['#EDA17B','#F4F5F5','#ABDAD7','#4AB2AB','#086C67'])
    a.set(ylim=(2.5,-.5),xlim=(-.5,5.5))
    a.set_xticks([0,.962,2.007,3,3.962,5.007],labels=['Frozen','Shuffled','Matched']*2)
    a.set_yticks(range(3),labels=MODELS)
    for side in a.spines:a.spines[side].set_visible(False)
    a.tick_params(axis='both',length=0,pad=2.5,labelsize=6.48)
    norm=TwoSlopeNorm(vmin=48.7,vcenter=50,vmax=54.)
    cm=LinearSegmentedColormap.from_list('identification',[(0,'#ED915F'),(.5,'#F2F4F5'),(.65,'#ADE0DC'),(.83,'#4DABA2'),(1,'#045950')])
    mat=np.empty((3,6))
    for i,cell in enumerate(CELLS):
        p.txt(33.69+i*34.475,73.25,CELLNAME[cell],7,INK)
        for j,k in enumerate(NAMES):
            for z,(tag,_,_) in enumerate(style):
                r=unique(pr,cell=cell,base=k,training=tag)
                v=100*r.id
                mat[j,i*3+z]=v
                a.text(i*3+z,j,nice(v,1),ha='center',va='center',fontsize=7.05,c='white' if v>53 else '#0D1014')
    im=a.pcolormesh(np.arange(7)-.5,np.arange(4)-.5,mat,cmap=cm,norm=norm,zorder=-3,
                    edgecolors='face',lw=0.32,antialiased=False)
    for j in [.5,1.5,2.5,3.5,4.5]:a.axvline(j,c='white',lw=3.4 if j==2.5 else .99)
    for j in [.5,1.5]:a.axhline(j,c='white',lw=.99)
    p.rt(51.25,118.8,'Correct pairings (%)',6.8,INK)
    col=p.fig.colorbar(im,cax=p.axes(54,117.65,23.6,1.98),orientation='horizontal',ticks=[49,50,52,54])
    col.ax.tick_params(labelsize=6.1,pad=.7,length=1.3,width=.3)
    col.outline.set_visible(False)
def scatter(p):
    heading(p,88.9,66.4,'d','Profile recovery and assay prediction')
    c=tab(3,'c')
    assert len(c)==36 and (c.delta_rho>0).all() and (c.delta_auc>0).sum()==12
    key(p,96.6,73.08,'HepaRG',SCREEN['HepaRG'],'o',3.9,sz=6.52)
    key(p,112.2,73.08,'MCF-7',SCREEN['MCF7'],'o',3.9,sz=6.52)
    for j,m in enumerate(['o','s','^']):
        key(p,[127.6,141.9,153.6][j],73.08,MODELS[j],GREY,m,3.65,openmark=True,sz=6.52)
    a=p.axes(104.2,77.8,66.5,35.1)
    hzero(a)
    for i,cell in enumerate(CELLS):
        for j,(model,mk) in enumerate(zip(MODELS,['o','s','^'])):
            w=c[(c.model==model)&(c.cell==cell)]
            assert len(w)==6
            a.scatter(w.delta_rho,w.delta_auc,c=SCREEN[cell],marker=mk,alpha=.8,s=[14.2,12.4,16.9][j],lw=.3,edgecolor=[edge(SCREEN[cell],.64)],zorder=3)
    a.set(xlim=(.045,.1475),ylim=(-.043,.035),xticks=[.06,.08,.10,.12,.14],yticks=[-.04,-.02,0,.02],xlabel='Change in profile correlation (Δρ)',ylabel='Change in AUROC')
    a.yaxis.set_major_formatter(decimals(2))
    a.xaxis.set_major_formatter(decimals(2))
    r=spearmanr(c.delta_rho,c.delta_auc).statistic
    a.text(.034,.958,'Spearman ρ = '+nice(r),va='top',fontsize=6.55,transform=a.transAxes)
    for cell,e,x,y,ha in [('HepaRG','Ames',.088,.0183,'right'),('MCF7','Ames',.13,.027,'left'),
                          ('HepaRG','MMP',.088,-.034,'right'),('MCF7','MMP',.129,-.033,'left')]:
        rr=unique(c,cell=cell,model='LDM',endpoint=e)
        connect(a,e,rr.delta_rho,rr.delta_auc,x,y,ha=ha,size=6.45,offset=1.92)
def training(p):
    heading(p,.85,130.25,'e','Training objectives on the same chemicals')
    heading(p,98.5,130.25,'f','CellGemma E4B')
    z=tab(3,'d_means');arms=tab(3,'d')
    assert len(z)==9 and (z['mean']<0).all() and len(arms)==108
    objects=[('RNA','RNA','#6A82C3'),('Label','Assay','#E4825C'),('Joint','Both','#34A692')]
    a=p.axes(16.4,142.2,76.9,30.1)
    for x,(_,txt,co) in zip([30.5,46.0,64.3],objects):
        key(p,x,182.0,txt,co,'s',3.91)
    hzero(a,0,'#555D65')
    p.lt(1.37,137.66,'Gains/12',6.45,INK)
    for i,model in enumerate(MODELS):
        u=arms.query('model==@model').pivot(index=['cohort','endpoint'],columns='objective',values='auc')[['RNA','Label','Joint']]
        loc=np.arange(3)+i*3.95
        for j,(obj,label,co) in enumerate(objects):
            est=unique(z,model=model,objective=obj)
            assert len(u)==12 and abs(u.iloc[:,j].mean()-est['mean'])<1e-9
            assert (u.iloc[:,j]>1.e-12).sum()==est.higher
            a.bar(loc[j],est['mean'],color=co,width=.791,lw=0)
            a.errorbar(loc[j],est['mean'],yerr=[[est['mean']-est.mean_lo],[est.mean_hi-est['mean']]],fmt='none',ecolor='#353E49',elinewidth=.66,capsize=2.04,capthick=.56)
            a.text(loc[j],1.145,str(int(est.higher)),transform=a.get_xaxis_transform(),fontsize=6.72,ha='center',va='center')
        a.plot([loc[0]-.44,loc[-1]+.44],[-.04,-.04],transform=a.get_xaxis_transform(),color='#6E7883',lw=.44,clip_on=False)
        a.text(loc[1],-.078,model,transform=a.get_xaxis_transform(),ha='center',va='top',fontsize=7.0)
    a.set(xticks=[],
          yticks=[-.02,-.015,-.01,-.005,0],ylim=(-.0226,.0042),xlim=(-.65,10.55),ylabel='Change in mean AUROC')
    a.yaxis.set_major_formatter(decimals(3))
    a.tick_params(axis='x',labelsize=6.52)
    d=tab(3,'direct_effects').query("assay=='macro' and metric=='AUROC'")
    key(p,140.5,130.53,'Single',Q,'o',3.55,True,6.52)
    key(p,155.02,130.53,'Ensemble','#5A56A3','D',3.42,False,6.52)
    xx=135.52
    p.txt(114.9,137.73,'Readout',6.84,INK)
    p.txt(xx,137.73,'Alone',6.84,INK)
    p.txt(158.2,137.73,'Added to QSAR',6.84,INK)
    b=p.axes(146.6,142.48,24.5,30.63)
    b.set(ylim=(3.5,-.5),xlim=(-.014,.017),xticks=[-.01,0,.01],yticks=[])
    b.xaxis.set_major_formatter(decimals(2))
    b.spines['left'].set_visible(False)
    b.tick_params(axis='x',labelsize=6.37)
    vzero(b)
    p.ax.plot([100,171.3],[140.5,140.5],lw=.42,c='#79818C')
    p.ax.plot([100,171.3],[157.85,157.85],lw=.42,c='#B9C1CA')
    p.txt(158.75,182.05,'Mean ΔAUROC',7.03,INK)
    for j,(m,nm) in enumerate([('CG','RNA decoder'),('LoRA','RNA decoder + LoRA'),('Head','Assay classifier'),('LabelLoRA','Assay classifier + LoRA')]):
        at=142.48+(j+.5)*30.63/4
        p.lt(99.86,at,nm,6.54,INK)
        t=d.query("structural=='single'")
        solo=t.loc[t.source==m,'estimate'] if m!='CG' else t.loc[t.reference==m,'baseline']
        assert solo.nunique()==1
        p.txt(xx,at,nice(solo.iloc[0]),6.92,INK)
        for k,(base,c,mk) in enumerate([('Q',Q,'o'),('QS','#5A56A3','D')]):
            z0=unique(d,structural=base,source=m,reference='baseline')
            ci(b,j+(k-.5)*.337,z0.difference,z0.difference_lo,z0.difference_hi,c,mk,ms=3.46,cap=1.08,lw=.68,openmark=not k)

def draw():
    p=Plate('Fig3',185.9)
    profile(p)
    specificity(p)
    identification(p)
    scatter(p)
    training(p)
    export(p,'Adaptation and the chemical specificity of predicted RNA responses')
if __name__=='__main__':draw()
