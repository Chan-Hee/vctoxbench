"""Chemical and pathway axes of response recovery, with two independent gene sets."""
from style import *
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter
from scipy.stats import rankdata,gaussian_kde
B=HERE/'biology/results'
def rd(name):return pd.read_table(B/(name+'.tsv'),float_precision='round_trip')
MODELS=['PR','LDM','DIC','CPA','ExPO','LPM','DCE','CG']
LABEL=['PRnet','LDM','DeepICER','chemCPA','ExPO','LPM','DeepCE','CellGemma']
TEXT=dict(zip(MODELS+['M2'],LABEL+['Measured']))
def pathway(p):
    heading(p,.85,3.12,'a','Ranking chemicals within pathways')
    a=p.axes(20.1,15.35,58.55,47.05)
    d=pd.concat([tab('S20','a'),tab('S20','b')])
    m=MODELS+['M2']
    z=pd.read_table(HERE/'biology/input/aggregate_reference.tsv')
    key(p,64.8,3.24,'Mean',INK,'D',3.74,False,6.5)
    p.txt(48.6,9.14,'62 pathways, both screens',6.86,INK)
    a.set_xlim(-.061,.244);a.set_ylim(8.72,-.57)
    a.spines['left'].set_visible(False)
    vzero(a,0,'#6B747F')
    rg=np.random.default_rng(81377)
    for j,s in enumerate(m):
        ar=d[d.source==s].rho.to_numpy()
        q=unique(z,cell='combined',source=s)
        assert len(ar)==62 and abs(ar.mean()-q.rho)<1.e-12
        c=V if s!='M2' else M
        yp=j+.18*(j==8)
        # All distributions use the same absolute bandwidth on the correlation scale.
        xx=np.linspace(ar.min(),ar.max(),280)
        den=gaussian_kde(ar,bw_method=.0065/ar.std(ddof=1))(xx)
        spread=.361*den/den.max()
        a.fill_between(xx,yp-spread,yp+spread,facecolor=c,alpha=.78,lw=.4,edgecolor=edge(c))
        q1,q3=np.quantile(ar,[.25,.75])
        a.plot([q1,q3],[yp,yp],color=edge(c,.47),lw=1.0)
        far=ar[(ar<q1-1.5*(q3-q1))|(ar>q3+1.5*(q3-q1))]
        a.scatter(far,np.full_like(far,yp),color=c,edgecolors=[edge(c)],lw=0.32,s=4.5,zorder=4)
        a.plot(q.rho,yp,marker='D',mec='white',mew=.32,ms=3.76,color=INK,zorder=7)
    a.axhline(7.57,c='#C0C7D0',lw=.45,clip_on=False,xmin=-.29)
    a.set(xticks=[-.05,0,.05,.10,.15,.2],yticks=[*range(8),8.18],yticklabels=[TEXT[k] for k in m],xlabel='Rank correlation with independent culture (ρ)')
    a.xaxis.set_major_formatter(decimals(2))
    a.tick_params(axis='y',length=0,pad=2.4,labelsize=6.76)
def link(p):
    heading(p,85.15,3.12,'b','Chemical ranking and assay prediction')
    d=rd('controlled_effects').query("panel=='common16' and assay=='macro'")
    assert len(d)==27 and d.n.eq(677).all()
    key(p,151.3,3.24,'Other models','#99D1C9','o',3.7,False,6.48)
    p.txt(131.7,8.05,'16 pathways, 677 chemicals in both screens',6.83,INK)
    for j,cell in enumerate(CELLS):
        q=d[d.setting==cell].set_index('source').loc[MODELS+['M']].reset_index()
        a=p.axes(98.7+38.1*j,15.75,34.6,34.45)
        a.set(xlim=(-.071,.168),xticks=[-.05,0,.05,.10,.15],ylim=(-.015,.032),
              yticks=[-.01,0,.01,.02,.03])
        a.xaxis.set_major_formatter(decimals(2))
        a.yaxis.set_major_formatter(decimals(2))
        a.set_title(CELLNAME[cell],size=7.18,pad=2.5)
        if not j:a.set_ylabel('ΔAUROC over ensemble',size=7.1)
        else:a.tick_params(axis='y',labelleft=False)
        a.tick_params(labelsize=6.35)
        vzero(a,0,'#737D85')
        hzero(a,0,'#737D85')
        for row in q.itertuples():
            focus = row.source in ('ExPO','M')
            col = M if row.source=='M' else '#15897C' if focus else '#99D1C9'
            if focus:
                a.hlines(row.delta_auroc,row.rho_lo,row.rho_hi,lw=.63,color=col,zorder=2)
                a.vlines(row.rho,row.delta_auroc_lo,row.delta_auroc_hi,lw=.63,color=col,zorder=2)
            a.plot(row.rho,row.delta_auroc,marker='s' if row.source=='M' else 'o',
                   ms=4.82 if focus else 3.54,mfc=col,alpha=1. if focus else .85,mec=edge(col),
                   mew=.36,zorder=5 if focus else 3)
            if focus:
                label = 'Measured' if row.source=='M' else 'ExPO'
                xy = ([(.04,.025),(.045,.025)][j] if row.source=='M' else [(.002,.014),(.092,-.0092)][j])
                a.text(*xy,label,ha='center',va='center',fontsize=6.56,color=edge(col,.79),
                       bbox=dict(facecolor='white',edgecolor='none',pad=.26))
    p.txt(134.82,57.88,'Chemical rank correlation (ρ)',7.04,INK)
    # The two sets of marginal intervals above do not test a paired difference.
    # Supply the direct contrast on both axes from the same scaffold resamples.
    for x,z in [(97.46,'Measured − ExPO'),(124.00,'HepaRG'),(156.45,'MCF-7')]:
        p.txt(x,62.22,z,6.58,INK,True)
    p.ax.plot([85.7,172.76],[64.07]*2,c='#9CA8AD',lw=.41)
    for j,(metric,label) in enumerate([('rho','Δρ'),('auroc','ΔAUROC')]):
        y=66.32+3.59*j
        p.lt(86.32,y,label,6.64,INK)
        for k,setting in enumerate(CELLS):
            row=unique(d,setting=setting,source='ExPO')
            z,lo,hi=[row[metric+'_gap'+suffix] for suffix in ('','_lo','_hi')]
            dec = 3 if metric=='rho' else 4
            text=nice(z,dec)+' ('+nice(lo,dec)+', '+nice(hi,dec)+')'
            p.txt([124.00,156.45][k],y,text,6.38,INK)

def shared(p):
    heading(p,.85,80.0,'c','Measured RNA at 100 µM')
    key(p,66.0,80.12,'TNFα via NF-κB','#BE4262','o',4.05,sz=6.35)
    key(p,46.5,80.12,'E2F targets','#2F67A2','s',4.01,sz=6.35)
    for j,(name,col,title) in enumerate([('d','#DC7745','All actives'),('e','#188F73','Single actives only')]):
        d=tab(5,name);f=tab(5,name+'_trend');q=tab(5,name+'_correlation').iloc[0]
        assert len(d)==62 and abs(spearmanr(d.ARE,d.MMP).statistic-q.rho)<1.e-10
        a=p.axes(12.75+41.2*j,89.5,36.4,35.7)
        a.set(xlim=(-1.48,1.48),ylim=(-1.64,1.82),xticks=[-1,0,1],yticks=[-1,0,1])
        a.set_title(title,fontsize=7.09,pad=3)
        if not j:a.set_ylabel('MMP contrast (s.d.)')
        else:a.tick_params(axis='y',labelleft=False)
        hzero(a,0,'#ADB4BA');vzero(a,0,'#ADB4BA')
        a.fill_between(f.x,f.fit_lo,f.fit_hi,fc=col,alpha=.195,edgecolor='none')
        a.plot(f.x,f.fit,c=col,lw=.95,zorder=2)
        a.scatter(d.ARE,d.MMP,c='#1F262B',s=9.0,alpha=.74,edgecolor='none',zorder=3)
        a.text(.036,.947,'ρ = '+nice(q.rho,2),ha='left',va='top',transform=a.transAxes,fontsize=6.77)
        for tag,col,mk in [('TNFA_SIGNALING_VIA_NFKB','#BE4262','o'),('E2F_TARGETS','#2F67A2','s')]:
            row=unique(d,signature=tag)
            a.plot(row.ARE,row.MMP,ms=4.7,marker=mk,mec='white',mew=.47,mfc=col,zorder=5)
    p.txt(51.45,133.09,'ARE contrast (s.d.)',7.09,INK)
def dose(p):
    heading(p,95.3,80.0,'d','Measured stress response in MCF-7')
    b=tab(5,'b');cc=tab(5,'c')
    a=p.axes(109.35,89.5,61.1,35.7)
    a.set(xlim=(-.167,2.19),ylim=(-.159,1.235),xticks=[0,1,2],yticks=[0,.3,.6,.9,1.2],xticklabels=['1','10','100'],
          xlabel='Nominal concentration (µM)',ylabel='Mean log$_{2}$ response')
    a.yaxis.set_major_formatter(decimals(1))
    hzero(a)
    cols=['#6C7884','#249387','#647BC1','#D36A39'];markers=['s','D','^','o']
    labels=['Neither','MMP only','ARE only','Both']
    for k,i in enumerate([0,2,1,3]):
        u=b[b.status==i].sort_values('level')
        yy=cc[(2*cc.ARE+cc.MMP)==i].score
        assert len(yy)==u.n.iat[0] and abs(yy.mean()-u['mean'].iat[-1])<1.e-6
        x=np.arange(3)+(k-1.5)*.057
        ls=['--','-','-.','-'][i]
        a.plot(x,u['mean'],ls=ls,lw=.91,c=cols[i])
        for xv,(_,row) in zip(x,u.iterrows()):
            ci(a,xv,row['mean'],row.mean_lo,row.mean_hi,cols[i],markers[i],ms=3.71,vert=True,cap=1.45,openmark=i==0,lw=.66)
        leg=91.2+k*4.07
        p.ax.plot([113.55,119.25],[leg,leg],ls=ls,lw=.91,c=cols[i])
        p.ax.plot(116.4,leg,ls='',marker=markers[i],mfc='white' if i==0 else cols[i],
                  mec=edge(cols[i]),mew=.51 if i==0 else .34,ms=3.7)
        p.lt(120.51,leg,labels[i]+' ('+str(len(yy))+')',6.65,INK)
def stress(p):
    heading(p,.85,140.9,'e','Dual actives versus double negatives')
    p.rt(66.6,140.95,'Effect',6.65,INK)
    y=rd('stress_individual').query("dose==100 and setting=='MCF7'")
    a=y.pivot(index='pathway',columns='source',values='source_effect').loc[:,['M2']+MODELS]
    ref=y.pivot(index='pathway',columns='source',values='reference_effect')
    assert np.allclose(ref.values,ref.iloc[:,[0]].values)
    a.insert(0,'Ref',ref.iloc[:,0])
    a=a.sort_values('Ref',ascending=False).iloc[[*range(5),*range(-5,0)]]
    labs={'E2F_TARGETS':'E2F targets','G2M_CHECKPOINT':'G2/M checkpoint','TNFA_SIGNALING_VIA_NFKB':'TNFα via NF-κB','P53_PATHWAY':'p53 pathway','p53':'p53 footprint','TNFa':'TNFα footprint','MYC_TARGETS_V2':'MYC targets v2','HYPOXIA':'Hypoxia'}
    cm=LinearSegmentedColormap.from_list('activity',['#204876','#5797C1','#BFDCEB','#F7F7F7','#F9CBA7','#E57952','#AB3248'])
    ax=p.axes(26.7,150.22,67.3,36.3)
    assert np.abs(a.values).max()<=.8
    im=ax.pcolormesh(np.arange(11)-.5,np.arange(11)-.5,a.values,cmap=cm,vmin=-.8,vmax=.8,
                      edgecolors='face',lw=0.32,antialiased=False)
    ax.set_xlim(-.5,9.5)
    ax.set_ylim(9.5,-.5)
    for v in range(9):
        ax.axvline(.5+v,c='white',lw=2.45 if v==1 else .52)
        ax.axhline(.5+v,c='white',lw=1.48 if v==4 else .48)
    for s in ax.spines:ax.spines[s].set_visible(False)
    ax.set_xticks(range(10),labels=['Reference','Measured']+LABEL,rotation=44,ha='right',rotation_mode='anchor')
    ax.set_yticks(range(10),labels=[labs.get(k,k) for k in a.index])
    ax.tick_params(axis='both',length=0,labelsize=6.47,pad=2.38)
    p.txt(33.4,146.87,'Observed',6.67,INK)
    p.txt(67.15,146.87,'Virtual cell predictions',6.67,INK)
    for x,w,c in [(26.7,13.1,M),(40.5,53.5,V)]:
        p.ax.plot([x,x+w],[149.0,149.0],c=c,lw=.93,solid_capstyle='butt')
    col=p.fig.colorbar(im,cax=p.axes(68,139.94,25.73,1.93),orientation='horizontal',ticks=[-.8,-.4,0,.4,.8])
    col.ax.tick_params(labelsize=6.26,pad=.6,length=1.12,width=.32)
    col.outline.set_visible(False)
def models(p):
    heading(p,98.8,140.9,'f','Group effects and chemical ranks')
    a=p.axes(114.12,150.22,56.56,36.3)
    t=rd('stress_independent').query("dose==100 and setting=='MCF7'")
    assert len(t)==9 and t.n.eq(446).all()
    a.set(xlim=(-.19,.83),ylim=(-.009,.057),xticks=[0,.2,.4,.6,.8],yticks=[0,.02,.04],
          xlabel='Effects across 62 pathways (ρ)',ylabel='Chemical ranks (mean ρ)')
    hzero(a)
    a.xaxis.set_major_formatter(decimals(1))
    a.yaxis.set_major_formatter(decimals(2))
    p.txt(142.4,146.8,'54 dual actives and 392 double negatives',6.55,INK)
    points={'PR':(.116,.0047),'LDM':(.293,.00318),'DIC':(.607,.0247),'CPA':(.48,.0117),
            'ExPO':(.475,.044),'LPM':(-.118,-.0033),'DCE':(.222,.0156),'CG':(-.018,.0206),'M2':(.607,.0515)}
    for m in MODELS+['M2']:
        z=unique(t,source=m)
        co=V if m!='M2' else M
        a.plot(z.across_pathways,z.within_pathway,marker='o' if m!='M2' else 's',
               ms=4.51,mfc=co,mec=edge(co),mew=.44,ls='',zorder=3)
        x0,y0=points[m]
        a.text(x0,y0,TEXT[m],ha='right' if m in ['M2','ExPO'] else 'center' if m in ['PR','LPM','CG','DCE'] else 'left',va='center',fontsize=6.48)
def draw():
    p=Plate('Fig5',200.9)
    pathway(p);link(p);shared(p);dose(p);stress(p);models(p)
    export(p,'Pathway responses in groups of active chemicals and recovery of individual chemical rankings')
if __name__=='__main__':draw()
