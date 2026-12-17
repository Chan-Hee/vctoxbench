
"""Assay choice, training labels, local ranking, plate separation, allocation and expression summaries."""
from plot import *

def vmkey(d,x,y,t1='Predicted',t2='Measured',gap=29):
    for j,lab in enumerate([t1,t2]):
        d.key(x+gap*j,y,['V','M'][j],lab,8.22,whisker=True)
def fig25():
    d=Drawing('S25',173.17)
    keep='reference=="QS" and scope=="pooled" and arm in ("QS+M","QS+V")'
    a=ext_data(d,'a','metrics_extended',keep)
    b=ext_data(d,'b','means_extended',keep+' and group in ("all","pilot","no_pilot")')
    c=ext_data(d,'c','pair_means_extended','reference=="QS" and rule=="adjacent0" and arm in ("QS","QS+V","QS+M")')
    z=ext_data(d,'d','yield_extended','arm=="M"')
    ext_data(d,'d_mean','yield_means_extended')
    head(d,1,3.67,'a','Eight additional Tox21 assays')
    vmkey(d,114.1,3.67)
    seq=list(itertools.product(CT,AUX))
    yv=np.arange(16)+np.repeat([0,.67,1.68,2.35],[2,6,2,6])
    y=16.08;h=70.72
    ypos=lambda v:y+(v+.5)*h/18.35
    for i,(cell,e) in enumerate(seq):
        r=only(a,context=cell,endpoint=e,arm='QS+M',metric='AUROC')
        d.txt(9.4,ypos(yv[i]),EN[e]+('*' if r.single_class_folds else ''),8.12,bold=e in AUX[:2])
        d.txt(43.9,ypos(yv[i]),f'{r.positive} / {r.n:,}',8.11,'right')
        d.txt(51.1,ypos(yv[i]),int(r.positive_groups),8.13,'center')
    for j,cell in enumerate(CT):
        d.txt(3.32,ypos(yv[j*8:j*8+8].mean()),CNAME[cell],8.36,'center',rot=90,bold=True)
    for j,(x,lab) in enumerate([(9.4,'Assay'),(37.11,'Active / n'),(51.12,'Groups')]):
        d.txt(x,12.16,lab,8.19,'left' if j==0 else 'center',bold=True)
    d.line(1.2,ypos(8.68),55.,ypos(8.68),Q,.46)
    for k,metric in enumerate(['AUROC','AP']):
        ax=d.axis(59.11+58.08*k,y,53.27,h)
        for j,arm in enumerate(['QS+V','QS+M']):
            r=a[(a.arm==arm)&(a.metric==metric)].set_index(['context','endpoint']).loc[seq]
            co,mk,fill=ST[arm[-1]]
            xerr(ax,yv+(j-.5)*.394,r,'change',co,marker=mk,fill=fill,size=3.78,cap=1.24)
        abline(ax,0,True)
        for v in [1.835,8.68,11.515]:ax.axhline(v,c=GRID,lw=.48)
        ax.set(ylim=(17.85,-.5),yticks=[],xlim=(-.106,.205) if not k else (-.075,.299),
               xticks=[-.1,0,.1,.2] if not k else [0,.1,.2])
        ax.xaxis.set_major_formatter(fmt(1));unframe(ax,['left'])
        title(ax,['Change in AUROC','Change in average precision'][k],8.36,bold=True)
    head(d,1,97.19,'b','Mean gain over the ensemble')
    head(d,97.3,97.19,'c','Active ranked higher')
    for j,(x,w,lab) in enumerate([(26.51,30.99,'AUROC'),(64.63,31.35,'Average precision'),(126.53,43.64,'Adjacent pairs (%)')]):
        ax=d.axis(x,108.38,w,16.59)
        for i,g in enumerate(['pilot','no_pilot','all']):
            n=only(c,group=g,arm='QS').pairs
            if j==0:d.txt(24.17,108.38+(i+.5)*16.59/3,['In pilot (2)','Other six','All eight'][i],8.14,'right')
            if j==2:d.txt(124.32,108.38+(i+.5)*16.59/3,comma(n)+' pairs',8.13,'right')
            for k,arm in enumerate(['QS+V','QS+M','QS'][:2+(j==2)]):
                co,mk,fill=ST[arm[-1] if k<2 else arm]
                if j<2:
                    r=only(b,group=g,arm=arm,metric=['AUROC','AP'][j])
                    xerr(ax,i+(k-.5)*.34,r,'change',co,marker=mk,size=3.86,fill=fill,cap=1.28)
                else:
                    r=only(c,group=g,arm=arm)
                    xerr(ax,i+[0,.269,-.269][k],r,'fraction',co,100,marker=mk,size=3.66,fill=fill,cap=1.18)
        title(ax,lab,8.25)
        ax.set(ylim=(2.5,-.5),yticks=[])
        if j<2:
            ax.set(xlim=(-.033,[.125,.188][j]),xticks=[0,.05,.1] if not j else [0,.1])
            ax.xaxis.set_major_formatter(fmt());abline(ax,0,True)
        else:
            ax.set(xlim=(32,82),xticks=[40,50,60,70,80]);abline(ax,50,True)
        unframe(ax,['left'])
    d.key(147.2,97.19,'QS','Ensemble',8.09)
    head(d,1,135.09,'d','Actives exchanged after measuring RNA')
    for j,(col,lab) in enumerate([(M,'Gained'),(PEACH,'Lost')]):
        x=98.73+29.58*j
        d.rect(x,133.9,5.03,2.44,col);d.txt(x+6.37,135.09,lab,8.15)
    for j,cell in enumerate(CT):
        ax=d.axis(16.67+79.15*j,145.38,75.57,16.01)
        q=z[z.context==cell].set_index('endpoint').loc[AUX]
        x=np.arange(8)
        ax.bar(x,q.gained,width=.6,color=M)
        ax.bar(x,-q.lost,width=.6,color=PEACH)
        ax.axhline(0,c=INK,lw=.58)
        ax.set(ylim=(-3.5,5.56),yticks=[] if j else [-3,0,3,5],xticks=x,xticklabels=['p53','HSE','ATAD5','AR','AR-L','ER-L','Aro','PPARγ'],xlim=(-.57,7.57))
        if j:unframe(ax,['left'])
        else:axes_labels(ax,None,'Actives')
        title(ax,CNAME[cell],8.3)
        ax.axvline(1.5,c=GRID,lw=.6)
    d.save()


def fig27():
    d=Drawing('S27',169.53)
    a=xt('adjacent_cases_primary').query('reference=="QS" and rule=="adjacent0"').copy()
    with np.load(B/'study/cache_inputs/chemical.npz') as f:
        keys=pd.Index(f['ids'])
        ix=keys.get_indexer(a.active)
        jx=keys.get_indexer(a.inactive)
        assert keys.is_unique and min(ix.min(),jx.min())>=0
        v=f['morgan']
        assert v.shape==(11459,2048)
        a['shared_bits']=(v[ix]&v[jx]).sum(axis=1)
        a['union_bits']=(v[ix]|v[jx]).sum(axis=1)
        a['tanimoto']=a.shared_bits/a.union_bits
        assert (a.union_bits>0).all() and a.tanimoto.ge(.5).sum()==12
    d.data('a',a,'results/adjacent_cases_primary.tsv + study/cache_inputs/chemical.npz')
    b=ext_data(d,'b','pair_means_primary','reference=="QS"')
    c=ext_data(d,'c','pair_robustness_primary','context=="all" and reference=="QS+V"')
    z=ext_data(d,'d','pair_partitions')
    head(d,1,3.81,'a','Score gap and chemical similarity')
    head(d,79.24,3.81,'b','Ranking adjacent pairs')
    ax=d.axis(16.31,11.48,54.97,34.83)
    assert a.gap.le(.01).sum()==1053 and a.gap.min()>2.e-6
    ax.set_xscale('log')
    for mask,col,alpha in [(a.tanimoto.lt(.5),S,.32),(a.tanimoto.ge(.5),GOLD,.9)]:
        ax.scatter(a.gap[mask],a.tanimoto[mask],color=col,s=6.1,alpha=alpha,edgecolor='none')
    abline(ax,.01,True)
    abline(ax,.5)
    ax.text(1.8e-6,.915,'12 pairs at ≥0.5',fontsize=8.05,ha='left',va='center')
    ax.set(xlim=(1.e-6,.5),xticks=[1.e-6,1.e-4,.01,.1],xticklabels=['10⁻⁶','10⁻⁴','0.01','0.1'],
           ylim=(-.03,1.02),yticks=[0,.25,.50,.75,1])
    ax.minorticks_off()
    axes_labels(ax,'Absolute score gap','Tanimoto similarity')
    ax=d.axis(116.85,11.48,54.,34.83)
    for j,arm in enumerate(['QS','V','M','W','QS+V','QS+M','QS+W']):
        r=only(b,arm=arm,rule='adjacent0')
        co,mk,fill=ST[arm.split('+')[-1]]
        xerr(ax,j,r,'fraction',co,100,marker=mk,fill=fill,size=4.33,cap=1.42)
    abline(ax,50,True)
    for s in [.5,3.5]:ax.axhline(s,c=GRID,lw=.56)
    ax.set(xlim=(42,80),xticks=[45,50,60,70,80],ylim=(6.5,-.5),yticks=range(7),
           yticklabels=['Ensemble','Predicted','Measured','Broad panel','+ Predicted','+ Measured','+ Broad panel'])
    ax.tick_params(axis='y',length=0,pad=3.25)
    unframe(ax,['left'])
    d.txt(80.82,21.38,'RNA only',8.08,'center',rot=90,bold=True)
    d.txt(80.82,38.91,'Combined',8.08,'center',rot=90,bold=True)
    axes_labels(ax,'Correct rankings (%)')
    head(d,1,64.09,'c','Measured minus predicted after adding RNA to the ensemble')
    for j,(lab,col,mk) in enumerate([('Both members',M,'o'),('Distinct groups',V,'D')]):
        d.key(108.82+j*32.57,64.09,(col,mk,not j),lab,8.09,whisker=True)
    ax=d.axis(54.43,71.9,63.54,29.79)
    rows=[('adjacent0','all','Adjacent'),('adjacent1','all','Shifted by one'),('adjacent0','gap001','Adjacent, gap ≤0.01'),
          ('adjacent0','between','Adjacent, groups differ'),('gap001','all','All gaps ≤0.01'),('gap001','between','Gap ≤0.01, groups differ')]
    d.txt(50.22,68.89,'Pairs',8.12,'right',bold=True)
    d.txt(145.64,68.89,'Omit one group',8.12,'center',bold=True)
    bx=d.axis(123.95,71.9,46.64,29.79)
    for j,(rule,subset,lab) in enumerate(rows):
        r=only(c,rule=rule,subset=subset)
        assert r.contrast_B==5000
        d.txt(1.94,71.9+(j+.5)*29.79/6,lab,8.12)
        d.txt(50.22,71.9+(j+.5)*29.79/6,comma(r.pairs),8.13,'right')
        z1=only(b,rule=rule,arm='QS+M') if subset=='all' else None
        if z1 is not None:
            xerr(ax,j-.195,z1,'difference',M,100,size=4.06,cap=1.32)
        xerr(ax,j+(.195 if z1 is not None else 0),r,'contrast',V,100,marker='D',fill=False,size=3.86,cap=1.21)
        interval(bx,r.contrast*100,j,r.min_after_exclusion*100,r.max_after_exclusion*100,S,'s',False,3.77,cap=1.21)
    for k,q in enumerate([ax,bx]):
        q.set(xlim=(-.61,21.46) if not k else (7,16.2),xticks=[0,5,10,15,20] if not k else [8,10,12,14,16],
              yticks=[],ylim=(5.5,-.5))
        unframe(q,['left'])
        if not k:abline(q,0,True)
    d.txt(112.5,110.33,'Change in correct rankings (percentage points)',8.44,'center')
    head(d,1,117.75,'d','Re-forming pairs across partitions')
    d.key(86.22,117.75,(S,'o',True),'All',8.19)
    d.key(102.08,117.75,(PEACH,'D',False),'Largest group omitted',8.18)
    for j,rule in enumerate(['adjacent0','adjacent1','gap001']):
        ax=d.axis(19.48+51.98*j,128.24,46.37,28.65)
        for i,split in enumerate(['primary','r1','r2','r3','fp']):
            for k in [0,1]:
                q=z[(z.split==split)&(z.omit_large==bool(k))&(z.rule==rule)]
                assert len(q)==12
                xx=i+.274*(k-.5)
                v=q.M_minus_V.values*100
                co=[S,PEACH][k]
                ax.scatter(xx+np.linspace(-.063,.063,len(v)),v,c=co,lw=0,s=7.,alpha=.39)
                ax.plot(xx,v.mean(),marker=['o','D'][k],ls='none',mfc=WHITE if k else co,mec=co,ms=4.14,mew=.81,zorder=5)
        abline(ax)
        ax.set(xlim=(-.5,4.5),ylim=(-11.,37.2),xticks=range(5),xticklabels=['Base','R1','R2','R3','FP'],
               yticks=[] if j else [-10,0,10,20,30])
        if j:unframe(ax,['left'])
        else:axes_labels(ax,None,'Difference (points)')
        title(ax,['Adjacent','Shifted by one','All gaps ≤0.01'][j],8.35)
    d.txt(95.08,165.48,'Test partition',8.43,'center')
    d.save()


def fig28():
    d=Drawing('S28',168.73)
    a=ext_data(d,'a','culture_effects','metric=="AUROC" and reference=="QS" and arm in ("QS+M_same","QS+M_separate","QS+M_triplicate","QS+High_disjoint","QS+M_disjoint","QS+NoHigh_disjoint","QS+High_triplicate","QS+NoHigh_triplicate")')
    b=ext_data(d,'b','plate_shuffles_mean')
    ext_data(d,'b_summary','plate_shuffles','context=="all"')
    c=ext_data(d,'c','plate_means','reference=="QS"')
    z=ext_data(d,'d','culture_screen','context=="all" and reference=="QS" and arm in ("QS+V","QS+M_triplicate","QS+M_disjoint","QS+M_12_3","QS+M_13_2","QS+M_23_1")')
    head(d,1,3.93,'a','Fitting and testing on different cultures')
    d.key(105.81,3.93,(M,'o',True),'Mean and 95% CI',8.09,whisker=True)
    d.key(146.51,3.93,(Q,'o',True),'One task',8.09)
    for j,(s,labels,arms) in enumerate([
        ('One culture in each set',['Shared','Separate'],['M_same','M_separate']),
        ('Three to three',['1 + 10','100','All'],['NoHigh_triplicate','High_triplicate','M_triplicate']),
        ('Two to one, separate',['1 + 10','100','All'],['NoHigh_disjoint','High_disjoint','M_disjoint'])]):
        ax=d.axis(17.42+[0,47.71,102.4][j],15.63,[41.22,50.78,50.78][j],30.46)
        x=np.arange(len(arms))
        t=a.pivot(index=['context','endpoint'],columns='arm',values='change')[['QS+'+v for v in arms]]
        u=t.loc['all','mean'].values
        # 'mean' includes two setting averages as well as the overall mean.
        tasks = t.loc[t.index.get_level_values('endpoint') != 'mean']
        assert len(tasks) == 12 and tasks.groupby(level='context').size().eq(6).all()
        for v in tasks.values:
            if not j:ax.plot(x,v,lw=.47,marker='o',ms=2.47,mew=0,c=Q,alpha=.52)
            else:ax.scatter(x,v,s=8.6,c=Q,lw=0,alpha=.65)
        info=a[a.context=='all'].set_index('arm').loc[['QS+'+v for v in arms]]
        interval(ax,x,u,info.change_lo,info.change_hi,M,'o',size=5.12,cap=2.1,lw=.99)
        if not j:ax.plot(x,u,lw=1,c=M)
        abline(ax)
        assert t.max(axis=None)<.075 and t.min(axis=None)>-.024
        ax.set(ylim=(-.024,.075),xlim=(-.37,len(arms)-.63),xticks=x,xticklabels=labels,yticks=[] if j else [-.02,0,.02,.04,.06])
        ax.yaxis.set_major_formatter(fmt())
        if j:unframe(ax,['left'])
        else:axes_labels(ax,None,'Change in AUROC')
        title(ax,s,8.32)
        axes_labels(ax,'Plate' if not j else 'Concentration (approx. µM)')
    head(d,1,64.78,'b','Reassigning the RNA score')
    for j,(lab,co) in enumerate([('Within plate group',V),('Within fold',PEACH)]):
        x=64.85+42.28*j
        d.rect(x,63.37,5.21,2.5,soft(co,.5),stroke(co),.46)
        d.txt(x+6.75,64.78,lab,8.15)
    d.key(138.94,64.78,(K,'D',True),'Observed',8.09)
    for j,(tag,lab) in enumerate([('one_same','One, shared'),('one_distinct','One, separate'),
                             ('three','Three to three'),('two_to_one','Two to one')]):
        ax=d.axis(17.29+39.62*j,76.36,33.68,23.45)
        t=b[b.design==tag]
        for k,case in enumerate(['same plate','other plate allowed']):
            v=t[(t.condition==case)&(t.shuffle!=0)].gain.values
            assert len(v)==1000
            q=ax.violinplot([v],positions=[k],widths=.68,showextrema=False)
            co=[V,PEACH][k]
            q['bodies'][0].set(facecolor=co,edgecolor=stroke(co),lw=.57,alpha=.54)
            box(ax,v,k,co,width=.165,alpha=.77)
        obs=t[t.shuffle==0].gain
        assert len(obs)==2 and obs.nunique()==1
        ax.plot(2,obs.iloc[0],ls='none',c=K,mfc=K,mec=K,ms=4.9,marker='D')
        abline(ax)
        ax.set(ylim=(-.046,.031),yticks=[] if j else [-.04,-.02,0,.02],xlim=(-.57,2.53),xticks=[])
        ax.yaxis.set_major_formatter(fmt())
        if j:unframe(ax)
        else:axes_labels(ax,None,'AUROC gain');unframe(ax,['bottom'])
        title(ax,lab,8.28)
    head(d,1,108.27,'c','Matched active–inactive pairs')
    head(d,84.53,108.27,'d','Screening on complete triplicates')
    for i,t in enumerate(['Test fold','Fold and plates']):
        smallkey(d,23.58+24.32*i,116.68,K,t,['o','s'][i],ls=None,fill=i==0,sz=8.08)
    ax=d.axis(17.33,123.46,61.62,29.11)
    for j,arm in enumerate(['QS+V','QS+M','QS+W']):
        for k,tag in enumerate(['fold','fold and plates']):
            r=only(c,arm=arm,matched_on=tag)
            yerr(ax,j+(k-.5)*.306,r,'change',[V,M,W][j],marker=['o','s'][k],fill=k==0,size=4.33,cap=1.47)
    ax.set(xticks=range(3),xticklabels=['Predicted','Measured','Broad'],xlim=(-.46,2.46),
           yticks=[0,.02,.04,.06],ylim=(-.015,.067))
    ax.yaxis.set_major_formatter(fmt())
    axes_labels(ax,'Added to ensemble','Change in AUROC')
    abline(ax)
    ax=d.axis(116.4,119.8,53.6,32.77)
    for i,arm in enumerate(['V','M_triplicate','M_disjoint','M_23_1','M_13_2','M_12_3']):
        r=only(z,arm='QS+'+arm)
        xerr(ax,i,r,'gain',V if not i else M,marker='D' if not i else 'o',size=4.36,fill=i in [1,2],cap=1.41)
    ax.set(ylim=(5.5,-.5),yticks=range(6),yticklabels=['Predicted','Three to three','Two to one','Test 1','Test 2','Test 3'],
           xticks=[-2,0,2,4,6],xlim=(-2.48,6.08))
    ax.axhline(2.5,c=GRID,lw=.58)
    abline(ax,0,True)
    unframe(ax,['left']);ax.tick_params(axis='y',length=0,pad=3.06)
    axes_labels(ax,'Extra actives per 100 tests')
    d.save()


def fig29():
    d=Drawing('S29',168.13)
    a=ext_data(d,'a','allocation')
    b=ext_data(d,'b','exposure_budget')
    u=a[a.context=='all']
    v=b[b.context=='all']
    policies=['near protected','near open','wide protected','wide open']
    head(d,1,3.83,'a','Candidates in structural rank order')
    d.txt(148.9,4.16,'Actives in 1,114 tests',8.14,'center',bold=True)
    for j,(col,tag) in enumerate([(S,'Keep'),(M,'Rerank'),(GRID,'Set aside')]):
        x=42.36+23.85*j
        d.rect(x,8.42,5.35,2.57,col)
        d.txt(x+6.62,9.73,tag,8.12)
    for j,t in enumerate(['Three levels','High only']):
        d.txt(136.42+j*24.32,10.05,t,8.18,'center')
    for j,policy in enumerate(policies):
        r=only(u,policy=policy,levels='three')
        n=only(u,policy=policy,levels='high')
        y=16.75+6.38*j
        d.txt(2.51,y,policy.replace(' ',', ').capitalize(),8.15)
        start=0 if j%2 else 542
        stop=start+n.profiled
        assert r.profiled==n.profiled and stop in (1656,3342)
        for col,l,h in [(S,0,start),(M,start,stop),(GRID,stop,3342)]:
            if l==h:continue
            x=32.65+88.66*l/3342
            w=88.66*(h-l)/3342
            d.rect(x,y-2.39,w,4.76,col)
            d.txt(x+w/2,y,comma(h-l),8.06,'center',texton(col))
        for k,cnt in enumerate([r,n]):
            if cnt.conditions==3342:
                d.rect(126.75+24.32*k,y-2.39,19.34,4.78,soft(PEACH,.21),stroke(PEACH),.58)
            d.txt(136.42+k*24.32,y,cnt.hits,8.39,'center',bold=cnt.conditions==3342)
    d.txt(149.33,41.14,'Equal conditions (3,342)',8.17,'center',stroke(PEACH))
    d.txt(32.65,41.14,'Highest score',8.05)
    d.txt(121.31,41.14,'Rank 3K',8.05,'right')
    head(d,1,49.09,'b','Concentration and coverage')
    head(d,90.65,49.09,'c','Changing one decision at a time')
    for j,(lab,col) in enumerate([('Near, protected',M),('Wide, open',PEACH)]):
        d.key(21.37+j*34.61,55.77,(col,['o','^'][j],True),lab,8.13,whisker=True)
    for j,(lab,col) in enumerate([('Three levels',M),('High only',PEACH)]):
        d.key(108.61+j*31.16,55.77,(col,['o','^'][j],True),lab,8.13,whisker=True)
    ax=d.axis(18.21,64.14,64.22,27.9)
    for j,tag in enumerate(['near','wider']):
        r=v.set_index('strategy').loc[[p+'_'+tag for p in ['low','mid','high','two','three']]]
        for k in range(5):
            yerr(ax,k+.27*(j-.5),r.iloc[k],'gain',[M,PEACH][j],marker=['o','^'][j],size=4.4)
    abline(ax)
    ax.set(ylim=(-2.6,10.99),yticks=[0,3,6,9],xlim=(-.59,4.59),xticks=range(5),xticklabels=['1','10','100','1 + 10','All'])
    axes_labels(ax,'Concentration (approx. µM)','Extra actives per 100')
    ax=d.axis(123.74,64.14,46.18,27.9)
    for j,(co,tag) in enumerate([(M,'three'),(PEACH,'high')]):
        for k,(key,rule) in enumerate([('vs_near',2),('vs_near',3),('vs_protected',1),('vs_protected',3)]):
            r=only(u,levels=tag,policy=policies[rule])
            xerr(ax,k+.318*(j-.5),r,key,co,marker=['o','^'][j],size=4.06)
    ax.set(yticks=range(4),yticklabels=['Protected','Open','Near','Wide'],ylim=(3.5,-.5),xlim=(-.67,5.27),xticks=[0,1,2,3,4,5])
    ax.axhline(1.5,c=GRID,lw=.6)
    abline(ax,0,True);unframe(ax,['left']);ax.tick_params(axis='y',length=0,pad=3.12)
    d.txt(92.43,71.14,'Widen',8.19,bold=True)
    d.txt(92.43,85.16,'Open',8.19,bold=True)
    axes_labels(ax,'Extra actives per 100')
    head(d,1,110.46,'d','Same number of concentration conditions')
    d.key(107.2,110.46,'H','HepaRG',8.15,whisker=True)
    d.key(141.59,110.46,'F','MCF-7',8.15,whisker=True)
    ax=d.axis(26.12,122.81,140.74,32.09)
    for j,cell in enumerate(CT):
        r=b[(b.context==cell)&(b.strategy=='high_wider')].set_index('endpoint').loc[EP]
        co,mk,fill=ST[['H','F'][j]]
        xerr(ax,np.arange(6)+(j-.5)*.376,r,'vs_three_near',co,marker=mk,fill=fill,cap=1.46,size=4.26)
    r=only(v,strategy='high_wider')
    xerr(ax,6.39,r,'vs_three_near',S,marker='D',size=5.32,lw=.95,cap=1.98)
    ax.axhline(5.76,c=GRID,lw=.54)
    abline(ax,0,True)
    ax.set(yticks=[*range(6),6.39],yticklabels=[EN[e] for e in EP]+['Mean'],ylim=(6.94,-.52),xlim=(-17.15,28.29),xticks=[-15,-10,-5,0,5,10,15,20,25])
    unframe(ax,['left']);ax.tick_params(axis='y',length=0,pad=4)
    ax.text(-1.,-.99,'More with three levels near cutoff',ha='right',fontsize=8.19,va='center')
    ax.text(1.,-.99,'More with high level across wider set',ha='left',fontsize=8.19,va='center')
    axes_labels(ax,'Difference in actives per 100 tests')
    d.save()


def fig30():
    d=Drawing('S30',162.68)
    u=ext_data(d,'a','predicted_summary_effects','context=="all" and reference=="QS"')
    z=ext_data(d,'b','summary_effects','context=="all" and reference=="QS+Sim+Magnitude"')
    c=ext_data(d,'c','summary_plate_effects','scope=="pooled" and reference=="QS+Sim+Magnitude"')
    head(d,1,3.94,'a','Information added to the structural ensemble')
    vmkey(d,110.19,3.94)
    features=[('Magnitude','Magnitude'),('Sim','Similarity'),('Sim+Magnitude','Both summaries'),
              ('M','Mean gene ranks'),('ConcatM','Separate ranks'),('Sim+Magnitude+M','Both + mean ranks'),
              ('Sim+Magnitude+ConcatM','Both + separate ranks')]
    params=[('AUROC','AUROC',(-.013,.056),[0,.02,.04]),('AP','Average precision',(-.018,.122),[0,.05,.1]),
            ('Adjacent %','Adjacent pairs (pp)',(-10.9,23.48),[-10,0,10,20]),('Per 100 tests','Actives per 100',(-3.15,7.29),[-2,0,2,4,6])]
    y=17.37;h=46.39
    for j,(metric,lab,limits,marks) in enumerate(params):
        ax=d.axis(34.76+35.25*j,y,31.41,h)
        for k,(rule,name) in enumerate(features):
            if not j:d.txt(32.84,y+(k+.5)*h/7,name,8.17,'right')
            for i,pred in enumerate([True,False]):
                arm='QS+'+('V' if rule=='M' else '+'.join('V'+f for f in rule.split('+'))) if pred else 'QS+'+rule
                r=only(u,metric=metric,arm=arm)
                co,mk,fill=ST['V' if pred else 'M']
                xerr(ax,k+(i-.5)*.331,r,'change',co,marker=mk,fill=fill,size=4.18,cap=1.29)
        ax.set(yticks=[],ylim=(6.5,-.5),xlim=limits,xticks=marks)
        if j<=1:ax.xaxis.set_major_formatter(fmt())
        for k in [2.5,4.5]:ax.axhline(k,c=GRID,lw=.5)
        title(ax,lab,8.18,bold=True)
        unframe(ax,['left']);abline(ax,0,True)
    d.txt(103.33,71.58,'Mean gain over the ensemble',8.5,'center')
    head(d,1,79.51,'b','Measured gene ranks added after both summaries')
    pars=[((-.002,.014),[0,.01]),((-.005,.037),[0,.015,.03]),((-3.28,6.9),[-2,0,2,4,6]),((-1.09,2.62),[-1,0,1,2])]
    for j,(metric,lab,_,_) in enumerate(params):
        ax=d.axis(34.76+35.25*j,90.,31.41,12.32)
        for k,(arm,t) in enumerate([('M','Mean ranks'),('ConcatM','Separate ranks')]):
            r=only(z,metric=metric,arm='QS+Sim+Magnitude+'+arm)
            xerr(ax,k,r,'change',M,marker=['o','s'][k],size=4.48,cap=1.48)
            if not j:d.txt(32.84,90.+(k+.5)*12.32/2,t,8.15,'right')
        lim,ticks=pars[j]
        ax.set(yticks=[],ylim=(1.5,-.5),xlim=lim,xticks=ticks)
        if j<=1:ax.xaxis.set_major_formatter(fmt(2+j))
        title(ax,lab,8.18,bold=True)
        unframe(ax,['left']);abline(ax,0,True)
    d.txt(103.33,110.5,'Incremental gain',8.51,'center')
    head(d,1,118.33,'c','Holding out the entire plate group')
    d.key(82.02,118.33,(M,'o',True),'Shared',8.13,whisker=True)
    d.key(108.63,118.33,(M,'o',False),'Held out',8.13,whisker=True)
    d.key(137.65,118.33,(Q,'o',True),'One task',8.13)
    for j,metric in enumerate(['AUROC','AP']):
        ax=d.axis(17.36+81.53*j,128.73,69.62,23.77)
        t=c[(c.metric==metric)&((c.endpoint!='mean')|(c.context=='all'))]
        for i,(co,lab) in enumerate([(M,'shared'),(M,'held')]):
            v=t[t.context!='all'][lab].values
            ax.scatter(np.arange(1,13)+(i-.5)*.36,v,fc=WHITE if i else Q,ec=DIM,lw=.43,s=13,zorder=3)
            r=only(t,context='all')
            yerr(ax,14+(i-.5)*.52,r,lab,co,fill=not i,size=4.26,cap=1.39)
        for k,(x,y0) in enumerate(t[t.context!='all'][['shared','held']].values):
            ax.plot([k+.82,k+1.18],[x,y0],lw=.68,c=Q,zorder=1.4)
        ax.axvline(12.85,c=GRID,lw=.57)
        abline(ax)
        ax.set(ylim=(-.021,.028) if not j else (-.029,.089),xlim=(.41,14.85),xticks=[3.5,9.5,14],
               xticklabels=['HepaRG','MCF-7','Mean'],yticks=[-.02,0,.02] if not j else [-.02,0,.02,.04,.06,.08])
        ax.yaxis.set_major_formatter(fmt())
        ax.axvline(6.5,c=GRID,lw=.57)
        title(ax,['Additional AUROC','Additional average precision'][j],8.34)
    d.save()


def fig31():
    d=Drawing('S31',181.41)
    a=ext_data(d,'a','ahr_trace')
    b=ext_data(d,'b','ahr_matched','subset=="eight" and metric=="AP" and key in ("L1","L2","L3","L4","L5","L6","L7","L8")')
    z=ext_data(d,'c','ahr_dose_contrasts')
    head(d,1,3.66,'a','Mean $CYP1A1$ response')
    head(d,112.56,3.66,'b','AhR ranking')
    for j,t in enumerate(['Inactive (489)','Active (93)']):
        smallkey(d,22.34+42.22*j,10.69,[Q,M][j],t,['s','o'][j],ls=['--','-'][j])
    for j,t in enumerate(['HepaRG','MCF-7']):
        smallkey(d,123.17+27.4*j,10.69,[H,F][j],t,['o','s'][j],ls=['-','--'][j])
    right=d.axis(125.17,21.66,45.61,29.42)
    for j,cell in enumerate(CT):
        ax=d.axis(13.69+51.13*j,21.66,46.36,29.42)
        for k in range(2):
            t=a[(a.context==cell)&(a.y==k)].sort_values('level')
            assert len(t)==8
            band(ax,t.median_uM,*triline(t,'mean'),[Q,M][k],['s','o'][k],ls=['--','-'][k],ms=3.67,lw=.93)
        abline(ax)
        ax.set_xscale('log')
        ax.set(xlim=(.022,156.),xticks=[.03,.1,1,10,100],xticklabels=['0.03','0.1','1','10','100'],ylim=(-.39,6.17),yticks=[] if j else [0,2,4,6])
        ax.minorticks_off()
        if j:unframe(ax,['left'])
        else:axes_labels(ax,None,'Log₂ change')
        title(ax,CNAME[cell],8.29)
        band(right,t.median_uM,*triline(b.sort_values('key'),cell),[H,F][j],['o','s'][j],ls=['-','--'][j],ms=3.52,lw=.98)
    abline(right,93/582)
    right.set_xscale('log')
    right.set(xlim=(.022,156.),xticks=[.03,.1,1,10,100],xticklabels=['0.03','0.1','1','10','100'],ylim=(.032,.838),yticks=[.2,.4,.6,.8])
    right.minorticks_off();title(right,'Average precision',8.32)
    d.txt(91.68,59.66,'Median concentration (µM)',8.51,'center')
    head(d,1,67.45,'c','Change in AUROC from level 6 to level 8')
    d.key(105.96,67.45,'H','HepaRG',8.17,whisker=True)
    d.key(137.71,67.45,'F','MCF-7',8.17,whisker=True)
    tests=[('Eight levels','log_diff','Eight levels'),('All matched','log_diff','Three levels'),
           ('Dose and structure','log_diff','Aligned doses and structure'),('Common top dose','log_diff','Both at 100 µM'),
           ('Concordant','log_diff','NCATS agreement'),('Omit largest','log_diff','Omit largest group'),
           ('All matched','cpm_diff','Library size scaling'),('All matched','adjusted_diff','Well position correction'),
           ('All matched','log','Without vehicle subtraction'),('All matched','rep1','Culture 1'),('All matched','rep2','Culture 2'),
           ('All matched','rep3','Culture 3'),('All matched','targets','Four-gene mean')]
    d.txt(61.84,75.58,'Active / n',8.14,'right',bold=True)
    y,h=79.86,57.47
    for k,(x,w) in enumerate([(66.38,47.15),(122.81,47.11)]):
        ax=d.axis(x,y,w,h)
        for i,(p,method,name) in enumerate(tests):
            if k:
                r=only(z,population=p,method=method,context='H_minus_F')
                xerr(ax,i,r,'high_vs_mid',S,marker='D',size=4.05,cap=1.19)
            else:
                for j,cell in enumerate(CT):
                    r=only(z,population=p,method=method,context=cell)
                    co,mk,fill=ST[['H','F'][j]]
                    xerr(ax,i+(j-.5)*.355,r,'high_vs_mid',co,marker=mk,size=3.57,cap=1.11,fill=fill)
                d.txt(2.91,y+(i+.5)*h/13,name,8.14,bold=i==0)
                d.txt(61.84,y+(i+.5)*h/13,f'{r.positive} / {r.n}',8.1,'right')
        abline(ax,0,True)
        for s in [5.5,8.5,11.5]:ax.axhline(s,c=GRID,lw=.54)
        ax.set(ylim=(12.5,-.5),yticks=[],xlim=(-.18,.198) if not k else (-.02,.299),
               xticks=[-.1,0,.1] if not k else [0,.1,.2,.3])
        ax.xaxis.set_major_formatter(fmt(1))
        unframe(ax,['left']);title(ax,['Within each setting','HepaRG minus MCF-7'][k],8.36,bold=True)
    head(d,1,149.02,'d','Additional chemicals from each exposure study')
    for j,cell in enumerate(CT):
        ax=d.axis(29.53+74.67*j,159.06,66.31,9.06)
        for k,method in enumerate(['log_diff','targets']):
            r=only(z,population='Additional '+cell,context=cell,method=method)
            co,mk,fill=ST[['H','F'][j]]
            xerr(ax,k,r,'high_vs_mid',co,marker=mk,size=4.36,cap=1.4,fill=fill)
        title(ax,CNAME[cell]+f' ({r.positive} / {r.n})',8.3)
        abline(ax,0,True)
        ax.set(yticks=[] if j else [0,1],ylim=(1.53,-.53),xlim=(-.159,.274),xticks=[-.1,0,.1,.2])
        if not j:ax.set_yticklabels(['$CYP1A1$','Four-gene mean'])
        unframe(ax,['left']);ax.tick_params(axis='y',length=0,pad=3.14)
        ax.xaxis.set_major_formatter(fmt(1))
    d.txt(100.32,176.81,'Change in AUROC from level 6 to level 8',8.45,'center')
    d.save()


def fig26():
    d=Drawing('S26',185.08)
    a=ext_data(d,'a','label_change','endpoint!="mean"')
    b=ext_data(d,'b','metrics_broad','scope=="pooled" and metric=="AUROC" and reference=="QS" and arm in ("QS+V","QS+M")')
    c=ext_data(d,'c','label_budget','context=="all"')
    u=ext_data(d,'d','pair_means_broad','reference=="QS" and rule in ("adjacent0","adjacent1","gap001") and arm in ("QS","QS+V","QS+M")')
    v=pd.concat([xt('sharing_summary_'+s).query('context=="all"').assign(scenario=s) for s in ['primary','broad','full']])
    d.data('e',v,'results/sharing_summary_{primary,broad,full}.tsv')
    head(d,1,3.57,'a','Available labels')
    head(d,73.45,3.57,'b','Gain after expanding structural training')
    ax=d.axis(16.34,17.08,49.55,43.28)
    for j,cell in enumerate(CT):
        mat=a[a.context==cell].set_index('endpoint').loc[EP]
        x=np.arange(6)+(j-.5)*.361
        ax.barh(x,mat.labelled_n,color='#DFE4E8',height=.326)
        ax.barh(x,mat.matched_n,color=[H,F][j],height=.326)
    ax.set(ylim=(5.56,-.56),xlim=(0,6625),xticks=[0,2000,4000,6000],xticklabels=['0','2,000','4,000','6,000'],yticks=range(6),yticklabels=[EN[e] for e in EP])
    ax.tick_params(axis='y',length=0,pad=2.88)
    axes_labels(ax,'Labelled chemicals')
    for j,(col,name) in enumerate([(H,'HepaRG'),(F,'MCF-7'),('#DFE4E8','More labels')]):
        x=[2.12,25.52,45.57][j]
        d.rect(x,9.89,4.44,2.34,col)
        d.txt(x+5.62,11.02,name,8.01)
    for j,cell in enumerate(CT):
        ax=d.axis(76.68+49.61*j,17.08,44.29,43.28)
        for k,arm in enumerate(['QS+V','QS+M']):
            r=b[(b.context==cell)&(b.arm==arm)].set_index('endpoint').loc[EP]
            co,mk,fill=ST[arm[-1]]
            xerr(ax,np.arange(6)+(k-.5)*.329,r,'change',co,marker=mk,size=4.09,fill=fill,cap=1.31)
        ax.set(ylim=(5.56,-.56),xlim=(-.049,.0785),xticks=[-.04,0,.04],yticks=[])
        abline(ax,0,True);unframe(ax,['left'])
        ax.xaxis.set_major_formatter(fmt())
        title(ax,CNAME[cell],8.38)
        axes_labels(ax,'Change in AUROC')
    vmkey(d,80.36,73.97,t1='Predicted RNA',t2='Measured RNA',gap=43.11)
    head(d,1,82.03,'c','Using additional activity labels and measured profiles')
    contrasts=[('expanded','paired','Expand training labels'),
       ('full','expanded','Expand calibration too'),('full','paired+M','Full vs paired + RNA'),
       ('paired+M','paired','RNA, paired'),('expanded+M','expanded','RNA, expanded'),('full+M','full','RNA, full'),
       ('full+W','full+M','Broad vs 969, full')]
    for j,(metric,lab,lim,ticks) in enumerate([
        ('AUROC','AUROC',(-.006,.052),[0,.02,.04]),
        ('AP','Average precision',(-.03,.095),[0,.04,.08]),
        ('Per 100 tests','Actives per 100',(-2.24,9.87),[0,3,6,9])]):
        ax=d.axis(37.59+46.27*j,92.64,40.95,32.51)
        for i,(arm,ref,name) in enumerate(contrasts):
            r=only(c,arm=arm,reference=ref,metric=metric)
            co,mk,fill=ST['QS' if i<3 else 'M' if i<6 else 'W']
            xerr(ax,i,r,'change',co,marker=mk,size=4.11,fill=fill,cap=1.19)
        for x in [2.5,5.5]:ax.axhline(x,c=GRID,lw=.45)
        ax.set(xlim=lim,xticks=ticks,ylim=(6.5,-.5),yticks=[] if j else range(7))
        if not j:ax.set_yticklabels([r[-1] for r in contrasts])
        if j!=2:ax.xaxis.set_major_formatter(fmt())
        title(ax,'Change in '+lab.lower() if j==1 else ['Change in AUROC','','Extra actives per 100'][j],8.2)
        abline(ax,0,True);unframe(ax,['left']);ax.tick_params(axis='y',length=0,pad=2.8)
    head(d,1,136.82,'d','Ranking with expanded training')
    head(d,89.53,136.82,'e','Relative cost at equal yield')
    ax=d.axis(26.98,151.06,55.7,20.1)
    for j,lab in enumerate(['QS','QS+V','QS+M']):
        co,mk,fill=ST[lab.split('+')[-1]]
        r=u[u.arm==lab].set_index('rule').loc[['adjacent0','adjacent1','gap001']]
        xerr(ax,np.arange(3)+.265*(j-1),r,'fraction',co,100,marker=mk,fill=fill,size=3.85,cap=1.24)
        d.key([5.83,34.19,57.19][j],143.93,(co,mk,fill),['Ensemble','+ Pred.','+ Meas.'][j],8.11)
    ax.set(ylim=(2.5,-.5),yticks=range(3),yticklabels=['Adjacent','Shifted','Gap ≤0.01'],xlim=(36,74),xticks=[40,50,60,70])
    abline(ax,50,True);unframe(ax,['left']);ax.tick_params(axis='y',length=0,pad=2.97)
    axes_labels(ax,'Correct rankings (%)')
    ax=d.axis(111.41,151.06,58.21,20.1)
    for j,m in enumerate(['primary','broad','full']):
        for k,mode in enumerate(['separate','shared']):
            r=only(v,scenario=m,accounting=mode)
            xerr(ax,j+(k-.5)*.362,r,'first_grid_match',[M,S][k],marker=['o','s'][k],size=4.02,cap=1.43)
    for k,lab in enumerate(['Separate','Shared']):
        d.key(112.34+31.55*k,143.93,([M,S][k],['o','s'][k],True),lab,8.08,whisker=True)
    ax.set(ylim=(2.5,-.5),yticks=range(3),yticklabels=['Paired','Expanded','Full'],xticks=[0,.05,.1,.15,.2],xlim=(0,.211))
    ax.xaxis.set_major_formatter(fmt())
    unframe(ax,['left']);ax.tick_params(axis='y',length=0,pad=3.)
    axes_labels(ax,'Profile cost / assay cost')
    d.save()


def fig32():
    d=Drawing('S32',180.5)
    a=ext_data(d,'a','endpoint_sensitivity','design=="full" and subset in ("ARE","MMP","LDH","Ames","ERa","AhR") and reference=="QS" and arm in ("QS+M","QS+W") and metric in ("AUROC","AP")')
    b=ext_data(d,'b','active_summary','design=="full" and subset in ("ARE","MMP","LDH","Ames","ERa","AhR")')
    c=ext_data(d,'c','endpoint_sensitivity','design=="full" and subset in ("All","ARE and MMP","Other four") and reference=="QS" and arm in ("QS+M","QS+W")')
    head(d,1.1,3.58,'a','Assay discrimination with all labels')
    head(d,91.5,3.58,'b','Active calls with 969 measured genes')
    d.key(16.1,10.32,'M','969 genes',8.1)
    d.key(45.52,10.32,'W','18,917 genes',8.1)
    ax=d.axis(14.66,16.52,71.03,54.76)
    q=a.pivot_table(index='subset',columns=['arm','metric'],values='change')
    offsets={'Ames':(-.012,-.040),'ERa':(-.020,.022),'AhR':(-.014,.054),
              'LDH':(.024,.011),'MMP':(.041,.072),'ARE':(.040,.166)}
    abline(ax);abline(ax,vert=True)
    for endpoint,t in q.iterrows():
        pts=np.array([[t['QS+'+k,'AUROC'],t['QS+'+k,'AP']] for k in ['M','W']])
        ax.plot(*pts.T,color='#8192AB',linewidth=.91,zorder=1)
        for j,k in enumerate(['M','W']):
            co,mk,_=ST[k]
            ax.plot(*pts[j],marker=mk,color=co,ls='none',ms=4.8,mew=.4,mec=stroke(co),zorder=3)
        tx,ty=offsets[endpoint]
        ann(ax,EN[endpoint],*pts[0],tx,ty,ha='center',sz=8.1)
    ax.set(xlim=(-.028,.078),xticks=[-.02,0,.02,.04,.06],ylim=(-.053,.200),yticks=[-.05,0,.05,.10,.15,.20])
    ax.xaxis.set_major_formatter(fmt(2));ax.yaxis.set_major_formatter(fmt(2))
    axes_labels(ax,'Change in AUROC','Change in average precision')
    seq=['ARE','MMP','LDH','AhR','ERa','Ames']
    for j,(co,label) in enumerate([(PEACH,'Displaced'),(M,'Gained')]):
        x=99.82+30.89*j
        d.rect(x,9.22,4.22,2.27,co)
        d.txt(x+5.48,10.35,label,8.1)
    d.txt(168.5,10.35,'Net',8.22,'center',bold=True)
    bx=d.axis(104.28,16.52,57.61,54.76)
    z=b.set_index('subset').loc[seq]
    for j,k in enumerate(seq):
        pair=z.loc[k]
        yy=16.52+(j+.5)*54.76/6
        bx.barh(j,-pair.lost,color=soft(PEACH,.81),height=.55)
        bx.barh(j,pair.gained,color=soft(M,.82),height=.55)
        bx.text(-pair.lost-1.1,j,str(int(pair.lost)),ha='right',va='center',fontsize=8.07)
        bx.text(pair.gained+1.1,j,str(int(pair.gained)),ha='left',va='center',fontsize=8.07)
        d.txt(168.5,yy,f'{int(pair.net):+d}',8.31,'center',bold=True)
    assert z.gained.sum()==103 and z.lost.sum()==60 and z.net.sum()==43
    bx.axvline(0,c=DIM,lw=.52)
    bx.set(yticks=range(6),yticklabels=[EN[w] for w in seq],xticks=[-20,-10,0,10,20,30],xticklabels=['20','10','0','10','20','30'],xlim=(-21.3,36.44),ylim=(5.5,-.5))
    bx.tick_params(axis='y',length=0,pad=3.6)
    unframe(bx,['left'])
    axes_labels(bx,'Active calls')
    head(d,1.1,88.46,'c','Gains over structure with all labels')
    excl=(M,'o',False)
    d.key(77.9,88.46,'V','Predicted',8.04)
    d.key(97.9,88.46,'M','969 genes',8.04)
    d.key(119.5,88.46,excl,'969, plates held out',8.04)
    d.key(152.2,88.46,'W','18,917 genes',8.04)
    mv=ext_data(d,'c_prediction','nominal_effects','context=="all" and structure=="QS" and ranking=="full" and reference=="full" and arm in ("matched_V","full_V","full_OneV")')
    hv=ext_data(d,'c_exclusion','crossed_effects','context=="all" and design=="full" and arm=="M_held" and reference=="QS"')
    assert len(hv)==12 and set(hv[hv.subset=='All'].hits)=={751}
    rows=[('All','matched_V','Predicted, paired','V'),('All','full_V','Predicted, full','V'),
          ('All','full_OneV','Select setting, full','V')]
    for subset in ['All','ARE and MMP','Other four']:
        rows.extend([(subset,'QS+M','969 genes','M'),(subset,'M_held','969, plates held out',excl),(subset,'QS+W','18,917 genes','W')])
    ys=np.array([0,1,2,3,4,5,6.74,7.6,8.46,10.0,10.86,11.72])
    top=102.59;h=65.49
    y_loc=lambda j:top+(ys[j]+.55)*h/12.82
    for i,(subset,key,lab,typ) in enumerate(rows):
        if i<6:d.txt(1.16,y_loc(i),lab,8.05)
        elif i in [7,10]:d.txt(1.16,y_loc(i),subset if i==7 else 'Other four assays',8.12,bold=True)
    d.txt(1.16,97.69,'All six assays',8.16,bold=True)
    for i,(metric,desc,limits,ticks,mul) in enumerate([
        ('AUROC','AUROC',(-.027,.071),[-.02,0,.02,.04,.06],1),
        ('AP','Average precision',(-.047,.19),[0,.05,.10,.15],1),
        ('Adjacent','Correct pairs (pp)',(-14,46),[-10,0,10,20,30,40],100),
        ('Per 100 tests','Actives per 100',(-5.65,10.9),[-4,0,4,8],1)]):
        ax=d.axis(34.95+35.17*i,top,31.61,h)
        for j,(subset,key,lab,typ) in enumerate(rows):
            scale=mul
            if key=='M_held':
                sel={'Adjacent':'Correct pairs (%)','Per 100 tests':'Actives per 100 tests'}.get(metric,metric)
                rec=only(hv,subset=subset,arm=key,metric=sel)
                scale=1
            else:
                rec=only(c,subset=subset,arm=key,metric=metric) if key.startswith('Q') else only(mv,arm=key,metric=metric)
            col,marker,fill=ST[typ] if isinstance(typ,str) else typ
            xerr(ax,ys[j],rec,'change',col,scale,marker=marker,fill=fill,size=4.46,cap=1.35)
        for loc in [5.85,9.23]:ax.axhline(loc,c=GRID,lw=.58)
        ax.set(ylim=(12.27,-.55),xlim=limits,xticks=ticks,yticks=[])
        if i<2:ax.xaxis.set_major_formatter(fmt(2))
        unframe(ax,['left']);abline(ax,vert=True)
        title(ax,desc,8.25,pad=4.7)
    d.save()

