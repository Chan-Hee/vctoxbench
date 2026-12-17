"""Coverage, stopping, replicate comparisons, plate effects and a separate expression series."""
from plot import *
NAMES={'HepaRG':'HepaRG','MCF7':'MCF-7','both':'Both','screening':'Outside'}
GSET=['HepaRG','MCF7','both','screening']
GROUP_COLOUR=[H,F,S,'#A06336']
def fig1():
    d=Drawing('S1',162.8)
    lab=orig_data(d,'a_labels','S1/a_labels').set_index('endpoint')
    u=orig_data(d,'a_patterns','S1/a_patterns')
    z=u[u.shown].sort_values('order')
    b=orig_data(d,'b','S1/b')
    c=orig_data(d,'c','S1/c')
    assert len(z)==14 and z.n.sum()==687 and u.n.sum()==816
    head(d,1,3.8,'a','Assay labels available for 816 chemicals in both exposure studies')
    d.txt(173,3.8,'14 of 48 patterns',8.5,'right')
    a=d.axis(50,11,122.5,36)
    y=z.n.to_numpy()
    colours=[M if i==6 else V for i in z.degree]
    ii=np.arange(len(z))
    a.bar(ii,y,width=.68,color=colours,edgecolor='none')
    for i,r in enumerate(z.itertuples()):
        a.text(i,r.n+5,str(r.n),fontsize=8,ha='center',va='bottom')
    a.set(xlim=(-.5,len(z)-.5),ylim=(0,217),xticks=[],yticks=[0,50,100,150,200])
    axes_labels(a,None,'Chemicals')
    d.txt(22.,17.1,'All six assays',8.26,'center')
    d.txt(22.,24.9,'115 / 816',10.8,'center',M,True)
    d.txt(22.,34.6,'At least one',8.26,'center')
    d.txt(22.,42.,'788 / 816',10.8,'center',S,True)
    # Each column is a single exact intersection. The marginal totals use all 48 patterns.
    a=d.axis(50,50.55,122.5,36.5)
    a.set(xlim=(-.5,len(z)-.5),ylim=(5.5,-.5))
    for j in range(6):
        a.axhline(j,c='#E7EBED',lw=.45,zorder=.4)
        d.txt(47.4,50.55+(j+.5)*36.5/6,EN[EP[j]],8.15,'right')
    for i,row in enumerate(z[EP].values):
        use=np.flatnonzero(row)
        col=M if len(use)==6 else INK
        if len(use):
            a.plot([i,i],[min(use),max(use)],lw=1.03,c=col,zorder=2)
        a.scatter(np.full(6,i),np.arange(6),s=20.5,c=[col if v else '#D9DFE4' for v in row],lw=0,zorder=4)
    a.set_axis_off()
    a=d.axis(2,50.55,34.3,36.5)
    a.barh(np.arange(6),lab.loc[EP,'all'],height=.58,color=S)
    a.set(xlim=(824,0),xticks=[800,400,0],yticks=[],ylim=(5.5,-.5))
    unframe(a,['left'])
    axes_labels(a,'Labelled chemicals')
    d.txt(111,92.1,'Observed combinations with at least 11 chemicals',8.55,'center')
    head(d,1,105.1,'b','Coverage by number of assays')
    head(d,86.4,105.1,'c','Allocation to outer test folds')
    ax=d.axis(14,118.7,65.1,31.1)
    for j,(pop,col,mk) in enumerate(zip(GSET,GROUP_COLOUR,['o','s','^','D'])):
        v=b[(b.population==pop)&b.assays.gt(0)].sort_values('assays')
        ax.plot(v.assays,v.coverage_pct,c=col,marker=mk,ms=4.2,mec=stroke(col),mew=.4,
                lw=1,ls=['-','--','-.',':'][j])
        smallkey(d,[5,27,48,65][j],111.85,col,NAMES[pop],mk,ls=['-','--','-.',':'][j],sz=8.02)
    ax.set(xlim=(.8,6.2),ylim=(-3,104),xticks=range(1,7),yticks=[0,25,50,75,100])
    axes_labels(ax,'Minimum number of labels','Chemicals (%)')
    for j,(col,t) in enumerate([(S,'Other groups'),(PEACH,'Largest group')]):
        x=100+33.75*j
        d.rect(x,110.77,4.25,2.26,col)
        d.txt(x+5.9,111.92,t,8.18)
    ax=d.axis(100.4,118.7,71.65,31.1)
    for j,pop in enumerate(GSET):
        v=c[c.population==pop].sort_values('fold')
        xs=j*6+np.arange(5)
        u=v.largest*100/v.total
        ax.bar(xs,u,width=.77,color=PEACH)
        ax.bar(xs,v.pct-u,width=.77,bottom=u,color=S)
    abline(ax,20)
    ax.set(ylim=(0,27.3),xlim=(-.6,22.6),xticks=np.arange(4)*6+2,xticklabels=[NAMES[k] for k in GSET],yticks=[0,10,20])
    axes_labels(ax,'Five test folds per population','Chemicals (%)')
    d.save()

def fig2():
    d=Drawing('S2',198.5)
    a=orig_data(d,'a','S2/a')
    tab=orig_data(d,'b','S2/b')
    audit=orig_data(d,'b_checks','S2/audit')
    assert tab.n.sum()==147111+46860 and tab.caps.sum()==0 and tab.maximum.max()==722
    head(d,1,3.45,'a','Training traces for three objectives')
    for x,col,label,mark,ls in [(80,Q,'Training',None,'--'),(106,M,'Validation',None,'-'),(137,GOLD,'Minimum','o',None)]:
        smallkey(d,x,3.45,col,label,mark,ls)
    for j,k in enumerate(['D-MPNN','DeepICER adapter','PRnet projection']):
        t=a[a.model==k].sort_values('epoch')
        ax=d.axis([14.95,72.2,129.1][j],13.8,42.7,26.3)
        title(ax,k,8.5)
        for r,col,ls in [('train',Q,'--'),('validation',M,'-')]:
            ax.plot(t.epoch,t[r],color=col,lw=1.0,ls=ls)
        opt=t[t.best]
        assert len(opt)==1 and abs(t.validation.min()-opt.validation.iat[0])<1.e-7
        ax.scatter(opt.epoch,opt.validation,s=24,c=GOLD,lw=.58,edgecolor=WHITE,zorder=3)
        ax.set_xticks([[1,4,8,12],[0,30,60,90,118],[0,4,8,12,17]][j])
        ax.yaxis.set_major_locator(MaxNLocator(4,min_n_ticks=3))
        axes_labels(ax,'Epoch',t.loss.iat[0] if j==0 else 'Squared error')
        ax.yaxis.set_major_formatter(fmt(2))
    head(d,1,56.85,'b','Epochs across partitions and seeds')
    for x,col,t in [(82.4,S,'Validation fit'),(118.,V,'Refit')]:
        d.rect(x,55.74,4.4,2.35,col)
        d.txt(x+5.5,56.9,t,8.2)
    for x,t,align in [(1,'Objective','left'),(27.5,'Model','left'),(137,'Fits','right'),(155,'>100 (%)','right'),(172.8,'Max.','right')]:
        d.txt(x,63.55,t,8.13,align,bold=True)
    x0,x1=55.9,120.7
    yy0=67.1
    yy1=185.2
    fp=lambda v:x0+np.log1p(v)/np.log1p(731)*(x1-x0)
    d.line(fp(100),yy0,fp(100),yy1,DIM,.46,DASH)
    stop=tab[tab.phase.eq('stop')].copy()
    assert len(stop)==31 and (stop.n.sum(),audit.validations.sum())==(147111,147111)
    y=yy0+1.47
    cat=''
    for row in stop.itertuples():
        if row.objective!=cat:
            if cat:y+=.91
            cat=row.objective
            d.txt(1,y,cat,8.05,col=S,bold=True)
        d.txt(27.5,y,row.description,8.03)
        for v,col,off in [(row,S,-.687),(only(tab,model=row.model,phase='refit'),V,.687)]:
            d.line(fp(v.p05),y+off,fp(v.p95),y+off,stroke(col),.53)
            a,b=fp(v.p25),fp(v.p75)
            d.rect(a,y+off-.525,max(.13,b-a),1.05,col,z=2)
            d.line(fp(v.p50),y+off-.48,fp(v.p50),y+off+.48,WHITE if b-a>.27 else stroke(col),.55,z=4)
        pct = 100 * row.over_100 / row.n
        displayed = '<0.1' if 0 < pct < 0.05 else f'{pct:.1f}'
        for x,val in [(137,comma(row.n)),(155,displayed),(172.8,int(row.maximum))]:
            d.txt(x,y,val,8.0,'right')
        y+=3.48
    assert y<=yy1+2.1,y
    d.line(x0,yy1,x1,yy1,DIM,.49)
    for i in [0,1,3,10,30,100,300,700]:
        d.line(fp(i),yy1,fp(i),yy1+1.08,DIM,.49)
        d.txt(fp(i),yy1+3.18,i,8.0,'center')
    d.txt((x0+x1)/2,yy1+9.35,'Epochs (log scale after adding one)',8.51,'center')
    d.save()


def fig3():
    d=Drawing('S3',162.5)
    a=orig_data(d,'a','S3/a')
    b=orig_data(d,'b','S3/b')
    order='Mean sMean kNN Ridge sRidge PR LDM DIC RPR RLDM RDIC CPA ExPO LPM sLPM CG DCE sL TunePR TuneLDM TuneDIC LoRA Plate'.split()
    levels=['low','middle','high','integrated']
    fields=pd.MultiIndex.from_product([CT,levels])
    top,ht=26.5,119.6
    head(d,1,3.7,'a','Agreement across concentrations')
    head(d,96.6,3.7,'b','Identification after pooling')
    d.key(110,10.2,'QS','All',8.2,whisker=True)
    d.key(129,10.2,(PEACH,'o',True),'Repeatable profiles',8.2,whisker=True)
    for i,m in enumerate(order):
        d.txt(28.95,top+(i+.5)*ht/len(order),mod(m),8,'right')
    for j,(score,name,lo,mid,hi,ticks) in enumerate([('rho','Spearman ρ',-.025,0,.15,[-.02,0,.05,.1,.15]),
                                                ('id','Identification (%)',49.5,50,58,[50,54,58])]):
        m=a.pivot(index='model',columns=['cell','level'],values=score).reindex(index=order,columns=fields).to_numpy()
        assert np.isnan(m).sum()==18
        if j:m*=100
        x=30.1+33*j
        ax=d.axis(x,top,30.7,ht)
        # Preserve an exact white anchor at zero correlation or chance identification.
        cmap=colours(['#C15C26','#F5CCAD','#F8FAFB','#86BED4','#143D63'])
        norm=heat(ax,m,lo,hi,cmap,mid,origin='upper')
        for yi,xi in np.argwhere(np.isnan(m)):
            ax.text(xi+1,yi+1,'–',fontsize=8,ha='center',va='center')
        ax.set(xticks=[],yticks=[])
        modelblocks(ax,[5,8,11,18,22]);modelblocks(ax,[4],True)
        d.txt(x+15.35,10.2,name,8.44,'center',bold=True)
        for ci,c in enumerate(CT):
            d.txt(x+7.68+ci*15.35,16.55,CNAME[c],8.17,'center')
            for si,tag in enumerate('LMHP'):
                d.txt(x+(4*ci+si+.5)*30.7/8,23,tag,8,'center')
        if not j:ticks=[-.025,0,.15]
        scale(d,x+.6,ht+top+5.2,29.5,2.6,norm,cmap,ticks,
              labels=[nice(t,3 if t<0 else (2 if not j else 0)) for t in ticks],vert=False)
    for j,c in enumerate(CT):
        x=98.6+38.7*j
        ax=d.axis(x,top,35.3,ht)
        abline(ax,50,True)
        for n in [5,8,11,18,22]:
            ax.axhline(n+.5,c=GRID,lw=.48,zorder=.3)
        for i,m in enumerate(order):
            if m not in b.model.unique():
                ax.text(51.6,i+1,'–',fontsize=8,va='center',ha='center')
                continue
            for k,subset,col,marker in [(0,'All',S,'s'),(1,'Repeatable',PEACH,'o')]:
                r=only(b,cell=c,subset=subset,model=m)
                xerr(ax,i+1+(k-.5)*.37,r,'id',col,100,marker,size=3.25,cap=1,lw=.66)
        d.txt(x+17.6,16.55,CNAME[c],8.4,'center',bold=True)
        d.txt(x+17.6,22.95,('1,159 and 223' if c=='HepaRG' else '1,621 and 172'),8.15,'center')
        ax.set(xlim=(45.4,61.15),ylim=(23.5,.5),yticks=[],xticks=[46,50,55,60])
        unframe(ax,['left'])
        axes_labels(ax,'Identification (%)')
    d.save()

def fig4():
    d=Drawing('S4',180.2)
    a=orig_data(d,'a','S4/a')
    b=orig_data(d,'b','S4/b')
    c=orig_data(d,'c','S4/c')
    head(d,1,3.8,'a','PRnet predictions and measured MCF-7 responses on three L1000 plates')
    for j,(drug,shared,name) in enumerate([('plate',1,'Shared controls'),('swap',1,'Shuffled chemicals'),('plate',0,'Split controls')]):
        z=a[(a.drug==drug)&a.shared.eq(shared)]
        mat=z.pivot(index=['query_plate','query_id'],columns=['candidate_plate','candidate_id'],values='rho').values
        assert mat.shape==(72,72)
        ax=d.axis(11.8+j*48.3,14.9,42.7,42.7)
        norm=heat(ax,mat,-.35,.55,'RdBu_r',0,origin='upper')
        modelblocks(ax,[24,48]);modelblocks(ax,[24,48],True)
        ax.set(yticks=[12.5,36.5,60.5] if not j else [],xticks=[12.5,36.5,60.5],xticklabels=[1,2,3])
        if not j:
            ax.set_yticklabels([1,2,3])
            axes_labels(ax,None,'Query plate')
        title(ax,name,sz=8.46)
    d.txt(81.5,67.1,'Candidate plate',8.7,'center')
    scale(d,157.1,17.25,2.65,37.9,norm,'RdBu_r',[-.3,0,.3,.5],['−0.3','0','0.3','0.5'])
    d.txt(160.1,12.12,'ρ',9.3,'center')
    head(d,1,76.8,'b','Correlations per chemical')
    smallkey(d,122.,76.8,M,'Shared',marker='s',ls=None)
    smallkey(d,149.,76.8,V,'Split',marker='s',ls=None)
    labs=['Both','Plate','Drug','None']
    for j,(m,drug,name) in enumerate([('PR','plate','PRnet'),('PR','swap','Shuffled PRnet'),('Mean','plate','Mean response')]):
        ax=d.axis(14.2+j*54.3,87.8,48.4,32.5)
        for k,field in enumerate(['rho_same','rho_other_compound','rho_other_plate','rho_both_changed']):
            for share,col,df in [(1,M,-.2),(0,V,.2)]:
                v=b[(b.model==m)&(b.drug==drug)&(b.shared==share)][field]
                assert len(v)==4865
                box(ax,v,k+df,col,width=.35,outliers=True,alpha=.76)
        ax.set(xticks=range(4),xticklabels=labs,ylim=(-.41,.69),yticks=[-.3,0,.3,.6] if not j else [])
        abline(ax)
        if j:unframe(ax,['left'])
        title(ax,name)
        if not j:axes_labels(ax,None,'Spearman ρ')
    d.txt(92.7,129.8,'Match to the query',8.5,'center')
    head(d,1,139.35,'c','Pairwise identification')
    for j,(field,name) in enumerate([('other_compound','Compound on plate'),('other_plate','Plate for compound'),('other_plate_identification','Compound across plates')]):
        ax=d.axis(34.75+j*47.1,150.45,41.8,18.7)
        tags=[]
        for k,(m,drug,label) in enumerate([('PR','plate','PRnet'),('PR','swap','PRnet shuffled'),('LDM','plate','LDM'),('LDM','swap','LDM shuffled'),('Mean','plate','Mean response')]):
            tags.append(label)
            x=[100*only(c,model=m,drug=drug,shared=s)[field] for s in [1,0]]
            ax.plot(x,[k,k],lw=.88,c=DIM)
            for jj,col,mk in [(0,M,'o'),(1,V,'D')]:
                ax.plot(x[jj],k,ls='',marker=mk,ms=4.36 if not jj else 3.12,mec=stroke(col),mew=.58,mfc=col if not jj else WHITE)
        ax.set(ylim=(4.5,-.5),yticks=range(5) if j==0 else [],xlim=(58,82.5) if j==1 else (48.8,51.2),
               xticks=[60,70,80] if j==1 else [49,50,51])
        if j!=1:abline(ax,50,True)
        if not j:ax.set_yticklabels(tags)
        unframe(ax,['left']);ax.tick_params(axis='y',length=0,pad=3.5)
        title(ax,name+' (%)',8.35)
    smallkey(d,122.,139.35,M,'Shared',marker='o',ls=None)
    smallkey(d,149.,139.35,V,'Split',marker='D',ls=None,fill=False)
    d.save()


def fig5():
    d=Drawing('S5',185.5)
    a=orig_data(d,'a','S5/a')
    b=ext_data(d,'b','study_repeatability_values','programme=="AhR"')
    bs=ext_data(d,'b_ranks','study_repeatability','programme=="AhR"')
    t=orig_data(d,'c','S5/b')
    z=ext_data(d,'d','independent_effects_wide','subset=="all" and reference=="QS"')
    n=ext_data(d,'d_support','external_support_extended')
    head(d,1,3.6,'a','HepaRG series GSE296254')
    head(d,93.6,3.6,'b','Four AhR targets in both series')
    ax=d.axis(40.5,11,43.2,36.4)
    idx=np.arange(5)
    ax.barh(idx,a.n,color=[Q,H,S,V,M],height=.58)
    ax.set(yticks=idx,yticklabels=['A   All chemicals','B   New parent','C   New scaffold','D   Unlisted in two','E   Unlisted in three'],ylim=(4.55,-.55),
           xlim=(0,360),xticks=[0,100,200,300])
    for i,r in enumerate(a.itertuples()):
        ax.text(r.n+10,i,str(r.n),fontsize=8.16,ha='left',va='center')
    axes_labels(ax,'Chemicals retained')
    ax=d.axis(117.6,10.3,39.35,37.1)
    x=b.source_high-b.source_low;y=b.target_high-b.target_low
    rho=only(bs,subset='common',comparison='high_minus_low').spearman
    assert abs(rho-spearmanr(x,y).statistic)<1e-6
    ax.plot([-1,4],[-1,4],lw=.6,ls=DASH,c=Q)
    ax.scatter(x,y,c=S,alpha=.68,edgecolors='none',s=11.8)
    ax.set(xlim=(-1.05,4.1),ylim=(-1.05,4.1),xticks=range(-1,5),yticks=range(-1,5))
    ax.text(-.78,3.58,'ρ = '+nice(rho),fontsize=8.3)
    ax.text(-.78,2.98,'n = 64',fontsize=8.3)
    axes_labels(ax,'GSE284321 (log₂)','GSE296254 (log₂)')
    head(d,1,66.5,'c','Profile agreement and identification with 835 common genes')
    models=['PR','LDM','DIC','Mean','kNN','Ridge']
    for j,(field,fact,span,ticks,ref,label) in enumerate([('rho',1,(-.04,.14),[-.04,0,.04,.08,.12],0,'Spearman ρ'),
                                                        ('id',100,(44.8,65.2),[45,50,55,60,65],50,'Identification (%)')]):
        ax=d.axis(14.6+j*87,80.9,70.6,39.1)
        for i,m in enumerate(models):
            x=np.arange(5)+(i-2.5)*.138
            col,mark=[(V,'D'),(TURQ,'o'),(M,'^'),(Q,'s'),(PEACH,'v'),(S,'p')][i]
            v=t[t.model==m].sort_values('key')
            if not j:smallkey(d,[7.3,34.9,58.2,94.5,121.1,146.5][i],73.38,col,mod(m),mark,ls=None,fill=i!=3)
            interval(ax,x,v[field]*fact,v[field+'_lo']*fact,v[field+'_hi']*fact,col,mark,size=3.58,cap=1,lw=.58,fill=i!=3)
        abline(ax,ref)
        ax.set(xticks=range(5),xticklabels=list(a.key),ylim=span,yticks=ticks,xlim=(-.54,4.54))
        axes_labels(ax,'Nested sets in a',label)
    head(d,1,138.9,'d','Added value over the structural ensemble on new scaffolds')
    for i,(k,tag) in enumerate([('V','Predicted'),('M','Measured'),('W','Broad panel')]):
        d.key(56+34*i,145.9,k,tag,8.17,whisker=True)
    for i,(field,span,ticks,lab) in enumerate([('AUROC',(-.16,.31),[-.1,0,.1,.2,.3],'Change in AUROC'),
                                          ('AP',(-.44,.5),[-.4,-.2,0,.2,.4],'Change in average precision')]):
        ax=d.axis(32.5+i*74.3,150.7,65.3,22.1)
        for j,e in enumerate(['ARE','MMP','p53']):
            r=only(n,endpoint=e)
            if not i:d.txt(29.8,150.7+(j+.5)*22.1/3,f'{e} ({r.positive}/{r.n})',8.2,'right')
            for k,arm in enumerate(['V','M','W']):
                r=only(z,endpoint=e,metric=field,arm='QS+H'+arm)
                col,mk,fill=ST[arm]
                xerr(ax,j+(k-1)*.262,r,'change',col,1,mk,size=3.91,fill=fill)
        abline(ax,0,True)
        ax.set(xlim=span,xticks=ticks,ylim=(2.5,-.5),yticks=[])
        ax.xaxis.set_major_formatter(fmt(1))
        unframe(ax,['left'])
        axes_labels(ax,lab)
    d.save()

