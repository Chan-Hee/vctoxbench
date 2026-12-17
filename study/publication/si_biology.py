"""Expression programmes, held-out pathways and matched assay calls."""
from plot import *
PROGRAMS=['Magnitude','p53','NRF2','ISR','AhR','ER']
PNAMES=['Global','p53','NRF2','ISR','AhR','ER']
def fig16():
    d=Drawing('S16',182.)
    a=orig_data(d,'a','S16/a')
    b=orig_data(d,'b','S16/b')
    c=ext_data(d,'c','marker_panels','scope=="pooled" and metric=="AUROC" and reference=="QS" and arm==programme')
    assert len(c)==36
    head(d,1,3.73,'a','Active minus inactive at the highest concentration')
    d.txt(124.1,3.73,'Log₂ change',8.15,'right')
    cmap='RdBu_r'
    norm=TwoSlopeNorm(0,-.4,1.2)
    scale(d,128.65,1.51,39.88,2.8,norm,cmap,[-.4,0,.6,1.2],['−0.4','0','0.6','1.2'],vert=False)
    for i,cell in enumerate(CT):
        ax=d.axis(17.08+80.38*i,22.12,74.92,29.27)
        sel=a[a.context==cell]
        mat=sel.pivot(index='endpoint',columns='programme',values='diff').loc[EP,PROGRAMS].values
        heat(ax,mat,-.4,1.2,cmap,norm=norm,origin='upper')
        labelheat(ax,mat,norm,cmap,lambda x:nice(x,2,True))
        for j in range(6):
            assert only(sel,endpoint=EP[j],programme=PROGRAMS[j]).example
            ax.add_patch(Rectangle((j+.518,j+.538),.964,.924,facecolor='none',edgecolor=K,lw=.82,zorder=5))
        ax.set(xticks=np.arange(1,7),xticklabels=PNAMES,yticks=[] if i else range(1,7))
        ax.xaxis.tick_top();ax.tick_params(length=0,pad=2.88)
        if not i:ax.set_yticklabels([EN[e] for e in EP])
        title(ax,CNAME[cell],8.6,bold=True)
    head(d,1,60.13,'b','Marker panels by concentration')
    for j,(col,mk,tag) in enumerate(zip([V,PEACH,M],['o','^','s'],['1 and 10 µM','100 µM','All three'])):
        d.key(84+j*30.4,60.13,(col,mk,True),tag,8.1,whisker=True)
    for i,cell in enumerate(CT):
        ax=d.axis(28.6+74.78*i,72.6,67.87,30.21)
        for j,e in enumerate(EP):
            for k,(arm,col,mk) in enumerate(zip(['low_mid','high','all_three'],[V,PEACH,M],['o','^','s'])):
                z=only(b,context=cell,endpoint=e,arm=arm)
                xerr(ax,j+(k-1)*.265,z,'gain',col,marker=mk,size=3.42,cap=.96,lw=.66)
        abline(ax,0,True)
        ax.set(yticks=[] if i else range(6),ylim=(5.5,-.5),xticks=[-.05,0,.05,.10],xlim=(-.076,.145))
        if not i:ax.set_yticklabels([EN[e]+' / '+p for e,p in zip(EP,PNAMES)])
        ax.xaxis.set_major_formatter(fmt());ax.tick_params(axis='y',length=0,pad=3.15)
        unframe(ax,['left']);title(ax,CNAME[cell]);axes_labels(ax,'AUROC gain over QSAR')
    head(d,1,123.46,'c','Added value over the structural ensemble in three sets')
    d.key(120,123.46,'H','HepaRG',8.2,whisker=True)
    d.key(150,123.46,'F','MCF-7',8.2,whisker=True)
    for i,(sub,lab) in enumerate([('both','Both settings'),('single','Additional chemicals'),('new_group','New scaffold groups')]):
        ax=d.axis(26.94+49.02*i,136.78,47.15,31.4)
        for j,e in enumerate(EP):
            for k,cell in enumerate(CT):
                z=only(c,context=cell,endpoint=e,subset=sub)
                yy=j+(k-.5)*.363
                col,mk,fill=ST[['H','F'][k]]
                if z.estimable:xerr(ax,yy,z,'change',col,marker=mk,size=3.93,cap=1.2,fill=fill)
                else:ax.text(-.159,yy,'n.e.',color=stroke(col),fontsize=8,va='center',ha='center')
        abline(ax,0,True)
        ax.set(yticks=[] if i else range(6),ylim=(5.5,-.5),xlim=(-.231,.235),xticks=[-.2,-.1,0,.1,.2])
        if not i:ax.set_yticklabels([EN[e]+' / '+p for e,p in zip(EP,PNAMES)])
        ax.xaxis.set_major_formatter(fmt(1));ax.tick_params(axis='y',length=0,pad=3.12)
        unframe(ax,['left']);title(ax,lab,8.32)
    d.txt(99,177.6,'AUROC gain over the structural ensemble',8.68,'center')
    d.save()

def fig17():
    d=Drawing('S17',193.35)
    z=orig_data(d,'a','S17/a')
    b=orig_data(d,'b','S17/b')
    genes=['CYP1A1','CYP1B1','AHRR','TIPARP']
    p=z[(z.context=='HepaRG')&(z.level==4)].sort_values('position')
    assert p.position.tolist()==list(range(1,718)) and p.AhR.sum()==108
    assert (p.parent_key==p.sort_values(['AhR','Q','parent_key'],ascending=[False,False,True]).parent_key).all()
    head(d,1,3.65,'a','AhR targets in 717 chemicals')
    d.txt(76.,3.65,'QSAR',8.0,'right')
    scale(d,79.23,1.97,19.45,2.33,Normalize(0,1),'Greys',[0,.5,1],['0','0.5','1'],vert=False)
    norm=mc.AsinhNorm(.65,-10.5,10.5)
    d.txt(116.51,3.65,'Log₂',8.12,'right')
    scale(d,119.35,1.97,50.34,2.33,norm,'RdBu_r',[-10,-3,-1,0,1,3,10],['−10','−3','−1','0','1','3','10'],vert=False)
    x,w=31.05,141.15
    bar=x+w*108/717
    d.txt((x+bar)/2,14.03,'Active (108)',8.25,'center',bold=True)
    d.txt((bar+x+w)/2,14.03,'Inactive (609)',8.25,'center',bold=True)
    d.txt(x-1.8,19.21,'QSAR score',8.14,'right')
    a=d.axis(x,17.26,w,3.87)
    heat(a,p.Q.values.reshape(1,-1),0,1,'Greys')
    a.set_axis_off();a.axvline(108.5,c=K,lw=.65)
    for i,cell in enumerate(CT):
        y=22.1+44.12*i
        d.txt(3.43,y+20.2,CNAME[cell],8.25,'center',rot=90,bold=True)
        for j,dose in enumerate([4,6,8]):
            q=z[(z.context==cell)&(z.level==dose)].sort_values('position')
            assert np.array_equal(q.parent_key,p.parent_key)
            mat=q[genes].values.T
            yt=y+14.05*j
            ax=d.axis(x,yt,w,13.55)
            # One discrete column per parent. Avoid PDF viewer seams between the 717 narrow columns.
            ax.imshow(mat,origin='upper',extent=(.5,717.5,4.5,.5),aspect='auto',interpolation='nearest',cmap='RdBu_r',norm=norm)
            ax.set(ylim=(4.5,.5),xlim=(.5,717.5))
            ax.axvline(108.5,c=K,lw=.58)
            ax.set_axis_off()
            for k,gene in enumerate(genes):
                d.txt(x-1.36,yt+(k+.5)*13.55/4,gene,8.01,'right',italic=True)
            d.txt(9.46,yt+6.77,['1 µM','10 µM','100 µM'][j],8.04,'center',rot=90)
    d.txt(101.5,113.34,'Chemicals in descending order of QSAR score within each class',8.21,'center')
    head(d,1,121.14,'b','Prediction with measured or inferred target expression')
    d.key(117,121.14,'H','HepaRG',8.2,whisker=True)
    d.key(148,121.14,'F','MCF-7',8.2,whisker=True)
    opts=['set']+genes+['omit_'+g for g in genes]+[a+'_imputed' for a in ['landmark','omit_TIPARP','structure','PR','LDM','DIC']]
    labels=['Four genes']+['$'+g+'$' for g in genes]+['Omit $'+g+'$' for g in genes]+['969 landmarks','Without $TIPARP$','Fingerprint','PRnet','LDM','DeepICER']
    for i,(sub,lab) in enumerate([('both','Both settings'),('single','Additional chemicals')]):
        ax=d.axis(36.73+69.84*i,132.88,65.6,48.46)
        for j,arm in enumerate(opts):
            for k,cell in enumerate(CT):
                row=only(b,subset=sub,context=cell,arm=arm)
                col,mk,fill=ST[['H','F'][k]]
                xerr(ax,j+.399*(k-.5),row,'gain',col,marker=mk,size=3.13,fill=fill,cap=.89,lw=.6)
        abline(ax,0,True)
        for n in [4.5,8.5]:ax.axhline(n,c=GRID,lw=.54)
        ax.set(ylim=(14.5,-.5),yticks=[] if i else range(15),xticks=[-.1,0,.1,.2],xlim=(-.113,.239))
        if not i:ax.set_yticklabels(labels)
        ax.xaxis.set_major_formatter(fmt(1));ax.tick_params(axis='y',length=0,pad=3.1)
        unframe(ax,['left']);title(ax,lab,8.32)
        axes_labels(ax,'AUROC gain over QSAR')
    for j,lab in enumerate(['Measured','Inferred']):
        d.txt(3.5,[147.45,171.44][j],lab,8.26,'center',rot=90,bold=True)
    d.save()


def fig18():
    d=Drawing('S18',186.4)
    a=orig_data(d,'a','S18/a')
    b=orig_data(d,'b','S18/b')
    c=orig_data(d,'c','S18/c')
    t=orig_data(d,'d','S18/d')
    head(d,1,3.62,'a','Cultures at prediction time')
    head(d,84.,3.62,'b','Replication versus gene coverage')
    for j,(col,mk,lab) in enumerate(zip([M,W],['o','^'],['969 genes','18,917 genes'])):
        smallkey(d,21.52+j*28.1,11.12,col,lab,mk,ls=['-','--'][j])
    ax=d.axis(15.5,17.8,55.21,32.91)
    for j,(arm,col,mk) in enumerate(zip(['M','Whole'],[M,W],['o','^'])):
        z=a[a.arm==arm].sort_values('replicates')
        band(ax,z.replicates,*triline(z,'gain'),col,mk,ms=4.53,ls=['-','--'][j],alpha=.19)
    ax.set(xticks=[1,2,3],yticks=[0,.02,.04,.06],xlim=(.85,3.15),ylim=(0,.074))
    ax.yaxis.set_major_formatter(fmt())
    axes_labels(ax,'Cultures per concentration','AUROC gain over QSAR')
    x0=124.38
    ax=d.axis(x0,13.65,47.44,37.06)
    for k,row in enumerate(b.itertuples()):
        y=k+(k>=2)*1.04+(k>=5)*.63
        co=[M,W,S,S,S,W][k]
        interval(ax,row.delta,y,row.lo,row.hi,co,['o','^','s','s','s','D'][k],False,size=4.6)
        if k==0:d.txt(86.6,10.79,'Three versus one culture',8.18,bold=True)
        if k==2:d.txt(86.6,25.13,'18,917 versus 969 genes',8.18,bold=True)
        yy=13.65+(y+.5)*37.06/7.69
        d.txt(121.83,yy,['969 genes','18,917 genes','One culture','Two cultures','Three cultures','One versus three'][k],8.06,'right')
    ax.axhline(5.85,c=GRID,lw=.46)
    ax.set(xticks=[0,.01,.02,.03],xlim=(-.001,.0356),ylim=(7.19,-.5),yticks=[])
    unframe(ax,['left'])
    ax.xaxis.set_major_formatter(fmt())
    axes_labels(ax,'Mean AUROC difference')
    head(d,1,69.31,'c','Results across three culture choices')
    d.key(81.41,69.31,(K,'o',False),'One choice',8.12)
    smallkey(d,112.14,69.31,K,'Mean across choices','o',sz=8.12)
    for j,cell in enumerate(CT):
        for i,e in enumerate(EP):
            ax=d.axis(15.96+i*25.88,81.77+26.57*j,22.97,21.68)
            z=c[(c.context==cell)&(c.endpoint==e)]
            for k,(arm,col,mk) in enumerate(zip(['M','Whole'],[M,W],['o','^'])):
                v=z[z.panel==arm].sort_values(['replicates','plates'])
                summary=v.groupby('replicates').gain.mean()
                x=v.replicates+(k-.5)*.24
                ax.scatter(x,v.gain,facecolor=WHITE,edgecolor=col,marker=mk,lw=.64,s=12.03,zorder=3)
                ax.plot(summary.index+(k-.5)*.24,summary,c=col,marker=mk,ms=3.72,mec=stroke(col),mew=.43,
                        ls=['-','--'][k],lw=.9,zorder=4)
            abline(ax)
            ax.set(xlim=(.56,3.44),ylim=(-.034,.119),xticks=[1,2,3] if j else [],yticks=[0,.05,.1] if i==0 else [])
            ax.yaxis.set_major_formatter(fmt())
            if i:unframe(ax,['left'])
            if not j:title(ax,EN[e])
            if i==5:d.txt(171.39,92.61+26.57*j,CNAME[cell],8.21,'center',rot=270,bold=True)
    d.txt(2.6,105.85,'AUROC gain over QSAR',8.45,'center',rot=90)
    d.txt(91.66,139.21,'Cultures per concentration',8.4,'center')
    head(d,1,147.23,'d','Three cultures versus one at prediction time')
    for i,cell in enumerate(CT):
        ax=d.axis(13.61+81.5*i,158.1,74.1,18.15)
        for j,e in enumerate(EP):
            for k,(arm,col,mk) in enumerate(zip(['M','Whole'],[M,W],['o','^'])):
                z=only(t,context=cell,endpoint=e,arm=arm)
                interval(ax,j+.317*(k-.5),-z.change_vs_three,-z.change_hi,-z.change_lo,col,mk,size=3.8,cap=1.3)
        ax.set(xlim=(-.52,5.52),ylim=(-.077,.069),yticks=[] if i else [-.05,0,.05],xticks=range(6),xticklabels=[EN[e] for e in EP])
        ax.yaxis.set_major_formatter(fmt());abline(ax);title(ax,CNAME[cell])
        if i:unframe(ax,['left'])
        else:axes_labels(ax,None,'Δ AUROC')
    d.save()

def fig19():
    d=Drawing('S19',184.5)
    a=orig_data(d,'a','S19/a')
    b=orig_data(d,'b','S19/b')
    z=orig_data(d,'c','S19/c')
    head(d,1,3.62,'a','Selecting a response model')
    d.key(91.64,3.62,(S,'o',True),'Pooled',8.18,whisker=True)
    d.key(119,3.62,(K,'D',False),'Within folds',8.18)
    order='PR RPR TunePR LDM RLDM TuneLDM DIC RDIC TuneDIC CPA ExPO LPM sLPM CG LoRA DCE sL'.split()
    txt=dict(Agreement='Select by correlation',Identification='Select by identification',Assay2='Select by assay (2)',
       Assay3='Select by assay (3)',Assay17='Select by assay (17)',V='Nested choice (2)',V3='Nested choice (3)',
       FamilyAverage='Mean of 8 families',AllRNA='Joint stack')
    allm=order+' V V3 Assay2 Assay3 Assay17 Agreement Identification FamilyAverage AllRNA'.split()
    for j,base in enumerate(['Q','QS']):
        ax=d.axis(37.55+70.18*j,14.33,64.53,86.01)
        for k,m in enumerate(allm):
            y=k+(k>=17)*.65
            r=only(a,method=m,base=base)
            if not j:d.txt(35.59,14.33+(y+.5)*86.01/26.65,txt.get(m,mod(m)),8.04,'right')
            interval(ax,r['mean'],y-.123,r.lo,r.hi,S,'o',False,size=3.46,lw=.71,cap=1.05)
            ax.plot(r.within_gain,y+.193,color=K,marker='D',ls='none',mfc=WHITE,mec=K,mew=.65,ms=2.69,zorder=6)
        ax.set(ylim=(26.15,-.5),yticks=[],xticks=[-.03,-.02,-.01,0,.01,.02],xlim=(-.038,.0213))
        for yy in [2.5,5.5,8.5,16.82]:ax.axhline(yy,c=GRID,lw=.46)
        abline(ax,0,True);unframe(ax,['left']);ax.xaxis.set_major_formatter(fmt())
        title(ax,['Gain over QSAR','Gain over the ensemble'][j],8.42)
        axes_labels(ax,'Mean change in AUROC')
    head(d,1,118.52,'b','Variation between profiles')
    d.key(59.05,118.52,'H','HepaRG',8.08)
    d.key(81.3,118.52,'F','MCF-7',8.08)
    head(d,107.71,118.52,'c','Mean subtraction')
    models=[m for m in order if m in b.model.unique()]
    assert len(models)==14
    for i,(label,key) in enumerate([('Unique (%)','unique_fraction'),('Remaining SS (%)','share'),('Mean change in AUROC','mean')]):
        ax=d.axis([32.55,72.39,117.23][i],130.11,[32.44,36.78,54.3][i],46.32)
        if i<2:
            for j,cell in enumerate(CT):
                col,mk,fill=ST[['H','F'][j]]
                r=b[b.cell==cell].groupby('model')[key].agg(['min','max','median']).loc[models]*100.
                interval(ax,r['median'],np.arange(14)+(j-.5)*.412,r['min'],r['max'],col,mk,False,size=3.29,fill=fill,lw=.66,cap=1.08)
            if i:
                ax.set_xscale('asinh',linear_width=.05)
                ax.set(xlim=(-.012,150),xticks=[0,.1,1,10,100],xticklabels=['0','0.1','1','10','100'])
                ax.minorticks_off()
            else:ax.set(xlim=(-4,104),xticks=[0,25,50,75,100])
        else:
            for j,m in enumerate(models):
                r=only(z,model=m)
                xerr(ax,j,r,'mean',TURQ,marker='o',size=3.38,cap=1.17)
            abline(ax,0,True)
            ax.set(xlim=(-.0201,.008),xticks=[-.02,-.01,0])
            ax.xaxis.set_major_formatter(fmt())
        ax.set(ylim=(13.5,-.5),yticks=range(14) if not i else [])
        if not i:ax.set_yticklabels(list(map(mod,models)))
        ax.tick_params(axis='y',length=0,pad=3)
        unframe(ax,['left']);title(ax,label,8.31)
    d.save()


# Display names adapted from the study archive src/figureS20.py
names = {
    "TNFA_SIGNALING_VIA_NFKB": "TNFα signalling via NF-κB",
    "G2M_CHECKPOINT": "G2/M checkpoint",
    "E2F_TARGETS": "E2F targets",
    "DNA_REPAIR": "DNA repair",
    "MYC_TARGETS_V1": "MYC targets v1",
    "MYC_TARGETS_V2": "MYC targets v2",
    "TGF_BETA_SIGNALING": "TGFβ signalling",
    "HEME_METABOLISM": "Haem metabolism",
    "IL6_JAK_STAT3_SIGNALING": "IL-6–JAK–STAT3 signalling",
    "IL2_STAT5_SIGNALING": "IL-2–STAT5 signalling",
    "MTORC1_SIGNALING": "mTORC1 signalling",
    "INTERFERON_ALPHA_RESPONSE": "Interferon α response",
    "INTERFERON_GAMMA_RESPONSE": "Interferon γ response",
    "KRAS_SIGNALING_DN": "KRAS signalling down",
    "KRAS_SIGNALING_UP": "KRAS signalling up",
    "P53_PATHWAY": "p53 pathway",
    "PI3K_AKT_MTOR_SIGNALING": "PI3K–AKT–mTOR signalling",
    "ESTROGEN_RESPONSE_EARLY": "Oestrogen response, early",
    "ESTROGEN_RESPONSE_LATE": "Oestrogen response, late",
    "EPITHELIAL_MESENCHYMAL_TRANSITION": "Epithelial–mesenchymal transition",
    "REACTIVE_OXYGEN_SPECIES_PATHWAY": "Reactive oxygen species",
    "UV_RESPONSE_DN": "UV response down",
    "UV_RESPONSE_UP": "UV response up",
    "WNT_BETA_CATENIN_SIGNALING": "WNT–β-catenin signalling",
    "JAK-STAT": "JAK–STAT",
    "TGFb": "TGFβ",
    "TNFa": "TNFα",
    "NFkB": "NF-κB",
    "Estrogen": "Oestrogen",
}


def display(s):
    return names.get(
        s,
        s
        if s != s.upper() or "_" not in s and len(s) < 6
        else s.replace("_", " ").capitalize().replace("signaling", "signalling"),
    )


observed = ["M1shared", "M1other", "M2shared", "M2"]
models = [
    "kNN",
    "Ridge",
    "PR",
    "LDM",
    "DIC",
    "CPA",
    "ExPO",
    "LPM",
    "sLPM",
    "CG",
    "DCE",
    "sL",
    "RPR",
    "RLDM",
    "RDIC",
    "TunePR",
    "TuneLDM",
    "TuneDIC",
    "LoRA",
]

names['EPITHELIAL_MESENCHYMAL_TRANSITION']='Epithelial–mesenchymal (EMT)'
short_names={'LoRA':'CG + LoRA','RPR':'PR + adapter','RLDM':'LDM + adapter','RDIC':'DIC + adapter',
             'sL':'DCE + scLong','TuneDIC':'DIC tuned'}
def fig20():
    d=Drawing('S20',216.75)
    a=orig_data(d,'a','S20/a')
    b=orig_data(d,'b','S20/b')
    q=pd.concat([a,b],ignore_index=True)
    t=q.pivot(index=['row','collection','signature','landmarks','complement'],columns='source',values='rho').reset_index()
    assert len(q)==62*23 and t.shape==(62,28)
    top,h=29.71,185.04
    norm=mc.AsinhNorm(.018,vmin=-.74,vmax=.74)
    assert q.rho.abs().max()<.74
    head(d,1,3.51,'a','Landmark RNA')
    head(d,87.5,3.51,'b','Predicted RNA')
    d.txt(23.47,10.5,'Mean rank correlation',8.25,'center')
    scale(d,6.24,15.21,34.37,3.42,norm,'RdBu_r',[-.7,-.06,0,.06,.7],['−.7','−.06','0','.06','.7'],vert=False)
    for i,(x,w,lab) in enumerate([(46.5,11.69,'Genes'),(58.77,28.61,'Measured'),(89.12,83.68,'')]):
        if lab:d.txt(x+w/2,4.44,lab,8.2,'center',bold=True)
        d.line(x,7.38,x+w,7.38,K,.5)
    for i,lab in enumerate(['Landmark','Other']):
        d.txt(49.31+5.86*i,28.42,lab,8.,'center',rot=90,va='bottom')
    for c,j,k in [('Hallmark',0,49),('PROGENy',49,62)]:
        d.txt(2.26,top+h*(j+k)/124,c,8.18,'center',rot=90,bold=True)
        d.line(4.37,top+h*j/62+.33,4.37,top+h*k/62-.33,INK,.53)
    for i,r in t.iterrows():
        y=top+(i+.5)*h/62.
        d.txt(45.77,y,display(r.signature),8.0,'right')
        for k,val in enumerate([r.landmarks,r.complement]):d.txt(49.31+5.86*k,y,int(val),8.,'center')
    for k,(cols,labels,x,w) in enumerate([(observed,['1 shared','1 separate','2 shared','2 separate'],58.77,28.61),
                           (models,[short_names.get(m,mod(m)) for m in models],89.12,83.68)]):
        ax=d.axis(x,top,w,h)
        m=t[cols].values
        heat(ax,m,-.74,.74,norm=norm,origin='upper')
        ax.set_axis_off()
        modelblocks(ax,[49])
        modelblocks(ax,[[2],[2,5,12,15]][k],True)
        for j,lab in enumerate(labels):
            d.txt(x+w*(j+.5)/len(cols),28.52,lab,8.,'center',rot=90,va='bottom')
        if not k:labelheat(ax,m,norm,'RdBu_r',lambda v:'.00' if abs(v)<.005 else nice(v,2).replace('0.','.'))
    d.line(5.16,top+h*49/62,58.24,top+h*49/62,Q,.45)
    d.save()

def fig21():
    d=Drawing('S21',167.42)
    a=orig_data(d,'a','S21/a')
    b=orig_data(d,'b','S21/b')
    c=orig_data(d,'c','S21/c')
    z=orig_data(d,'d','S21/d')
    head(d,1,3.89,'a','Rank agreement by setting')
    head(d,99.2,3.89,'b','Matched minus exchanged')
    order=['M2','Mean']+models
    ax=d.axis(34.75,27.32,55.65,59*1.21)
    q=a.pivot(index='source',columns=['prediction','reference'],values='rho').loc[order,list(itertools.product(CT,CT))].values
    cmap='RdBu_r'
    norm=TwoSlopeNorm(0,-.06,.06)
    heat(ax,q,-.06,.06,norm=norm,origin='upper')
    labelheat(ax,q,norm,cmap,lambda v:nice(v,3))
    modelblocks(ax,[2],True); modelblocks(ax,[1,4,7,14,17])
    ax.set(xticks=np.arange(1,5),xticklabels=['HepaRG','MCF-7']*2,yticks=range(1,22),
           yticklabels=['Measured']+list(map(mod,order[1:])))
    ax.xaxis.tick_top();ax.tick_params(axis='both',length=0,pad=2.9)
    for j,t in enumerate(['HepaRG','MCF-7']):
        d.txt(48.56+j*27.9,16.56,t,8.28,'center',bold=True)
        d.line(34.96+j*27.9,19.31,62.1+j*27.9,19.31,INK,.43)
    d.txt(32.44,16.56,'Landmarks',8.12,'right',bold=True)
    d.txt(32.44,23.94,'Reference',8.12,'right')
    d.txt(26.05,104.65,'Mean ρ',8.2,'right')
    scale(d,30.83,103.52,58.3,2.78,norm,cmap,[-.06,-.03,0,.03,.06],['−0.06','−0.03','0','0.03','0.06'],vert=False)
    ax=d.axis(102.5,27.32,67.33,59*1.21)
    for j,m in enumerate(order):
        col,mk=(M,'o') if not j else (S,'s') if j<4 else (V,'D')
        r=only(b,source=m,comparison='difference')
        interval(ax,r.rho,j,r.lo,r.hi,col,mk,False,size=4.17,cap=1.21)
    ax.set(ylim=(20.5,-.5),xlim=(-.018,.07),xticks=[-.01,0,.02,.04,.06],yticks=[])
    ax.xaxis.set_major_formatter(fmt());abline(ax,0,True)
    for k in [1,4,7,14,17]:ax.axhline(k-.5,c=GRID,lw=.48)
    unframe(ax,['left'])
    axes_labels(ax,'Difference in mean ρ')
    d.txt(103.4,17.13,'Exchanged\nhigher',8.1)
    d.txt(167.6,17.13,'Matched\nhigher',8.1,'right')
    head(d,1,117.5,'c','Setting contrast by pathway')
    head(d,84.1,117.5,'d','Alternative gene assignments')
    ax=d.axis(16.68,129.36,54.72,26.47)
    x=c.pivot(index=['signature','collection'],columns='source',values='rho').reset_index()
    assert len(x)==62
    for j,t in enumerate(['Hallmark','PROGENy']):
        v=x[x.collection==t]
        ax.scatter(v.M2,v.ExPO,fc=[M,V][j],ec=K,marker=['o','^'][j],s=15.1,lw=.35,alpha=.86,zorder=j+3)
    abline(ax);abline(ax,0,True)
    ax.set(xlim=(-.084,.234),ylim=(-.094,.289),xticks=[0,.1,.2],yticks=[0,.1,.2])
    ax.xaxis.set_major_formatter(fmt(1));ax.yaxis.set_major_formatter(fmt(1))
    for sig,lab,tx,ty,ha in [('HYPOXIA','Hypoxia',.08,.25,'right'),
        ('EPITHELIAL_MESENCHYMAL_TRANSITION','EMT',.044,.195,'right'),
        ('PI3K','PI3K',.188,.18,'left')]:
        r=only(x,signature=sig)
        ann(ax,lab,r.M2,r.ExPO,tx,ty,ha)
    ax.text(.96,.124,'ρ = '+nice(spearmanr(x.M2,x.ExPO).statistic),transform=ax.transAxes,ha='right',fontsize=8)
    axes_labels(ax,'Measured difference','ExPO difference')
    d.key(17.14,123.64,(M,'o',True),'Hallmark',8)
    d.key(44.61,123.64,(V,'^',True),'PROGENy',8)
    d.key(98.21,123.64,(K,'D',True),'Annotated',8)
    d.key(128.02,123.64,(S,'o',True),'Reassigned genes',8)
    ax=d.axis(96.04,129.36,74.35,26.47)
    abline(ax)
    rng=np.random.default_rng(917)
    for j,m in enumerate(['M2','PR','LDM','DIC','ExPO']):
        val=z[z.source==m].sort_values('assignment').rho.values
        assert len(val)==101
        boxpoints(ax,val[1:],j,M if not j else V,rng,fc=S,width=.55,size=3.1,jwidth=.68,alpha=.24)
        ax.plot(j,val[0],ls='none',marker='D',mfc=K,mec=WHITE,mew=.34,ms=4.82,zorder=7)
    ax.set(xticks=range(5),xticklabels=['Measured','PRnet','LDM','DeepICER','ExPO'],xlim=(-.59,4.59),
           ylim=(-.014,.063),yticks=[0,.02,.04,.06])
    ax.yaxis.set_major_formatter(fmt())
    axes_labels(ax,None,'Mean ρ')
    d.save()


def fig22():
    d=Drawing('S22',186.13)
    a=orig_data(d,'a','S22/a')
    b=orig_data(d,'b','S22/b')
    c=orig_data(d,'c','S22/c')
    z=orig_data(d,'d','S22/d')
    head(d,1,3.91,'a','Pathway coverage')
    head(d,89.78,3.91,'b','Prediction with pathway scores')
    order=models[2:]
    assert len(order)==17
    ax=d.axis(34.81,22.3,47.82,55.34)
    opts=list(itertools.product([500,1000],[5,10]))
    mat=a.pivot(index='source',columns=['footprint','minimum'],values='rho').loc[order,opts].values
    norm=heat(ax,mat,-.034,.034,origin='upper')
    labelheat(ax,mat,norm,'RdBu_r',lambda v:nice(v,3))
    ax.set(xticks=[],yticks=np.arange(1,18),yticklabels=list(map(mod,order)))
    modelblocks(ax,[2],True);modelblocks(ax,[3,10,13,16]);ax.tick_params(length=0,pad=3.16)
    for j,t in enumerate(['PROGENy genes','Minimum per set','Pathways']):
        d.txt(32.82,9.89+j*4.68,t,8.22,'right')
    for j,(fp,mn) in enumerate(opts):
        ss=a[(a.footprint==fp)&(a.minimum==mn)]
        for k,t in enumerate([comma(fp),str(mn),str(ss.k.iloc[0])]):
            d.txt(34.81+47.82*(j+.5)/4,9.89+k*4.68,t,8.18,'center',bold=k==2)
    d.txt(21.23,83.3,'Mean ρ',8.08,'right')
    scale(d,26.13,81.95,55.54,2.68,norm,'RdBu_r',[-.03,-.015,0,.015,.03],['−0.03','−0.015','0','0.015','0.03'],vert=False)
    for j,mode in enumerate(['Q','QS']):
        ax=d.axis(91.5+42.65*j,22.3,37.22,55.34)
        q=b[b['mode']==mode].set_index('source').loc[order]
        interval(ax,q['mean'],np.arange(17),q.lo,q.hi,[Q,S][j],'s',False,4.2,fill=j==1,cap=1.24)
        abline(ax,0,True)
        for k in [3,10,13,16]:ax.axhline(k-.5,c=GRID,lw=.51)
        title(ax,['QSAR','Ensemble'][j],8.4,bold=True)
        ax.set(xlim=(-.0215,.0167),xticks=[-.02,0,.01],yticks=[],ylim=(16.5,-.5))
        ax.xaxis.set_major_formatter(fmt());unframe(ax,['left']);axes_labels(ax,'Mean AUROC gain')
    head(d,1,95.92,'c','Agreement with non-landmark genes')
    for j,lab in enumerate(['Fold','Fold and plate triplet']):
        d.key(88.36+27*j,95.92,([V,M][j],['o','s'][j],j==1),lab,8.15,whisker=True)
    for i,cell in enumerate(CT):
        ax=d.axis(33.72+71.15*i,106.45,65.99,24.47)
        order=['M2','Ridge','PR','LDM','DIC','ExPO','TuneDIC']
        for j,sc in enumerate(['triplicate','within_plate']):
            q=c[(c.cell==cell)&(c.scope==sc)].set_index('source').loc[order]
            interval(ax,q.rho,np.arange(7)+(j-.5)*.381,q.lo,q.hi,[V,M][j],['o','s'][j],False,3.54,j==1,cap=1.12)
        abline(ax,0,True)
        ax.set(xlim=(-.016,.083),xticks=[0,.02,.04,.06,.08],yticks=[] if i else range(7),ylim=(6.5,-.5))
        if not i:ax.set_yticklabels(['Measured']+[mod(m) for m in order[1:]])
        title(ax,CNAME[cell],8.28)
        ax.tick_params(axis='y',length=0,pad=3)
        ax.xaxis.set_major_formatter(fmt());unframe(ax,['left'])
        axes_labels(ax,'Mean rank correlation')
    head(d,1,147.33,'d','Input representation')
    for j,lab in enumerate(['Genes','62 pathways','62 components']):
        d.key(61.07+34.25*j,147.33,([V,M,PEACH][j],['o','s','^'][j],j!=0),lab,8.19,whisker=True)
    for i,mode in enumerate(['Q','QS']):
        ax=d.axis(28.81+73.21*i,157.72,69.71,19.09)
        order=['M','Whole','V','PR','LDM','DIC']
        for k,kind in enumerate(['Genes','Sig','PCA']):
            q=z[(z['mode']==mode)&(z.kind==kind)].set_index('source').loc[order]
            interval(ax,np.arange(6)+.252*(k-1),q['mean'],q.lo,q.hi,[V,M,PEACH][k],['o','s','^'][k],True,3.54,k!=0,cap=1.1)
        abline(ax)
        ax.set(xlim=(-.55,5.55),ylim=(-.017,.071),yticks=[] if i else [0,.03,.06],xticks=np.arange(6),
               xticklabels=['969','18,917','Choice','PRnet','LDM','DIC'])
        title(ax,'Over '+['QSAR','the ensemble'][i],8.26)
        ax.yaxis.set_major_formatter(fmt())
        if not i:d.txt(8.02,167.36,'Mean gain\nin AUROC',8.27,'center')
        else:unframe(ax,['left'])
        ax.axvline(1.5,c=GRID,lw=.58)
    d.save()


SCOPE=[('HepaRG','shared'),('MCF7','shared'),('HepaRG','single'),('MCF7','single')]
def fig23():
    d=Drawing('S23',188.34)
    a=ext_data(d,'a','stress_factor')
    b=ext_data(d,'b','stress_factor_contrasts','level==8 and contrast in ("drop_dual_assay","drop_dual_neither")')
    c=orig_data(d,'c','S23/b')
    z=orig_data(d,'d','S23/c')
    head(d,1,3.88,'a','ARE and MMP pathway effects relative to double negatives')
    for j,lab in enumerate(['All actives','Single positives']):
        smallkey(d,103.69+30.07*j,3.88,[V,M][j],lab,['o','s'][j],ls=['-','--'][j])
    for j,(cell,pop) in enumerate(SCOPE):
        x=16.93+39.58*j
        t=a[(a.context==cell)&(a.population==pop)&(a.negatives=='neither')]
        n=t.total.iloc[0]
        ax=d.axis(x,18.12,35.32,23.76)
        for k,tag in enumerate(['all','single']):
            q=t[t.positives==tag].sort_values('level')
            band(ax,np.arange(3),*triline(q,'rho'),[V,M][k],['o','s'][k],ls=['-','--'][k],ms=4.26,alpha=.24)
        abline(ax)
        ax.set(xlim=(-.14,2.14),xticks=[0,1,2],xticklabels=['1','10','100'],
               ylim=(-.72,1.06),yticks=[] if j else [-.5,0,.5,1])
        ax.yaxis.set_major_formatter(fmt(1))
        if j:unframe(ax,['left'])
        else:axes_labels(ax,None,'Spearman ρ')
        title(ax,CNAME[cell]+' (n = '+str(n)+')',8.26)
        if not j%2:
            d.txt(x+37.45,9.02,['Shared chemicals','Additional chemicals'][j//2],8.36,'center',bold=True)
            d.line(x,11.26,x+74.9,11.26,INK,.41)
    d.txt(94,49.97,'Concentration (approximately µM)',8.4,'center')
    head(d,1,57.6,'b','Effect of removing dual actives near 100 µM')
    for j,lab in enumerate(['All negatives per assay','Double negatives']):
        d.key(83.83+49.55*j,57.6,([PEACH,S][j],['D','o'][j],True),lab,8.04,whisker=True)
    for j,(cell,pop) in enumerate(SCOPE):
        ax=d.axis(16.93+39.58*j,62.83,35.32,10.84)
        for k,tag in enumerate(['drop_dual_assay','drop_dual_neither']):
            q=only(b,context=cell,population=pop,contrast=tag)
            xerr(ax,k,q,'change',[PEACH,S][k],marker=['D','o'][k],size=4.45,cap=1.33)
        abline(ax,0,True)
        ax.set(xlim=(-1.12,.086),xticks=[-1,-.5,0],yticks=[],ylim=(1.65,-.65))
        ax.xaxis.set_major_formatter(fmt(1));unframe(ax,['left'])
        if not j:d.txt(7.7,68.2,'Δρ',8.73,'center')
    head(d,1,84.02,'c','Resampling near 100 µM')
    for j,(col,lab) in enumerate([(PEACH,'Size matched'),(V,'Split controls')]):
        x=52.9+j*30.35
        d.rect(x,82.84,5.34,2.24,soft(col,.38),col,.48)
        d.txt(x+6.84,84.02,lab,8.1)
    d.line(115.86,84.02,122.09,84.02,K,.78,DASH)
    d.txt(123.5,84.02,'Single positives in a',8.1)
    for j,(cell,pop) in enumerate(SCOPE):
        ax=d.axis(16.93+39.58*j,89.58,35.32,20.58)
        t=c[(c.cell==cell)&(c.population==pop)]
        for k,check in enumerate(['matched_n','disjoint_negatives']):
            v=t[t.check==check].rho.values
            assert len(v)==2000
            val,bins=np.histogram(v,np.linspace(-.2,1.,41),density=True)
            assert val.max()<12.
            col=[PEACH,V][k]
            ax.stairs(val,bins,fill=True,color=col,alpha=.42,lw=0)
            ax.stairs(val,bins,fill=False,color=stroke(col),lw=.67)
        r=only(a,context=cell,population=pop,level=8,negatives='neither',positives='single')
        abline(ax,r.rho,True,K,.7)
        ax.set(xlim=(-.22,1.02),ylim=(0,12.05),yticks=[] if j else [0,4,8,12],xticks=[0,.5,1])
        ax.xaxis.set_major_formatter(fmt(1))
        if j:unframe(ax,['left'])
        else:axes_labels(ax,None,'Density')
    d.txt(94.16,118.16,'Spearman ρ',8.4,'center')
    head(d,1,125.29,'d','Marker expression near 100 µM')
    d.txt(106.14,125.29,'Coefficient (s.d.)',8.2,'right')
    norm=TwoSlopeNorm(0,-.7,2)
    scale(d,110.2,124.14,58.66,2.64,norm,'RdBu_r',[-.7,0,1,2],['−0.7','0','1','2'],vert=False)
    for j,(cell,pop) in enumerate(SCOPE):
        x=16.93+39.58*j
        t=z[(z.cell==cell)&(z.population==pop)]
        ax=d.axis(x,139.9,35.32,39.57)
        cols=list(itertools.product(['raw','joint','magnitude'],['AhR','ER','NRF2','ISR','p53']))
        mat=t.pivot(index=['adjustment','signature'],columns='endpoint',values='standard').loc[cols,['ARE','MMP','AhR','ERa']].values
        heat(ax,mat,-.7,2.,norm=norm,origin='upper')
        ax.set(xticks=range(1,5),xticklabels=['ARE','MMP','AhR','ERα'],yticks=[])
        ax.xaxis.tick_top();ax.tick_params(length=0,pad=2.82)
        title(ax,CNAME[cell]+' (n = '+str(t.n.iloc[0])+')',8.2)
        modelblocks(ax,[5,10])
        if not j:
            for i,(_,sig) in enumerate(cols):
                d.txt(x-1.57,139.9+(i+.5)*39.57/15,sig,8.,'right')
            for i,s in enumerate(['Raw','Joint','+ Mag.']):
                d.txt(3.17,139.9+(i+.5)*39.57/3,s,8.0,'center',rot=90,bold=True)
    d.txt(94,183.62,'Activity call',8.44,'center')
    d.save()


def fig24():
    d=Drawing('S24',185.27)
    a=orig_data(d,'a','S24/a')
    orig_data(d,'a_summary','S24/a_summary')
    b=ext_data(d,'b','ahr_comparison','complete and metric=="AUROC" and scope=="pooled" and arm=="increase"')
    c=orig_data(d,'c','S24/b')
    z=orig_data(d,'d','S24/c')
    t=orig_data(d,'e','S24/d')
    head(d,1,3.84,'a','Increase in $CYP1A1$ from the lowest to the highest level')
    for j,lab in enumerate(['AhR active','Inactive']):
        x=111.1+33.04*j
        d.line(x,3.84,x+6.42,3.84,[M,K][j],1.19,['-',DASH][j])
        d.txt(x+8.11,3.84,lab,8.25)
    scopes=[(cell,('both' if pop=='shared' else 'single')) for cell,pop in SCOPE]
    for j,(cell,pop) in enumerate(scopes):
        ax=d.axis(16.24+39.94*j,18.14,35.75,25.44)
        if not j%2:
            x=16.24+39.94*j
            d.txt(x+37.85,9.26,['Shared chemicals','Additional chemicals'][j//2],8.36,'center',bold=True)
            d.line(x,11.35,x+75.69,11.35,INK,.41)
        sub=a[(a.context==cell)&(a.subset==pop)]
        assert (sub.increase-sub.high+sub.low).abs().max()<1e-8
        for k,lab in enumerate([1,0]):
            v=np.sort(sub[sub.AhR==lab].increase.values)
            x=np.r_[-5,v,10];y=np.r_[np.linspace(100,0,len(v)+1),0]
            ax.step(x,y,where='post',color=[M,K][k],lw=1.05,ls=['-',DASH][k])
        abline(ax,0,True)
        ax.set(xlim=(-5,10),ylim=(-2,103),xticks=[-5,0,5,10],yticks=[] if j else [0,25,50,75,100])
        title(ax,CNAME[cell]+' (n = '+comma(len(sub))+')',8.29)
        if j:unframe(ax,['left'])
        else:axes_labels(ax,None,'Above cutoff (%)')
    d.txt(94.13,51.85,'Cutoff for the change in log₂ expression',8.44,'center')
    head(d,1,59.12,'b','Ranking AhR activity')
    head(d,87.65,59.12,'c','Response variation')
    for j,lab in enumerate(['Any rise','Size of increase']):
        d.key(30.83+23.78*j,65.93,([Q,M][j],['s','o'][j],j==1),lab,8.02,whisker=True)
    d.key(113.86,65.93,(K,'D',True),'Target',8.06)
    d.key(131.48,65.93,(V,'o',True),'Candidate genes',8.06,whisker=True)
    ax=d.axis(31.77,70.57,50.82,25.43)
    for j,(cell,pop) in enumerate(scopes+[(c,'novel') for c in CT]):
        q=only(b,context=cell,subset={'both':'both','single':'additional','novel':'novel'}[pop])
        for k,ms in enumerate(['baseline','score']):
            xerr(ax,j+(k-.5)*.393,q,ms,[Q,M][k],marker=['s','o'][k],size=3.58,fill=k==1,cap=1.18)
        d.txt(29.83,70.57+(j+.5)*25.43/6,CNAME[cell],8.05,'right')
        if not j%2:d.txt(1.54,70.57+(j+1)*25.43/6,['Shared','Additional','New group'][j//2],8.06,bold=True)
    for s in [1.5,3.5]:ax.axhline(s,c=GRID,lw=.55)
    abline(ax,.5,True)
    ax.set(ylim=(5.5,-.5),yticks=[],xlim=(.32,1.),xticks=[.4,.6,.8,1])
    unframe(ax,['left']);axes_labels(ax,'AUROC')
    for i,cell in enumerate(CT):
        ax=d.axis(103.47+i*36.64,75.02,31.89,20.98)
        r=c[c.context==cell].reset_index(drop=True)
        interval(ax,r.median_sd,np.arange(4)+.17,r.min_sd,r.max_sd,V,'o',False,4.17)
        ax.plot(r.target_sd,np.arange(4)-.17,marker='D',mfc=K,mec=K,mew=.39,ms=3.94,ls='none')
        ax.set(ylim=(3.5,-.5),yticks=[] if i else range(4),xticks=[.5,1,1.5],xlim=(.216,1.848))
        if not i:ax.set_yticklabels(['$'+g+'$' for g in r.gene])
        unframe(ax,['left']);ax.tick_params(axis='y',length=0,pad=2.36)
        title(ax,CNAME[cell],8.31)
    d.txt(137.1,104.35,'Response s.d. (log₂)',8.42,'center')
    head(d,1,111.23,'d','Random four-gene panels')
    d.key(62.97,111.23,(K,'D',True),'AhR panel',8.15)
    for j,lab in enumerate(['Basal abundance','Response s.d.']):
        x=86.64+44.41*j
        d.rect(x,109.92,5.33,2.51,soft([V,PEACH][j],.44),stroke([V,PEACH][j]),.46)
        d.txt(x+6.79,111.23,lab,8.13)
    for j,(cell,pop) in enumerate(scopes):
        ax=d.axis(16.24+39.94*j,122.89,35.75,17.45)
        r=z[(z.context==cell)&(z.subset==pop)]
        for k,ctrl in enumerate(['basal','variable']):
            v=r[r.control==ctrl].gain.values
            assert len(v)==1000
            assert v.min()>=-.115 and v.max()<=.18
            box(ax,v,k,[V,PEACH][k],False,.5,alpha=.53,outliers=True)
        assert r.set_gain.max()-r.set_gain.min()<1e-8
        ax.plot(r.set_gain.mean(),.5,marker='D',mfc=K,mec=K,mew=.39,ms=4.03,ls='none')
        abline(ax,0,True)
        ax.set(ylim=(1.53,-.53),yticks=[],xlim=(-.115,.18),xticks=[-.1,0,.1])
        ax.xaxis.set_major_formatter(fmt(1))
        unframe(ax,['left'])
        title(ax,CNAME[cell]+[' shared',' additional'][j//2],8.24)
    d.txt(94.,148.54,'AUROC gain over QSAR',8.46,'center')
    head(d,1,155.58,'e','Within-plate pairs')
    d.key(45.81,155.58,(M,'o',True),'Same plates',8.12,whisker=True)
    d.key(77.85,155.58,(V,'s',False),'Same plates and fold',8.12,whisker=True)
    for j,arm in enumerate(['programme','Qplus','QSplus']):
        ax=d.axis(32.38+48.32*j,165.48,42.39,12.48)
        for k,(cell,pop) in enumerate(scopes):
            for g,tag in enumerate(['plate','plate_fold']):
                r=only(t,context=cell,subset=pop,matching=tag,arm=arm)
                val=[r.estimate,r.lo,r.hi] if not j else triline(r,'gain')
                interval(ax,val[0],k+(g-.5)*.413,*val[1:],[M,V][g],['o','s'][g],False,3.12,g==0,cap=1.0)
        ax.set(ylim=(3.5,-.5),yticks=[] if j else range(4),xlim=(-.042,2.58) if not j else (-.16,.369),
               xticks=[0,1,2] if not j else [-.1,0,.1,.2,.3])
        if j:ax.xaxis.set_major_formatter(fmt(1))
        if not j:ax.set_yticklabels([CNAME[c]+' '+['shared','additional'][k//2] for k,(c,p) in enumerate(scopes)])
        ax.tick_params(axis='y',length=0,pad=2.81)
        unframe(ax,['left']);abline(ax,0,True)
        title(ax,['Expression (log₂)','Gain over QSAR','Gain over ensemble'][j],8.27)
    d.save()

