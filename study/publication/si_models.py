"""Structural comparators, response learners, transfer and sensitivity to compound allocation."""
from plot import *

def gain_label(change):
    # Same number of decimal places for all cells. Never print a signed zero.
    return '0.000' if abs(change) < 0.0005 else nice(change, 3, plus=True)

TASKIDX=pd.MultiIndex.from_product([CT,EP])
def fig6():
    d=Drawing('S6',203.5)
    a=orig_data(d,'a','S6/a')
    b=orig_data(d,'b','S6/b')
    c=orig_data(d,'c','S6/c')
    head(d,1,3.8,'a','Discrimination in held-out chemicals')
    d.txt(108.9,3.8,'AUROC',8.27,'right')
    cmap=colours(['#F4AD82','#FFF9EE','#F3F6F7','#AFE2DE','#61B0AE','#397894','#143B60'])
    # A fixed colour scale shows performance from 0.40 through 0.90.
    rows=a[['panel','label']].drop_duplicates()
    matrix=a.pivot(index=['panel','label'],columns=['cohort','endpoint'],values='auc')
    q=matrix.reindex(index=pd.MultiIndex.from_frame(rows),columns=TASKIDX).to_numpy()
    assert q.shape==(33,12) and q.min()>.4 and q.max()<.9
    x0,x1=48.9,173.1
    y0,dy=21.3,3.99
    ax=d.axis(x0,y0,x1-x0,dy*len(q))
    norm=heat(ax,q,.4,.9,cmap,origin='upper')
    ax.set(xticks=[],yticks=[])
    labelheat(ax,q,norm,cmap,lambda v:nice(v),8.0)
    modelblocks(ax,[6],True)
    for j,cname in enumerate(CT):
        d.txt(x0+(j+.5)*(x1-x0)/2,11.9,CNAME[cname],8.56,'center',bold=True)
        for i,e in enumerate(EP):
            d.txt(x0+(6*j+i+.5)*(x1-x0)/12,17.81,EN[e],8.12,'center')
    for i,row in enumerate(rows.itertuples()):
        if not i or row.panel!=rows.iloc[i-1].panel:
            if i:ax.axhline(i+.5,color=WHITE,lw=1.16)
            d.txt(1,y0+dy*(i+.49),{'RNA training':'RNA fit','Structure':'Structure','Measured':'Measured'}.get(row.panel,row.panel),8.0,col=S,bold=True)
        label={'DeepICER + adapter':'DeepICER + fit','PRnet + adapter':'PRnet + fit','LDM + adapter':'LDM + fit',
               'Selected prediction':'Selected RNA','CellGemma + LoRA':'CellGemma LoRA','Extended ensemble':'Extended stack'}.get(row.label,row.label)
        d.txt(47.43,y0+dy*(i+.5),label,8,'right')
    scale(d,113.2,1.12,55.2,2.5,norm,cmap,[.4,.5,.6,.7,.8,.9],vert=False)
    head(d,1,160.1,'b','Selected structure model')
    head(d,93.5,160.1,'c','Selected expression model')
    for j,(tab,ks,names,marks) in enumerate([
          (b,['LR','SVM','RF','DMP'],['Logistic','SVM','RF','D-MPNN'],[(Q,'o',False),(PEACH,'^',True),(S,'s',True),('#516C4B','D',False)]),
          (c,['PR','LDM'],['PRnet','LDM'],[(V,'D',False),(BLUE,'o',True)])]):
        x=12.4+91.4*j
        for i,(name,mark) in enumerate(zip(names,marks)):
            xx=([3.4,25.6,44.1,58.3] if not j else [105.1,133.5])[i]
            d.key(xx,166.82,mark,name,8.08)
        ax=d.axis(x,171.2,69.1,16.9)
        idx=np.arange(12); xx=idx+(idx>=6)*.55
        ids=tab.pivot(index=['cohort','endpoint'],columns='outer',values='selected').reindex(TASKIDX)
        assert ids.shape==(12,5) and list(ids.columns)==[1,2,3,4,5] and ids.isin(ks).all().all()
        for k in [1,3,5]:ax.axhspan(k-.5,k+.5,fc='#F2F5F7',lw=0,zorder=0)
        for code,(col,mk,fill) in zip(ks,marks):
            ii,jj=np.where(ids.to_numpy()==code)
            ax.plot(xx[ii],jj+1,ls='none',marker=mk,ms=5.04,mec=stroke(col),mfc=col if fill else WHITE,mew=.4 if fill else .86)
        ax.axvline(5.77,color=WHITE,lw=2.16)
        ax.set(ylim=(5.5,.5),xlim=(-.65,12.2),xticks=[],yticks=[1,2,3,4,5])
        ax.tick_params(axis='y',pad=2.52,length=0)
        unframe(ax)
        d.txt(x-7.29,179.65,'Outer fold',8.0,'center',rot=90)
        for i,cell in enumerate(CT):
            d.txt(x+(.24+i*.52)*69.1,200.40,CNAME[cell],8.08,'center')
            for k,e in enumerate(EP):
                d.txt(x+(i*6.55+k+.65)*69.1/12.85,193.48,EN[e],8,'center',rot=73)
    d.save()

def fig7():
    d=Drawing('S7',172.1)
    a=orig_data(d,'a','S7/a')
    t=orig_data(d,'bc','S7/bc')
    head(d,1,3.8,'a','Calibration in outer test folds')
    for j,(k,name) in enumerate([('Q','QSAR'),('V','+ predicted'),('M','+ measured')]):
        c,mk,fill=ST[k]
        smallkey(d,[85.,108.,141.][j],3.8,c,name,mk,ls=[':','--','-'][j],fill=fill)
    for i,cell in enumerate(CT):
        for j,e in enumerate(EP):
            ax=d.axis(16.45+26.53*j,16.2+31.55*i,22.8,22.8)
            ax.plot([0,.71],[0,.71],color='#919DA3',lw=.55,ls=DASH,zorder=1)
            for k,ls in zip(['Q','V','M'],[':','--','-']):
                z=a[(a.cohort==cell)&(a.endpoint==e)&(a.method==k)].sort_values('bin')
                c,mk,fill=ST[k]
                ax.plot(z.predicted,z.observed,marker=mk,c=c,ls=ls,ms=3.75,mec=stroke(c),mfc=c if fill else WHITE,
                        mew=.44 if fill else .7,lw=.86,alpha=.91)
            ax.set(xlim=(-.022,.712),ylim=(-.022,.712),xticks=[0,.3,.6],yticks=[] if j else [0,.3,.6])
            for axis in (ax.yaxis,ax.xaxis):axis.set_major_formatter(fmt(1))
            if not i:title(ax,EN[e],8.32)
            if not j:axes_labels(ax,None,CNAME[cell])
    d.txt(93.3,81.1,'Predicted probability',8.7,'center')
    d.txt(1.96,43.3,'Observed fraction',8.65,'center',rot=90)
    head(d,1,91,'b','Average precision')
    head(d,94.8,91,'c','Brier score')
    d.key(54,98.0,'V','+ predicted RNA',8.2,whisker=True)
    d.key(99,98.0,'M','+ measured RNA',8.2,whisker=True)
    for j,(field,span,ticks,x,lab) in enumerate([('ap_diff',(-.057,.248),[-.05,0,.05,.1,.15,.2],21.92,'Change in average precision'),
                                               ('brier_diff',(-.040,.013),[-.04,-.03,-.02,-.01,0,.01],106.54,'Change in Brier score')]):
        ax=d.axis(x,103.22,65.2,55.45)
        abline(ax,0,True)
        for row,(cell,e) in enumerate(TASKIDX):
            y=row+(row>=6)*.72
            for k,method in enumerate(['V','M']):
                r=only(t,cohort=cell,endpoint=e,method=method)
                col,mk,fill=ST[method]
                xerr(ax,y+(k-.5)*.41,r,field,col,marker=mk,fill=fill,size=4.0,cap=1.18)
        ax.set(ylim=(12.38,-.6),xlim=span,yticks=np.arange(12)+(np.arange(12)>=6)*.72,
               yticklabels=tasknames(),xticks=ticks)
        ax.tick_params(axis='y',pad=3.4,length=0)
        unframe(ax,['left'])
        ax.xaxis.set_major_formatter(fmt(2))
        axes_labels(ax,lab)
        for i,c in enumerate(CT):
            if not j:d.txt(2.48,116.45+28.65*i,CNAME[c],8.18,'center',rot=90,bold=True)
        ax.axhline(5.86,color=GRID,lw=.55)
    d.save()


def fig8():
    d=Drawing('S8',184.7)
    a=orig_data(d,'a','S8/a')
    b=orig_data(d,'b','S8/b')
    m=orig_data(d,'b_means','S8/b_means')
    c=orig_data(d,'c','S8/c')
    head(d,1,3.58,'a','What does predicted RNA add beyond its inputs?')
    d.key(117,3.58,'QS','Input',8.2,whisker=True)
    d.key(139.,3.58,'V','Predicted RNA',8.2,whisker=True)
    for x,lab in [(1,'Predictor'),(32.75,'Input')]:d.label(x,12.25,lab,8.32)
    for i,(x,lab) in enumerate([(63.75,'Added to QSAR'),(120.42,'Added to QSAR with input')]):
        ax=d.axis(x,17,50.05,36.8)
        for j,model in enumerate(a.model.unique()):
            if not i:
                feat=only(a,model=model,comparison='control').feature
                d.txt(1,17+(j+.5)*4.6,model,8)
                d.txt(32.75,17+(j+.5)*4.6,feat.replace(', ',' ').replace(' bits',''),8)
            for k,what in enumerate(['conditional'] if i else ['control','response']):
                z=only(a,model=model,comparison=what)
                col,mark,fill=ST['QS' if what=='control' else 'V']
                xerr(ax,j+(0 if i else (k-.5)*.43),z,'mean',col,1,mark,fill=fill,size=3.72,cap=1.18)
        abline(ax,0,True)
        ax.set(ylim=(7.5,-.5),yticks=[],xlim=(-.026,.032),xticks=[-.02,-.01,0,.01,.02,.03])
        ax.xaxis.set_major_formatter(fmt())
        unframe(ax,['left']);title(ax,lab,8.35,pad=5,bold=True)
        axes_labels(ax,'Mean change in AUROC')
    head(d,1,72.2,'b','Classifier selection')
    for i,(col,mark,txt) in enumerate([(H,'o','HepaRG'),(F,'s','MCF-7'),(K,'D','Task mean and 95% CI')]):
        d.key(66.+28.6*i,72.2,(col,mark,True),txt,8.18,whisker=i==2)
    for i,(tag,label) in enumerate([('V','Two predictors'),('V3','Three predictors'),('M','Measured RNA')]):
        ax=d.axis(15.82+54.06*i,84.48,44.35,33.6)
        abline(ax)
        for row in b[b.method==tag].itertuples():
            col,mk=(H,'o') if row.cell=='HepaRG' else (F,'s')
            ax.plot([0,1],[row.logistic,row.tuned],marker=mk,c=col,ms=3.36,mew=.39,mec=stroke(col),lw=.61,alpha=.8)
        for j,pref in enumerate(['','Flex']):
            row=only(m,arm='Q+*'+pref+tag)
            yerr(ax,(-.155 if j==0 else 1.155),row,'mean',K,1,'D',size=4.3,cap=1.55)
        ax.set(xlim=(-.39,1.39),ylim=(-.081,.113),xticks=[0,1],xticklabels=['Logistic','Selected'],
               yticks=[] if i else [-.05,0,.05,.10])
        if i:unframe(ax,['left'])
        else:axes_labels(ax,None,'Change in AUROC')
        ax.yaxis.set_major_formatter(fmt())
        title(ax,label)
    head(d,1,131.38,'c','Combining similarities with the fingerprint kernel')
    d.txt(134,131.38,'Mean change in AUROC',8.1,'center')
    cmap='RdBu'
    norm=Normalize(-.06,.06)
    titles=c.kernel.unique()
    for j,base in enumerate(['SVM','QS']):
        x=40.2+52.6*j
        ax=d.axis(x,148.42,50.3,33.4)
        tmp=c[c.baseline==base].pivot(index='kernel',columns='method',values='mean').reindex(index=titles,columns=['Mix','Bal']).values
        heat(ax,tmp,-.06,.06,cmap,norm=norm,origin='upper')
        modelblocks(ax,[2,4,6])
        labelheat(ax,tmp,norm,cmap,gain_label)
        ax.set(xticks=[1,2],xticklabels=['Cosine','Trace scaled'],yticks=[] if j else range(1,8))
        if not j:ax.set_yticklabels(titles)
        ax.xaxis.tick_top();ax.tick_params(length=0,pad=2.6)
        title(ax,['Tanimoto SVM','Structural ensemble'][j],8.3,bold=True,pad=3.5)
    scale(d,151.5,149.3,3.2,31.6,norm,cmap,[-.06,-.03,0,.03,.06],labels=['−0.06','−0.03','0','0.03','0.06'])
    d.save()

def fig9():
    d=Drawing('S9',165.25)
    a=orig_data(d,'a','S9/a')
    b=orig_data(d,'b','S9/b')
    orig_data(d,'b_assay','S9/b_assay')
    head(d,1,3.65,'a','A retained classifier versus a logistic refit')
    d.key(111,3.65,'H','HepaRG',8.18)
    d.key(141,3.65,'F','MCF-7',8.18)
    models=['PRnet','LDM','DeepICER']
    for i,(loss,tag) in enumerate([('Joint','Joint loss'),('Label','Labels only')]):
        for j,m in enumerate(models):
            z=a[(a.model==m)&(a.loss==loss)]
            ax=d.axis(24.8+j*49.87,14.48+i*43.12,36.98,36.98)
            ax.plot([-.075,.047],[-.075,.047],ls=DASH,lw=.63,c=Q)
            abline(ax,0,False,GRID,ls='-');abline(ax,0,True,GRID,ls='-')
            for k,cell in enumerate(CT):
                zz=z[z.cell==cell]
                assert len(zz)==6
                col,mk,fill=ST[['H','F'][k]]
                ax.scatter(zz.refit_gain,zz.trained_gain,marker=mk,facecolor=col if fill else WHITE,
                           edgecolor=stroke(col),s=19,lw=.42 if fill else .73,zorder=3,alpha=.85)
            ax.set(xlim=(-.075,.047),ylim=(-.075,.047),xticks=[-.06,-.03,0,.03] if i else [],yticks=[-.06,-.03,0,.03] if not j else [])
            if not i:title(ax,m,8.66)
            if j:unframe(ax,['left'])
            else:d.txt(2.4,32.97+i*43.12,tag,8.35,'center',rot=90,bold=True)
            ax.xaxis.set_major_formatter(fmt());ax.yaxis.set_major_formatter(fmt())
    d.txt(7.38,54.2,'AUROC gain with retained classifier',8.56,'center',rot=90)
    d.txt(93.24,104.,'AUROC gain with logistic refit',8.65,'center')
    head(d,1,113.15,'b','Retained classifier versus three controls')
    for j,(k,t) in enumerate([('Q','QSAR'),('QS','Ensemble')]):d.key(111+30*j,113.15,k,t,8.2,whisker=True)
    for j,name in enumerate(['Logistic refit','Head on frozen RNA','MLP on fingerprints']):
        ax=d.axis(36.1+46.8*j,125.72,41.75,26.2)
        abline(ax,0,True)
        for i,(loss,tag) in enumerate([('Joint','Joint loss'),('Label','Labels only')]):
            for k,m in enumerate(models):
                y=i*3.6+k
                for off,base in enumerate(['Q','QS']):
                    row=only(b,model=m,base=base,loss=loss,control=j)
                    col,mk,fill=[(Q,'s',False),(S,'s',True)][off]
                    xerr(ax,y+(off-.5)*.41,row,'mean',col,marker=mk,fill=fill,size=3.65,cap=1.03)
            if not j:d.txt(6.1,131.73+14.32*i,tag.replace(' ','\n'),8,'center',bold=True)
        ax.set(ylim=(6.1,-.5),xlim=(-.0275,.029),xticks=[-.02,0,.02],yticks=[] if j else [0,1,2,3.6,4.6,5.6])
        if not j:ax.set_yticklabels(models*2)
        ax.axhline(2.8,lw=.6,c=GRID)
        ax.tick_params(axis='y',length=0,pad=2.9)
        unframe(ax,['left']);ax.xaxis.set_major_formatter(fmt())
        title(ax,name,8.25)
    d.txt(104,161.25,'Mean AUROC difference',8.66,'center')
    d.save()


def fig10():
    d=Drawing('S10',166.9)
    a=orig_data(d,'a','S10/a')
    b=orig_data(d,'b','S10/b')
    c=orig_data(d,'c','S10/c')
    t=orig_data(d,'d','S10/d')
    orig_data(d,'d_assay','S10/d_assay')
    head(d,1,3.75,'a','Variation across chemicals')
    head(d,76.43,3.75,'b','Repeated draws after centring')
    methods=['PR','LDM','DIC','M']
    ax=d.axis(21.15,17.14,47.16,32.25)
    for j,(cell,col,mk,ls) in enumerate(zip(CT,[H,F],['o','s'],['-','--'])):
        smallkey(d,31.5+j*22.15,10.76,col,CNAME[cell],mk,ls)
        q=a[a.cell==cell].set_index('method').loc[methods]
        for k,x in enumerate(q.fraction*100):
            yy=k+(j-.5)*.43
            ax.plot(x,yy,marker=mk,mfc=col,mec=stroke(col),mew=.38,ms=4.3)
            ax.text(x*(1.19 if x<6 else .83),yy,nice(x,2 if x<6 else 1),ha='left' if x<6 else 'right',va='center',fontsize=8)
    ax.set_xscale('log')
    ax.set(yticks=range(4),yticklabels=list(map(mod,methods)),ylim=(3.51,-.51),xlim=(.46,124),
           xticks=[.5,1,2,5,10,20,50,100],xticklabels=['0.5','1','2','5','10','20','50','100'])
    ax.minorticks_off()
    axes_labels(ax,'Sum of squares retained (%)')
    for i,m in enumerate(['PR','LDM']):
        ax=d.axis(91.08+43.56*i,17.14,36.96,32.25)
        for j,(cell,col,mk,ls) in enumerate(zip(CT,[H,F],['o','s'],['-','--'])):
            q=b[(b.model==m)&(b.cell==cell)].sort_values('draws')
            band(ax,np.arange(4)+(j-.5)*.09,*[(1-q['centered_'+field])*1e4 for field in ['median','q3','q1']],
                 c=col,marker=mk,ls=ls,alpha=.23)
        title(ax,mod(m))
        ax.set(xlim=(-.26,3.26),xticks=range(4),xticklabels=q.draws,ylim=(-.01,8 if i else 1.32),
               yticks=[0,2,4,6,8] if i else [0,.3,.6,.9,1.2])
        axes_labels(ax,'Draws per profile',None if i else 'Cosine distance × 10⁴')
    head(d,1,68.01,'c','Change in AUROC with the number of simulation draws')
    for i,e in enumerate(EP):
        ax=d.axis(15+26.58*i,80.65,23.42,26.96)
        abline(ax)
        for j,(cell,col,mk,ls) in enumerate(zip(CT,[H,F],['o','s'],['-','--'])):
            q=c[(c.cohort==cell)&(c.endpoint==e)].sort_values('draws')
            x=np.log2(q.draws/4)
            ax.plot(x,q.gain,c=col,marker=mk,ls=ls,ms=3.38,mec=stroke(col),mew=.32,lw=.86)
        ax.set(xlim=(-.36,5.42),xticks=[0,2,5],xticklabels=['4','16','128'],ylim=(-.012,.03),yticks=[] if i else [-.01,0,.01,.02,.03])
        if i:unframe(ax,['left'])
        else:axes_labels(ax,None,'Change in AUROC')
        ax.yaxis.set_major_formatter(fmt())
        title(ax,EN[e])
    d.txt(93,116.26,'Draws per profile',8.52,'center')
    head(d,1,125.07,'d','Subtracting the mean training profile')
    d.key(101,125.07,'B','Original',8.2)
    d.key(134.5,125.07,'A','Centred',8.2)
    for ii,(f,lab,scale,span,ticks) in enumerate([('rho','Spearman ρ',1,(-.028,.022),[-.02,0,.02]),
                                  ('id','Identification (%)',100,(49.72,53.53),[50,51,52,53]),
                                  ('mean_auroc_gain','Mean change in AUROC',1,(-.0047,.0178),[0,.005,.01,.015])]):
        ax=d.axis(36.21+47.09*ii,136.91,40.19,22.5)
        for j,(cell,col) in enumerate(zip(CT,[H,F])):
            for k,m in enumerate(methods[:3]):
                q=t[(t.cell==cell)&(t.model==m)].sort_values('centered')
                x=q[f].to_numpy()*scale
                y=3.6*j+k
                ax.plot(x,[y]*2,c=stroke(col),lw=.83)
                for l in [0,1]:
                    ax.plot(x[l],y,marker='o',mfc=col if l else WHITE,mec=stroke(col),ms=4.27 if not l else 3.84,mew=.71 if not l else .39)
            if not ii:d.txt(3.56,142.08+12.3*j,CNAME[cell],8.0,'center',bold=True,rot=90,col=stroke(col))
        abline(ax,50 if ii==1 else 0,True)
        ax.set(ylim=(6.07,-.54),yticks=[] if ii else [0,1,2,3.6,4.6,5.6],xlim=span,xticks=ticks)
        if not ii:ax.set_yticklabels(list(map(mod,methods[:3]))*2)
        ax.axhline(2.8,c=GRID,lw=.46)
        if ii!=1:ax.xaxis.set_major_formatter(fmt(2 if not ii else 3))
        ax.tick_params(axis='y',length=0,pad=3.2)
        unframe(ax,['left']);title(ax,lab,8.36)
    d.save()


def fig11():
    d=Drawing('S11',185.2)
    a=orig_data(d,'a','S11/a')
    b=orig_data(d,'b','S11/b')
    orig_data(d,'b_conditional','S11/b_conditional')
    c=orig_data(d,'c','S11/c')
    orig_data(d,'c_summary','S11/c_summary')
    t=orig_data(d,'d','S11/d')
    v=orig_data(d,'e','S11/e')
    u=orig_data(d,'e_summary','S11/e_summary')
    orig_data(d,'e_paired','S11/e_paired')
    head(d,1,3.62,'a','Concentration and pooling')
    head(d,87.6,3.62,'b','Response summaries')
    d.key(32.65,11.08,'V','Predicted',8.2,whisker=True)
    d.key(57.3,11.08,'M','Measured',8.2,whisker=True)
    ax=d.axis(23.93,16.62,54.22,33.85)
    for j,key in enumerate(['V','M']):
        z=a[a.arm.str.endswith(key)]
        col,mk,fill=ST[key]
        for i,row in enumerate(z.to_dict('records')):
            xerr(ax,i+(j-.5)*.36,row,'mean',col,marker=mk,fill=fill,size=4,cap=1.18)
    abline(ax,0,True)
    ax.set(yticks=range(6),yticklabels=['Low','Middle','High','Mean of 3','Mean of 8','All 3 joined'],ylim=(5.5,-.5),xlim=(-.011,.057),xticks=[0,.02,.04])
    ax.tick_params(axis='y',length=0,pad=3)
    unframe(ax,['left']);ax.xaxis.set_major_formatter(fmt())
    axes_labels(ax,'Mean change in AUROC')
    ax=d.axis(122.8,11.06,48,39.41)
    for i,row in enumerate(b.to_dict('records')):
        xerr(ax,i,row,'mean',S if i<6 else M if i==6 else W,marker='s' if i<6 else 'o' if i==6 else '^',cap=1.4)
    ax.set(yticks=range(8),yticklabels=b.label,ylim=(7.5,-.5),xticks=[0,.02,.04,.06,.08],xlim=(-.015,.088))
    abline(ax,0,True);unframe(ax,['left'])
    ax.tick_params(axis='y',length=0,pad=2.58)
    ax.xaxis.set_major_formatter(fmt());axes_labels(ax,'Mean change in AUROC')
    head(d,1,69.75,'c','Sets of 969 genes')
    for j,(col,label) in enumerate([(V,'Disjoint sets'),(PEACH,'Matched abundance')]):
        xx=[49.4,85.29][j]
        d.rect(xx,68.5,3.12,2.42,soft(col,.75),DIM,.47)
        d.txt(xx+4.85,69.75,label,8.12)
    d.key(135.7,69.75,(M,'D',True),'Landmarks',8.12)
    for i,cell in enumerate(CT):
        ax=d.axis(15.9+i*81.96,81.8,73.4,29.8)
        for j,e in enumerate(EP):
            w=c[(c.cohort==cell)&(c.endpoint==e)]
            for k,method,col,dx in [(0,'Disjoint',V,-.193),(1,'Abundance',PEACH,.193)]:
                vals=w[w.method==method].gain
                assert len(vals)==[18,20][k]
                box(ax,vals,j+dx,col,width=.32,outliers=True,alpha=.72)
            ax.plot(j,only(w,method='Landmark').gain,marker='D',ms=4.68,mfc=M,mec=WHITE,mew=.5,zorder=6)
        ax.set(ylim=(-.046,.114),xlim=(-.57,5.57),xticks=range(6),xticklabels=[EN[e] for e in EP],
               yticks=[-.04,0,.04,.08] if not i else [])
        abline(ax);title(ax,CNAME[cell])
        ax.yaxis.set_major_formatter(fmt())
        if i:unframe(ax,['left'])
        else:axes_labels(ax,None,'Change in AUROC')
    head(d,1,124.83,'d','Expanding the measured panel')
    head(d,89.9,124.83,'e','From 969 to 18,917 genes')
    for j,(label,col,mk) in enumerate([('Fixed',M,'o'),('Scaled',PEACH,'s')]):
        smallkey(d,24+j*26.3,132.,col,label,mk,ls='-' if not j else '--')
    ax=d.axis(15.7,138.74,63.85,31.93)
    for j,(method,col,mk) in enumerate([('Fixed',M,'o'),('Scaled',PEACH,'s')]):
        t1=t.query('subset=="all" and reference=="Q"')
        z=t1[t1.method.isin(['Disjoint',method])].sort_values('genes')
        x=np.log2(z.genes.values/969)
        band(ax,x[:-1],z['mean'].iloc[:-1],z.lo.iloc[:-1],z.hi.iloc[:-1],col,mk,ls='-' if not j else '--',alpha=.2)
        v1=z.iloc[-1]
        interval(ax,5.2+j*.18,v1['mean'],v1.lo,v1.hi,col,mk,size=3.5)
    ax.set(xticks=[0,1,np.log2(6),np.log2(18),5.3],xticklabels=['969','1,938','5,814','17,442','All'],xlim=(-.28,5.68),ylim=(0,.074),yticks=[0,.02,.04,.06])
    ax.yaxis.set_major_formatter(fmt())
    axes_labels(ax,'Panel size (genes)','Mean change in AUROC')
    for j,(col,lab,mk) in enumerate([(H,'HepaRG','o'),(F,'MCF-7','s'),(K,'Mean','D')]):
        d.key([106.1,129.3,150.7][j],132.,(col,mk,True),lab,8.05,whisker=(j==2))
    ax=d.axis(104.88,138.74,66.12,31.93)
    methods=['1-NN','Ridge','Imputed','Measured']
    abline(ax)
    for i,m in enumerate(methods):
        row=only(u,method=m)
        for j,cell in enumerate(CT):
            q=v[(v.cell==cell)&(v.method==m)]
            col=[H,F][j]
            ax.scatter(i+(j-.5)*.42+vary(6,.035),q.change,marker=['o','s'][j],s=13.5,c=col,alpha=.78,lw=.39,edgecolor=stroke(col))
        yerr(ax,i,row,'mean',K,marker='D',size=4,cap=1.8)
    row=only(u,method='Measured minus imputed')
    ax.plot([2,2,3,3],[.042,.046,.046,.042],color=DIM,lw=.58)
    ax.text(2.5,.048,nice(row['mean'],3,True),fontsize=8,ha='center',va='bottom')
    ax.set(xlim=(-.47,3.56),ylim=(-.028,.065),yticks=[-.02,0,.02,.04,.06],xticks=range(4),xticklabels=methods)
    ax.yaxis.set_major_formatter(fmt());axes_labels(ax,'Source of additional values','Change in AUROC')
    d.save()


def fig12():
    d=Drawing('S12',185.85)
    t=orig_data(d,'a','S12/a')
    b=orig_data(d,'b','S12/b')
    c=orig_data(d,'c','S12/c')
    z=orig_data(d,'d','S12/d')
    head(d,1,3.8,'a','Across settings')
    head(d,91.45,3.8,'b','Duration and serum in MCF-7 cells')
    d.key(7.3,11.36,'QS','All 816',8.2,whisker=True)
    d.key(40,11.36,(PEACH,'o',True),'Aligned 700',8.2,whisker=True)
    methods=['PR','LDM','DIC','M','Whole']
    for j,(field,fact,span,ticks,ref,lab) in enumerate([('rho',1,(-.04,.73),[0,.3,.6],0,'Spearman ρ'),('id',100,(46,78.7),[50,60,70],50,'Identification (%)')]):
        ax=d.axis(22.86+33.34*j,25.23,30.38,30.8)
        for i,m in enumerate(methods):
            for k,subset in enumerate(['All','Aligned']):
                r=only(t,model=m,level='integrated',subset=subset)
                xerr(ax,i+(k-.5)*.354,r,field,[S,PEACH][k],fact,['s','o'][k],size=3.85,cap=1.27)
                assert (r[field+'_lo']*fact>span[0] and r[field+'_hi']*fact<span[1]),r.to_dict()
        ax.set(yticks=range(5) if not j else [],ylim=(4.5,-.5),xlim=span,xticks=ticks)
        if not j:ax.set_yticklabels(['PRnet','LDM','DeepICER','Measured','Broad'])
        ax.tick_params(axis='y',length=0,pad=3.7)
        unframe(ax,['left']);abline(ax,ref,True)
        if not j:ax.xaxis.set_major_formatter(fmt(1))
        title(ax,lab,8.26)
    d.txt(54.42,65.16,'Pooled response',8.48,'center')
    labels=['HI6','HI12','HI24','CS6','CS12','CS24']
    x0,y0,dx,dy=106.9,18.78,10.75,7.04
    d.rect(95.2,10.1,3.05,2.42,V)
    d.txt(99.79,11.35,'Identification (%)',8.1)
    d.rect(137,10.1,3.05,2.42,PEACH)
    d.txt(141.8,11.35,'Spearman ρ',8.1)
    for i,name in enumerate(labels):
        d.txt(x0-1.73,y0+(i+.5)*dy,name,8.12,'right')
        d.txt(x0+(i+.5)*dx,y0+6*dy+3.65,name,8.12,'center')
        for j in range(6):
            if i==j:
                d.txt(x0+(i+.5)*dx,y0+(i+.5)*dy,'–',8.15,'center')
                continue
            u=only(b,first=labels[min(i,j)],second=labels[max(i,j)])
            col=soft(PEACH,u.rho/.2) if i<j else soft(V,(u.id-.5)/.30)
            d.rect(x0+j*dx,y0+i*dy,dx,dy,col,WHITE,.55)
            d.txt(x0+(j+.5)*dx,y0+(i+.5)*dy,nice(u.rho,2) if i<j else nice(u.id*100,1),8,'center',texton(col))
    head(d,1,75.8,'c','Identification of 40 stocks at each concentration')
    for i,(col,tag,mk) in enumerate(zip([V,M,PEACH],['Low','Middle','High'],['o','s','^'])):
        d.key(106+i*24,75.8,(col,mk,True),tag,8.13,whisker=True)
    for j,(label,kind) in enumerate([('Time in HI serum','HI'),('Time in CS serum','CS'),('Serum at fixed time','matched')]):
        ax=d.axis(15+54.14*j,88.36,47.45,26.33)
        f=c[(c.kind=='time')&(c.medium_a==kind)] if j<2 else c[c.kind=='medium']
        for i,(lvl,col,mk) in enumerate(zip(['low','middle','high'],[V,M,PEACH],['o','s','^'])):
            q=f[f.level==lvl].sort_values(['hours_a','hours_b'])
            assert len(q)==3
            interval(ax,np.arange(3)+.214*(i-1),q.id*100,q.id_lo*100,q.id_hi*100,col,mk,size=4,cap=1.48)
        abline(ax,50)
        ax.set(xlim=(-.54,2.54),ylim=(37,84),yticks=[40,50,60,70,80] if not j else [],xticks=range(3),
               xticklabels=['6–12','6–24','12–24'] if j<2 else ['6','12','24'])
        if j:unframe(ax,['left'])
        title(ax,label)
        axes_labels(ax,'Time (h)' if j==2 else 'Times compared (h)','Identification (%)' if j==0 else None)
    head(d,1,134.8,'d','Both settings versus one')
    for i,(key,tag) in enumerate([('V','Predicted'),('M','Measured'),('W','Broad panel')]):
        d.key(67+33*i,134.8,key,tag,8.2,whisker=True)
    for j,(ref,lab) in enumerate([('H','HepaRG alone'),('F','MCF-7 alone'),('One','Training-selected setting')]):
        ax=d.axis(15+54.14*j,147.1,47.45,26.24)
        abline(ax,0,True)
        for i,e in enumerate(EP):
            for k,(arm,key) in enumerate([('V','V'),('M','M'),('Whole','W')]):
                r=only(z,endpoint=e,arm='Q+H'+arm+'+F'+arm,comparison=ref)
                col,mk,fill=ST[key]
                interval(ax,r.auc,i+(k-1)*.266,r.lo,r.hi,col,mk,vert=False,fill=fill,size=3.01,lw=.59,cap=.98)
        ax.set(yticks=range(6) if not j else [],ylim=(5.5,-.5),xticks=[-.1,0,.1,.2],xlim=(-.114,.246))
        if not j:ax.set_yticklabels([EN[e] for e in EP])
        ax.xaxis.set_major_formatter(fmt(1));ax.tick_params(axis='y',length=0,pad=3)
        unframe(ax,['left']);title(ax,lab,8.35);axes_labels(ax,'Change in AUROC')
    d.save()


def fig13():
    d=Drawing('S13',182.6)
    a=orig_data(d,'a','S13/a')
    b=orig_data(d,'b','S13/b')
    c=orig_data(d,'c','S13/c')
    s=orig_data(d,'d','S13/d')
    head(d,1,3.6,'a','Change in AUROC over QSAR across partitions')
    d.key(94.6,3.6,(K,'D',True),'Original',8.1)
    d.key(114.1,3.6,(Q,'o',True),'Reassigned',8.1)
    d.key(142.23,3.6,(W,'^',True),'Fingerprint',8.1)
    for j,(arm,col,label) in enumerate([('V',V,'Predicted RNA'),('M',M,'Measured RNA')]):
        ax=d.axis(15.82+80.38*j,15.3,75.19,30.28)
        for i,(cell,e) in enumerate(TASKIDX):
            z=a[(a.arm=='Q+'+('H' if cell=='HepaRG' else 'F')+arm)&(a.endpoint==e)]
            assert len(z)==5
            pos=i+.75*(i>=6)
            vals=z[z.scheme.isin(['r1','r2','r3'])].gain.values
            ax.plot([pos]*2,[min(vals),max(vals)],lw=.73,c=stroke(col))
            ax.scatter(pos+vary(3,.12),vals,c=col,edgecolor=stroke(col),s=11.45,linewidth=.36,zorder=3)
            ax.scatter(pos-.2,only(z,scheme='original').gain,c=K,marker='D',edgecolor=WHITE,linewidth=.37,s=17,zorder=5)
            ax.scatter(pos+.2,only(z,scheme='fp').gain,c=W,marker='^',edgecolor=WHITE,linewidth=.37,s=21,zorder=5)
        ax.set(xlim=(-.6,12.35),ylim=(-.054,.094),yticks=[] if j else [-.04,0,.04,.08],
            xticks=np.arange(12)+.75*(np.arange(12)>=6),xticklabels=tasknames())
        ax.tick_params(axis='x',labelrotation=64,pad=1.2)
        ax.yaxis.set_major_formatter(fmt())
        abline(ax)
        if not j:axes_labels(ax,None,'Change in AUROC')
        else:unframe(ax,['left'])
        title(ax,label,8.5)
        for i,cell in enumerate(CT):d.txt(34.35+80.38*j+39.26*i,57.39,CNAME[cell],8.08,'center')
    head(d,1,66.03,'b','Eligibility and label filters')
    cm='RdBu'
    norm=TwoSlopeNorm(0,-.08,.121)
    d.txt(132.,65.9,'AUROC change',8.03,'right')
    scale(d,136.6,63.92,33.1,2.44,norm,cm,[-.08,0,.12],['−0.08','0','0.12'],vert=False)
    names=['Original','Omit largest group','One SMILES','Replicates required','Concordant labels','Two doses']
    labs=['Original','Omit largest group','Single structure','≥2 replicates','Concordant calls','Two lower doses']
    for i,cell in enumerate(CT):d.txt(81.4+i*61.34,72.42,CNAME[cell],8.32,'center',bold=True)
    for j,(arm,col,lab) in enumerate([('V',V,'Predicted'),('M',M,'Measured')]):
        val=np.full((6,12),np.nan)
        for k,(cell,e) in enumerate(TASKIDX):
            q=b[(b.arm=='Q+'+('H' if cell=='HepaRG' else 'F')+arm)&(b.endpoint==e)]
            val[:,k]=q.set_index('scheme').gain.reindex(names)
        assert np.isfinite(val).sum()==62 and np.nanmax(val)<.121
        ax=d.axis(50.65,81.06+j*26.8,122.16,25.5)
        heat(ax,val,-.08,.121,cm,norm=norm,origin='upper')
        labelheat(ax,val,norm,cm,gain_label,8.0);modelblocks(ax,[6],True)
        ax.set(xticks=range(1,13) if not j else [],yticks=range(1,7),yticklabels=labs)
        d.txt(2.6,93.8+j*26.8,lab,8.2,'center',stroke(col),rot=90,bold=True)
        if not j:ax.set_xticklabels(tasknames())
        ax.xaxis.tick_top();ax.tick_params(length=0,pad=2.73)
    head(d,1,140.76,'c','DeepICER kernels in the ensemble')
    head(d,98.,140.76,'d','RNA versus graph features')
    for j,(method,label) in enumerate([('Mix','Cosine'),('Bal','Trace scaled')]):
        ax=d.axis(15.49+j*40.47,151.12,32.2,21.81)
        z=c[c.method==method]
        for k,(cell,col,mk) in enumerate(zip(CT,[H,F],['o','s'])):
            v=z[z.setting==cell]
            ax.scatter(v.graph_gain,v.response_gain,c=col,marker=mk,s=12.4,lw=.34,edgecolor=stroke(col),alpha=.74)
        ax.plot([-.048,.041],[-.048,.041],color=Q,lw=.57,ls=DASH)
        ax.set(xlim=(-.049,.041),ylim=(-.049,.041),xticks=[-.04,0,.04],yticks=[] if j else [-.04,0,.04])
        if not j:axes_labels(ax,None,'RNA gain')
        else:unframe(ax,['left'])
        ax.xaxis.set_major_formatter(fmt());ax.yaxis.set_major_formatter(fmt())
        title(ax,label,8.1)
    d.txt(51.6,180.28,'Graph gain',8.25,'center')
    for j,(cell,col,mk) in enumerate(zip(CT,[H,F],['o','s'])):d.key(63.9+18.5*j,140.7,(col,mk,True),CNAME[cell],8.0)
    order=['original','r1','r2','r3','fp','omit']
    ax=d.axis(123.2,151.49,48.88,21.44)
    abline(ax,0,True)
    for j,tag in enumerate(order):
        vals=[only(s,method=m,scheme=tag)['mean'] for m in ['Mix','Bal']]
        ax.plot(vals,[j,j],color=DIM,lw=.72)
        for k,(col,mk,label) in enumerate([(S,'o','Cosine'),(PEACH,'s','Scaled')]):
            ax.plot(vals[k],j,marker=mk,ms=3.7,mec=stroke(col),mfc=col,mew=.39)
            if not j:d.key(128.8+22.8*k,146.56,(col,mk,True),label,8.03)
    ax.set(ylim=(5.5,-.5),xlim=(-.001,.009),xticks=[0,.004,.008],yticks=range(6),yticklabels=['Original','Split 1','Split 2','Split 3','Fingerprint','Omit largest'])
    ax.tick_params(axis='y',length=0);ax.xaxis.set_major_formatter(fmt(3))
    unframe(ax,['left'])
    d.txt(146.4,180.28,'Mean AUROC difference',8.25,'center')
    d.save()


def fig14():
    d=Drawing('S14',188.28)
    lab=orig_data(d,'a','S14/a')
    z=orig_data(d,'b','S14/b')
    t=orig_data(d,'b_expression','S14/b_expression')
    c=orig_data(d,'c','S14/c')
    u=orig_data(d,'d','S14/d')
    head(d,1,3.55,'a','Coverage under input restrictions')
    d.txt(171.6,3.55,'Active / labelled',8.3,'right')
    pops=['exact','tsg','xpHepaRG','xpMCF7']
    for j,pop in enumerate(pops):
        y=15.1+4.41*j
        v=lab[lab.cohort==pop]
        n=v.total.iat[0]
        d.txt(1,y,['HepaRG at 10 µM and 24 h','HepaRG with KPGT','HepaRG with XPert inputs','MCF-7 with XPert inputs'][j],8.06)
        d.txt(54.85,y,comma(n),8.13,'right',S,bold=True)
        if not j:d.txt(54.85,9.7,'Total',8.14,'right',bold=True)
        for k,e in enumerate(EP):
            r=only(v,endpoint=e)
            x=67.32+k*19.11
            if not j:d.txt(x,9.7,EN[e],8.15,'center',bold=True)
            d.rect(x-9.45,y-2.06,18.91,4.04,soft(S,.115*r.n/n))
            d.txt(x,y,f'{r.positive} / {r.n}',8.01,'center')
    head(d,1,37.09,'b','Profile agreement and change in AUROC over the structural ensemble')
    d.txt(29.95,49.5,'Model',8.2,'right',bold=True)
    cmap='RdBu'
    nm=TwoSlopeNorm(0,-.15,.15)
    scale(d,129.6,39.67,37.15,2.6,nm,cmap,[-.15,0,.15],['−0.15','0','0.15'],vert=False)
    d.txt(123.79,42.24,'Change in AUROC',8.25,'right')
    top,dy=53.44,3.74
    mat=np.full((len(t),6),np.nan)
    y=0
    for k,pop in enumerate(pops):
        tmp=t[t.population==pop]
        d.txt(2.62,top+dy*(y+len(tmp)/2),['10 µM','KPGT','XPert H','XPert F'][k],8.07,'center',S,bold=True,rot=90)
        for r in tmp.itertuples():
            d.txt(29.95,top+dy*(y+.5),mod(r.model),8.06,'right')
            mat[y]=z[(z.cohort==pop)&(z.model==r.model)].set_index('endpoint').loc[EP].auc
            y+=1
    assert np.isfinite(mat).all() and abs(mat).max()<.15
    for j,(field,scale1,span,ticks,ref,txt) in enumerate([('rho',1,(-.04,.045),[-.04,0,.04],0,'Spearman ρ'),('id',100,(45,57.65),[46,50,54],50,'Identification (%)')]):
        ax=d.axis(32.03+j*32.58,top,28.41,dy*len(t))
        i=0
        for k,pop in enumerate(pops):
            for _,r in t[t.population==pop].iterrows():
                xerr(ax,i,r,field,[S,PEACH,H,F][k],scale1,['o','s','o','s'][k],size=3.36,lw=.64,cap=1.18)
                i+=1
            if k!=3:ax.axhline(i-.5,color=GRID,lw=.62)
        abline(ax,ref,True)
        ax.set(ylim=(len(t)-.5,-.5),yticks=[],xticks=ticks,xlim=span)
        if not j:ax.xaxis.set_major_formatter(fmt(2))
        unframe(ax,['left']);title(ax,txt,8.28)
    ax=d.axis(96,top,76.9,dy*len(t))
    heat(ax,mat,-.15,.15,cmap,norm=nm,origin='upper')
    labelheat(ax,mat,nm,cmap,gain_label)
    modelblocks(ax,[6,13,17])
    ax.set(xticks=range(1,7),xticklabels=[EN[e] for e in EP],yticks=[])
    ax.xaxis.tick_top();ax.tick_params(length=0,pad=3.65)
    head(d,1,142.6,'c','Added value of XPert over its drug tokens')
    head(d,109.7,142.6,'d','Ames in MCF-7 set')
    for j,cell in enumerate(CT):
        col,mk=[(H,'o'),(F,'s')][j]
        ax=d.axis(14.9+46.78*j,154.66,43.05,21.33)
        for k,e in enumerate(EP):
            v=c[(c.setting==cell)&(c.endpoint==e)].sort_values('split')
            q=v.iloc[0]
            interval(ax,q.auc,k-.103,q.lo,q.hi,col,mk,False,size=4.06,cap=1.13)
            alt=v.auc.values[1:]
            ax.scatter(alt,k+.176+vary(3,.077),marker='o',s=8.6,lw=.45,edgecolor=K,facecolor=WHITE,zorder=5)
        abline(ax,0,True)
        ax.set(ylim=(5.5,-.5),yticks=[] if j else range(6),xlim=(-.169,.169),xticks=[-.15,0,.15])
        if not j:ax.set_yticklabels([EN[e] for e in EP])
        ax.tick_params(axis='y',length=0,pad=3)
        ax.xaxis.set_major_formatter(fmt())
        unframe(ax,['left']);title(ax,CNAME[cell]);axes_labels(ax,'Change in AUROC')
    ax=d.axis(124.28,156.6,46.29,19.39)
    for i,(arm,col,mk,ls) in enumerate([('Q',Q,'s','--'),('Q+FPR',V,'D','--'),('QS',S,'o','-'),('QS+FPR',TURQ,'^','-')]):
        v=u[u.arm==arm].sort_values('split')
        ax.plot(v.split,v.auc,marker=mk,color=col,ls=ls,lw=.81,ms=3.72,mec=stroke(col),mew=.4)
        smallkey(d,[114.9,144.3][i%2],148.32+4.25*(i//2),col,['QSAR','+ PRnet','Ensemble','+ PRnet'][i],mk,ls=ls,sz=8)
    abline(ax,.5)
    ax.set(ylim=(.195,.82),xticks=range(4),xticklabels=['First','1','2','3'],yticks=[.2,.4,.6,.8],xlim=(-.24,3.23))
    axes_labels(ax,'Partition','AUROC')
    d.save()


def fig15():
    d=Drawing('S15',194.85)
    a=orig_data(d,'a','7/a')
    b=orig_data(d,'b','7/b')
    c=orig_data(d,'c','7/c')
    q=orig_data(d,'d','7/d','reference=="QS"')
    res=orig_data(d,'e','S15/c')
    transfer=orig_data(d,'f','S15/d')
    eps=EP[1:]
    head(d,1,3.45,'a','Chemical libraries outside both expression screens')
    smallkey(d,95.7,3.45,S,'QSAR','',sz=8.1)
    smallkey(d,116.7,3.45,V,'Predicted RNA','',sz=8.1)
    smallkey(d,150.2,3.45,Q,'Random','','--',sz=8.1)
    for i,e in enumerate(eps):
        ax=d.axis(13.1+32.26*i,15.5,28.18,20.1)
        z=a[a.endpoint==e]
        abline(ax,z.prevalence.iloc[0])
        for method,col in [('OneV',V),('Q',S)]:
            t=z[z.arm==method].sort_values('order')
            ax.step(t.recall,t.precision,where='post',color=col,lw=.76)
        ax.set(xticks=[0,.5,1],xlim=(-.01,1.01),yticks=[0,.5,1] if not i else [],ylim=(0,1.028))
        if not i:axes_labels(ax,None,'Precision')
        else:unframe(ax,['left'])
        for axis in (ax.xaxis,ax.yaxis):axis.set_major_formatter(fmt(1))
        title(ax,EN[e]+' ('+comma(z.n.iloc[0])+')',8.25)
    d.txt(91.5,44.0,'Recall',8.4,'center')
    head(d,1,51.13,'b','Discrimination')
    head(d,92.6,51.13,'c','Active calls recovered in the top 10%')
    for k,(tag,col,mk,fill) in enumerate([('QSAR + RNA vs QSAR',V,'D',False),('Ensemble vs QSAR',S,'s',True),('Ensemble + RNA vs ensemble',TURQ,'o',True)]):
        d.key([8.,62.,111.3][k],58.67,(col,mk,fill),tag,8.08)
    for j,(x,width,span,ticks,lab) in enumerate([(15.04,68.63,(-.0107,.039),[-.01,0,.01,.02,.03],'Change in AUROC'),
                                                         (102.7,65.15,(-5,23),[-5,0,5,10,15,20],'Net change in actives')]):
        ax=d.axis(x,64.25,width,24.72)
        for i,e in enumerate(eps):
            for k,(arm,ref,col,mk,fill) in enumerate([('Q+OneV','Q',V,'D',False),('QS','Q',S,'s',True),('QS+OneV','QS',TURQ,'o',True)]):
                z=only(b,endpoint=e,arm=arm,reference=ref)
                if not j:
                    interval(ax,z.auc,i+(k-1)*.268,z.lo,z.hi,col,mk,False,size=3.67,lw=.67,cap=1.13,fill=fill)
                else:
                    yy=i+(k-1)*.263
                    val=only(c,endpoint=e,arm=arm).found-only(c,endpoint=e,arm=ref).found
                    assert abs(val-round(val))<1e-9
                    if k==1:assert round(val)==[10,14,21,8,3][i]
                    ax.plot([0,val],[yy,yy],color=col,lw=.84)
                    ax.plot(val,yy,marker=mk,ms=3.65,mfc=col if fill else WHITE,mec=stroke(col),mew=.41 if fill else .8)
                    if k==1:
                        r=only(c,endpoint=e,arm=arm)
                        ax.text(val+1.2,yy,'+'+str(round(val)),ha='left',va='center',fontsize=8,c=S)
        ax.set(xticks=ticks,xlim=span if not j else (-5.4,26.28),yticks=range(5),yticklabels=[EN[e] for e in eps],ylim=(4.5,-.5))
        if not j:ax.xaxis.set_major_formatter(fmt())
        ax.tick_params(axis='y',length=0,pad=3.25)
        unframe(ax,['left']);abline(ax,0,True)
        axes_labels(ax,lab)
    head(d,1,107.3,'d','Predicted RNA added to the ensemble at different testing fractions')
    for i,e in enumerate(eps):
        ax=d.axis(13.1+32.26*i,118.7,28.18,19.3)
        w=q[q.endpoint==e].sort_values('tested_pct')
        abline(ax,0);abline(ax,10,True)
        band(ax,w.tested_pct,*triline(w,'change_pp'),c=V,marker=None,lw=.81,alpha=.29)
        ax.set(xlim=(0,30.47),xticks=[1,10,20,30],ylim=(-2.31,2.24),yticks=[-2,0,2] if not i else [])
        if i:unframe(ax,['left'])
        else:axes_labels(ax,None,'Δ recall (pp)')
        title(ax,EN[e])
    d.txt(92.,146.67,'Fraction tested (%)',8.53,'center')
    head(d,1,154.02,'e','DeepICER after graph features')
    head(d,91.74,154.02,'f','Trained on profiled compounds')
    for k,(label,col,mk) in enumerate([('HepaRG',H,'o'),('MCF-7',F,'s')]):
        d.key(65+27.8*k,160.5,(col,mk,True),label,8.21,whisker=True)
    for j,(x,width,span,ticks,lab) in enumerate([(15.15,65.56,(-.0115,.017),[-.01,0,.01],'Change in AUROC over graph features'),
                                                    (102.1,66.84,(-.021,.043),[-.02,0,.02,.04],'Change in AUROC over QSAR')]):
        ax=d.axis(x,165.18,width,16.23)
        for i,e in enumerate(eps):
            for k,(cell,h,col,mk) in enumerate(zip(CT,'HF',[H,F],['o','s'])):
                if not j:z=only(res,setting=cell,endpoint=e,reference='Q+'+h+'Gcn')
                else:z=only(transfer,setting=cell,endpoint=e,arm='Q+'+h+'V')
                interval(ax,z.delta,i+(k-.5)*.47,z.lo,z.hi,col,mk,False,cap=.87,size=3.23,lw=.63)
                assert span[0]<z.lo<z.hi<span[1],(j,z.to_dict())
        ax.set(xticks=ticks,xlim=span,yticks=range(5),yticklabels=[EN[e] for e in eps],ylim=(4.5,-.5))
        ax.xaxis.set_major_formatter(fmt());ax.tick_params(axis='y',length=0,pad=3.3)
        unframe(ax,['left']);abline(ax,0,True)
        axes_labels(ax,lab)
    d.save()

