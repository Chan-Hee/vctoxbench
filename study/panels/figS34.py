"""Separate variation between exposure settings from variation in labelled chemicals."""
from style import *
from matplotlib.colors import LinearSegmentedColormap
R=HERE/'biology/results'
NAMES=['PRnet','LDM','DeepICER','chemCPA','ExPO','LPM','DeepCE','CellGemma','Selected','Measured']
TAGS=['PR','LDM','DIC','CPA','ExPO','LPM','DCE','CG','V8','M']
COLS=[('V8','Predicted',V,'o'),('M','Measured',M,'s'),('Whole','18,917 genes','#AB507F','D')]
def contexts(p):
    r=pd.read_table(R/'shared_settings.tsv').query("base=='QS' and metric=='AUROC'")
    heading(p,.85,3.15,'a','Change in discrimination on the same training and test chemicals')
    for i,(_,name,co,m) in enumerate(COLS):
        key(p,[104.06,125.36,147.34][i],3.2,name,co,m,3.61,sz=6.66)
    for j,(k,title) in enumerate([('gain_H','HepaRG, 24 h'),('gain_F','MCF-7, 6 h'),('F_minus_H','MCF-7 minus HepaRG')]):
        a=p.axes(21.4+j*51.15,14.68,46.95,56.37)
        vzero(a,0,'#6A7076')
        a.set(ylim=(5.54,-.54),xlim=(-.154,.203),xticks=[-.1,0,.1,.2],yticks=range(6),
              xlabel='Change in AUROC' if j<2 else 'Difference in AUROC')
        a.set_title(title,fontsize=7.46,pad=4.64)
        a.xaxis.set_major_formatter(decimals(1))
        a.spines['left'].set_visible(False);a.tick_params(axis='y',length=0,pad=2.8)
        a.set_yticklabels([ASSAY[e]+' ('+str(unique(r,assay=e,source='M').n)+')' for e in EP] if not j else ['']*6)
        for i,e in enumerate(EP):
            if i%2==0:a.axhspan(i-.5,i+.5,fc='#F2F4F7',ec='none',zorder=-5)
            for u,(tag,name,col,mark) in enumerate(COLS):
                q=unique(r,assay=e,source=tag)
                ci(a,i+(u-1)*.25,q[k],q[k+'_lo'],q[k+'_hi'],col,mark,ms=3.76,lw=.65,cap=1.52)
    heading(p,.85,88.1,'b','MCF-7 minus HepaRG by predictor')
    a=p.axes(20.56,102.9,54.58,54.21)
    z=r.pivot(index='source',columns='assay',values='F_minus_H').loc[TAGS,EP].values
    assert abs(z).max()<.15
    cm=LinearSegmentedColormap.from_list('sign',['#225488','#6FABC9','#D6EAF4','#FAFAFA','#F6D1B7','#E58559','#AD382D'])
    im=a.pcolormesh(np.arange(7)-.5,np.arange(11)-.5,z,
                    norm=mpl.colors.AsinhNorm(linear_width=.008,vmin=-.15,vmax=.15),
                    edgecolors='face',lw=0.32,antialiased=False,cmap=cm)
    a.set(xlim=(-.5,5.5),ylim=(9.5,-.5))
    for j in range(9):a.axhline(j+.5,c='white',lw=2.18 if j>=7 else .72)
    for j in range(5):a.axvline(j+.5,c='white',lw=.62)
    for sp in a.spines.values():sp.set_visible(False)
    a.set(yticks=range(10),yticklabels=NAMES,xticks=range(6),xticklabels=[ASSAY[e] for e in EP])
    a.tick_params(length=0,pad=2.7)
    bar=p.fig.colorbar(im,cax=p.axes(25.15,93.32,45.3,1.99),orientation='horizontal',ticks=[-.15,-.03,0,.03,.15])
    bar.ax.minorticks_off()
    bar.ax.tick_params(length=1,pad=1,labelsize=6.22)
    bar.ax.xaxis.set_major_formatter(decimals(2))
    bar.outline.set_visible(False)
def subsets(p):
    r=pd.read_table(R/'shared_stress.tsv').query("metric=='AUROC'")
    heading(p,81.85,88.1,'c','Shared and assay-specific activity')
    for i,(_,name,co,m) in enumerate(COLS[:2]):key(p,117.1+23.3*i,94.43,name,co,m,3.61,sz=6.7)
    labels=['ARE only (38)','MMP only (45)','Both, ARE score','Both, MMP score','ARE versus MMP']
    sel=['ARE_only_vs_neither','MMP_only_vs_neither','ARE_dual_vs_neither','MMP_dual_vs_neither','difference_in_ranks']
    for j,cell in enumerate(CELLS):
        a=p.axes(109.97+32.16*j,102.9,29.29,54.21)
        a.set_title(CELLNAME[cell],fontsize=7.26,pad=3.84)
        a.set(ylim=(4.77,-.62),xlim=(-.145,.177),xticks=[-.1,0,.1],yticks=range(5),yticklabels=labels if j==0 else ['']*5)
        a.tick_params(axis='y',length=0,pad=2.41)
        vzero(a,0)
        a.axhline(3.5,c='#C5CCD1',lw=.55,xmin=-.9 if not j else 0,clip_on=False)
        a.spines['left'].set_visible(False)
        a.xaxis.set_major_formatter(decimals(1))
        for i,task in enumerate(sel):
            for y,(src,_,co,m) in enumerate(COLS[:2]):
                t=unique(r,setting=cell,source=src,analysis=task)
                ci(a,i+(y-.5)*.298,t.gain,t.gain_lo,t.gain_hi,co,m,ms=4.07,cap=1.66,lw=.67)
    p.txt(140.15,166.5,'Change in AUROC over the ensemble',7.09,INK)
def draw():
    p=Plate('FigS34',169.2)
    contexts(p);subsets(p)
    export(p,'Matched exposure settings and discrimination of stress assay activity')
if __name__=='__main__':draw()

