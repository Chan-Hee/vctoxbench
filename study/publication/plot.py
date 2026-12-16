"""Reusable, final-size components. Dots and ribbons show observations and precomputed intervals."""
from artcore import *
from matplotlib.ticker import FuncFormatter, FixedLocator, MaxNLocator
from matplotlib.patches import Patch
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize, TwoSlopeNorm
from matplotlib.lines import Line2D
from matplotlib import colors as mc
from matplotlib.colorbar import ColorbarBase
from matplotlib.ticker import NullLocator
from matplotlib import patheffects as pe
from scipy.stats import spearmanr,gaussian_kde
K='#14191C'
PEACH='#E28755'
TURQ='#007E6F'
SEA='#009B77'
BLUE='#307FAD'
CLRS=[S,V,M,W,PEACH,BLUE]
DASH=(0,(3.3,2.65))
PAD=dict(facecolor=WHITE,edgecolor='none',pad=.55)
def fmt(n=2,zero=True):
    return FuncFormatter(lambda x,j:nice(x,n,zero=zero))
def stroke(c):
    return {V:VINK,H:HINK,F:'#394E91',M:'#34468A',W:'#961065',Q:'#454E54',PEACH:'#984B23'}.get(c,c)
def soft(c,alpha=.16):
    return mc.to_hex((1-alpha)*np.ones(3)+alpha*np.asarray(mc.to_rgb(c)))
def title(a,s,sz=8.55,pad=4,bold=False):
    a.set_title(s,fontsize=sz,fontweight='bold' if bold else 'normal',pad=pad,color=INK)
def ann(a,text,x,y,tx,ty,ha='left',sz=8,color=INK,offset=1.8,**kw):
    return a.annotate(text,(x,y),xytext=(tx,ty),ha=ha,va='center',fontsize=sz,color=color,
                      arrowprops=dict(arrowstyle='-',lw=.47,color=DIM,shrinkA=1.2,shrinkB=offset),
                      zorder=9,**kw)
def abline(a,t=0,vert=False,c='#777F83',lw=.52,ls=DASH):
    (a.axvline if vert else a.axhline)(t,color=c,lw=lw,ls=ls,zorder=.67)
def interval(a,x,y,lo,hi,c=S,marker='o',vert=True,size=4.4,fill=True,lw=.73,cap=1.45,z=5):
    x,y,lo,hi=[np.atleast_1d(v) for v in (x,y,lo,hi)]
    center=y if vert else x
    for xx,yy,ll,uu in zip(x,y,lo,hi):
        if np.isfinite(ll) and np.isfinite(uu):
            a.plot([xx,xx] if vert else [ll,uu],[ll,uu] if vert else [yy,yy],
                   marker=('_' if vert else '|') if cap else 'none',color=c,lw=lw,
                   markersize=2*cap,markeredgewidth=lw*.85,zorder=z-.2)
    a.plot(x,y,ls='none',marker=marker,mfc=c if fill else WHITE,mec=stroke(c),mew=.39 if fill else .83,
           ms=size,color=c,zorder=z)
def band(a,x,y,lo,hi,c=M,marker='o',lw=1.0,ms=3.35,ls='-',z=3,alpha=.23):
    x,y,lo,hi=[np.asarray(v,float) for v in (x,y,lo,hi)]
    a.fill_between(x,lo,hi,color=c,edgecolor='none',alpha=alpha,zorder=z-.5)
    a.plot(x,y,c=c,marker=marker,lw=lw,ms=ms,mew=.33,mec=stroke(c),ls=ls,zorder=z)
def lkey(c,m='o',ls='-',fill=True,ms=4.4,lw=1):
    return Line2D([0],[0],color=c,marker=m,markerfacecolor=c if fill else WHITE,markeredgecolor=stroke(c),
                  markeredgewidth=.4 if fill else .85,lw=lw,ms=ms,ls=ls)
def smallkey(d,x,y,c,t,marker='o',ls='-',fill=True,sz=8.2):
    if ls:d.line(x-3.1,y,x+3.1,y,c,.98,ls)
    if marker:d.dot(x,y,(c,marker,fill),4.35)
    d.txt(x+4.35,y,t,sz)
def box(a,vec,pos,col,vertical=True,width=.57,alpha=.65,outliers=False,lw=.55,z=2,whis=1.5):
    vals=np.asarray(vec);vals=vals[np.isfinite(vals)]
    if not len(vals):return
    opts=dict(color=DIM,linewidth=lw)
    a.boxplot(vals,positions=[pos],widths=[width],orientation='vertical' if vertical else 'horizontal',
              patch_artist=True,boxprops=dict(edgecolor=DIM,linewidth=lw,facecolor=mc.to_rgba(col,alpha)),
              medianprops=dict(color=K,linewidth=.81),whiskerprops=opts,capprops=opts,
              showfliers=outliers,flierprops=dict(marker='o',ms=1.95,mfc=K,mew=0,alpha=.65),
              manage_ticks=False,zorder=z,whis=whis)
def boxpoints(a,vec,pos,col,rng,vertical=True,width=.6,size=5,jwidth=.38,jitter=None,alpha=.44,fc=K,**kw):
    vals=np.asarray(vec)
    box(a,vals,pos,col,vertical=vertical,width=width,**kw)
    x=pos+(rng.uniform(-jwidth,jwidth,len(vals))*width if jitter is None else jitter)
    a.scatter(x if vertical else vals,vals if vertical else x,
              color=fc,s=size,lw=0,alpha=alpha,zorder=3.1,edgecolors='none')
def unframe(a,sides=('left','bottom')):
    for s in sides:a.spines[s].set_visible(False)
def heat(a,mat,vmin,vmax,cmap='RdBu_r',center=None,origin='lower',norm=None):
    if norm is None:norm=TwoSlopeNorm(center,vmin,vmax) if center is not None else Normalize(vmin,vmax)
    a.pcolormesh(np.arange(mat.shape[1]+1)+.5,np.arange(mat.shape[0]+1)+.5,mat,
                 cmap=cmap,norm=norm,shading='flat',rasterized=False,linewidth=0,edgecolors='none',snap=True)
    if origin=='upper':a.invert_yaxis()
    unframe(a)
    a.tick_params(length=1.6,width=.44,pad=1.9)
    return norm
def scale(d,x,y,w,h,norm,cmap,ticks,labels=None,name=None,vert=True):
    a=d.axis(x,y,w,h)
    cb=ColorbarBase(a,norm=norm,cmap=cmap,ticks=ticks,orientation='vertical' if vert else 'horizontal')
    cb.outline.set_visible(False)
    cb.ax.tick_params(labelsize=8.0,length=1.85,width=.42,pad=1.6)
    cb.minorticks_off()
    if labels is not None:cb.set_ticklabels(labels)
    if name:cb.set_label(name,fontsize=8.15,labelpad=2.25)
    return cb
def head(d,x,y,l,s=None):
    d.panel(x,y,l)
    if s:d.label(x+6.4,y,s,9.05)
def orig_data(d,key,source,query=None):
    v=orig(source)
    if query:v=v.query(query).copy()
    d.data(key,v,'source/Fig'+source+'.tsv')
    return v
def ext_data(d,key,source,query=None):
    v=xt(source)
    if query:v=v.query(query).copy()
    d.data(key,v,'results/'+source+'.tsv')
    return v


MODEL=dict(Mean='Mean',sMean='Mean of ranks',kNN='1-NN',Ridge='Ridge',sRidge='Ridge on ranks',
 PR='PRnet',LDM='LDM',DIC='DeepICER',RPR='PRnet + adapter',RLDM='LDM + adapter',RDIC='DeepICER + adapter',
 TunePR='PRnet tuned',TuneLDM='LDM tuned',TuneDIC='DeepICER tuned',Plate='Replicate',
 CPA='chemCPA',ExPO='ExPO',LPM='LPM',sLPM='Scaled LPM',CG='CellGemma',DCE='DeepCE',sL='DeepCE + scLong',
 LoRA='CellGemma + LoRA',PN='PerturbNet',WAVE='WAVE',XP='XPert',MDCP='MultiDCP',Zero='No change',
 Q='QSAR',QS='Ensemble',QB='Extended stack',M='Measured',V='Predicted',W='Broad panel',TSG='TranSiGen',
 DMP='D-MPNN',KNN='k-NN',RF='RF')
def mod(k):return MODEL.get(k,k)
def rowcol(j):
    return [V,M,XTRA,S,PEACH,'#8D68AE','#727D4C'][j]
def texton(col):
    c=np.array(mc.to_rgb(col))
    L=(np.where(c<=.04045,c/12.92,((c+.055)/1.055)**2.4)*np.array([.2126,.7152,.0722])).sum()
    return '#000000' if L>.179 else WHITE
def colours(c,n=256):
    return mc.LinearSegmentedColormap.from_list('scale',c,N=n)
def labelheat(a,m,norm,cmap,formatter,sz=8):
    if isinstance(cmap,str):cmap=mpl.colormaps[cmap]
    for y,x in np.ndindex(m.shape):
        v=m[y,x]
        c=texton(cmap(norm(v))) if np.isfinite(v) else INK
        a.text(x+1,y+1,formatter(v) if np.isfinite(v) else '–',fontsize=sz,ha='center',va='center',c=c)
def putmeasure(a,x,vals,key,c,scale=1,marker='o',**kw):
    interval(a,x,*triline(vals,key,scale),c,marker,**kw)
def yerr(a,x,row,key,c,scale=1,marker='o',**kw):
    v,l,h=triline(row,key,scale)
    interval(a,x,v,l,h,c,marker,**kw)
def xerr(a,y,row,key,c,scale=1,marker='o',**kw):
    v,l,h=triline(row,key,scale)
    interval(a,v,y,l,h,c,marker,vert=False,**kw)
def modelblocks(a,breaks,isvert=False,offset=.5):
    for n in breaks:
        (a.axvline if isvert else a.axhline)(n+offset,c=WHITE,lw=1.45)
def tasknames(cell=False):
    return [EN[e]+(' '+CNAME[c] if cell else '') for c in CT for e in EP]

