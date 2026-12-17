from pathlib import Path
import os

os.environ.setdefault("SOURCE_DATE_EPOCH", "1797292800")
from journal import (
    Plate,
    gcol,
    whisker,
    vzero,
    hzero,
    decimals,
    labels,
    celldes,
)
import numpy as np
import pandas as pd
import matplotlib as mpl
from matplotlib import pyplot as plt
from matplotlib.font_manager import fontManager

HERE = Path(__file__).resolve().parent
OUT = HERE / "proofs"
OUT.mkdir(exist_ok=True)
if (HERE / "fonts").exists():
    fontManager.ttflist[:] = [f for f in fontManager.ttflist if f.name != "Liberation Sans"]
for path in sorted((HERE / "fonts").glob("*.ttf")):
    fontManager.addfont(str(path))
mpl.rcParams.update(
    {
        "font.family": "Liberation Sans",
        "text.color": "#0D1014",
        "axes.linewidth": 0.36,
        "axes.labelsize": 7.1,
        "axes.labelcolor": "#0D1014",
        "axes.titlesize": 7.35,
        "axes.titleweight": "regular",
        "xtick.labelsize": 6.6,
        "ytick.labelsize": 6.6,
        "xtick.major.width": 0.36,
        "ytick.major.width": 0.36,
        "xtick.major.pad": 1.75,
        "ytick.major.pad": 1.85,
        "legend.fontsize": 6.8,
        "savefig.transparent": False,
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
    }
)
def heading(p, x, y, id, text):
    p.lt(x, y, id, 9.45, INK, True)
    if text:
        p.lt(x + 5.1, y + 0.15, text, 7.56, INK, True)


# Shared visual key. Screen colours are identical to Fig. 2.
from journal import pointkey, connect
from scipy.stats import spearmanr
from matplotlib.lines import Line2D
from matplotlib.colors import to_rgb
import matplotlib.text as mtext
from matplotlib.transforms import Bbox
import json
INK="#0D1014"
GREY="#656F7B"
Q,V,M,W="#687381",gcol['V'],gcol['M'],"#C73E80"
SCREEN = {"HepaRG": "#499BC1", "MCF7": "#EF9364"}
CELLNAME = {"HepaRG": "HepaRG", "MCF7": "MCF-7"}
EP=['LDH','Ames','ARE','MMP','AhR','ERa']
CELLS=list(SCREEN)
ASSAY={e:e if e!='ERa' else 'ERα' for e in EP}
fs=6.65
mpl.rcParams.update({'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#212328','axes.unicode_minus':True,'axes.labelpad':2.4,'xtick.major.size':2.4,'ytick.major.size':2.4,'svg.hashsalt':'aot-artwork-2026'})
def edge(c,k=.78):
    return tuple(k*v for v in to_rgb(c))
def tab(i,j):
    return pd.read_table(HERE/'source_data'/('Fig'+str(i))/(j+'.tsv'),float_precision='round_trip',keep_default_na=False)
def unique(d,**select):
    for key,val in select.items():d=d[d[key]==val]
    assert len(d)==1, (len(d),select)
    return d.iloc[0]
def nice(x,dec=3):
    return (f'{x:.{dec}f}').replace('-','−')
def key(p,x,y,s,c,m='o',ms=3.9,openmark=False,sz=6.85):
    p.ax.plot(x,y,ls='none',marker=m,mfc='white' if openmark else c,mec=edge(c),mew=.56 if openmark else .34,ms=ms,clip_on=False)
    p.lt(x+2.03,y,s,sz,INK)
def linekey(p,x,y,s,c,ls='-',m='',z=6.75,w=6.2):
    p.ax.plot([x,x+w],[y,y],ls=ls,lw=.95,c=c,clip_on=False)
    if m:p.ax.plot(x+w*.5,y,ls='',marker=m,mfc=c,mec=edge(c),mew=0.32,ms=3.6,clip_on=False)
    p.lt(x+w+1.26,y,s,z,INK)
def ci(ax,pos,est,lo,hi,c,mark='o',ms=3.9,vert=False,openmark=False,lw=.69,cap=1.5,z=4):
    assert hi>=lo
    x,y=(pos,est) if vert else (est,pos)
    if vert:
        ax.vlines(pos,lo,hi,color=c,lw=lw,zorder=z-.2)
        if cap:ax.plot([pos,pos],[lo,hi],ls='',marker='_',color=c,ms=cap*2,mew=lw*.89,zorder=z-.2)
    else:
        ax.hlines(pos,lo,hi,color=c,lw=lw,zorder=z-.2)
        if cap:ax.plot([lo,hi],[pos,pos],ls='',marker='|',color=c,ms=cap*2,mew=lw*.89,zorder=z-.2)
    ax.plot(x,y,marker=mark,mfc='white' if openmark else c,mec=edge(c),ms=ms,mew=.58 if openmark else .36,ls='',zorder=z)
def oriented_box(q,b,render,dpi):
    # Rotated tick labels often have intersecting axis-aligned bounding boxes.
    # Compare rectangles in the actual text directions with a separating-axis test.
    angle=q.get_rotation()
    if angle % 90==0 or '\n' in q.get_text():
        return np.array([[b.x0,b.y0],[b.x1,b.y0],[b.x1,b.y1],[b.x0,b.y1]])
    q.set_rotation(0)
    try:
        raw=q.get_window_extent(render)
    finally:q.set_rotation(angle)
    w,h=raw.width/dpi*12.7,raw.height/dpi*12.7
    c,d=np.cos(np.radians(angle)),np.sin(np.radians(angle))
    return np.array([[-w,-h],[w,-h],[w,h],[-w,h]]) @ np.array([[c,-d],[d,c]])+[(b.x0+b.x1)/2,(b.y0+b.y1)/2]
def touches(a,b):
    for poly in (a,b):
        for j in (0,1):
            v=poly[j+1]-poly[j]
            v/=np.linalg.norm(v)
            x=a@v; y=b@v
            if min(x.max(),y.max())-max(x.min(),y.min())<.24:return False
    return True
def checkfig(p):
    f=p.fig
    f.canvas.draw()
    render=f.canvas.get_renderer()
    texts=[]
    traps=[]
    for q in f.findobj(mtext.Text):
        if not q.get_visible() or not q.get_text().strip():continue
        b=q.get_window_extent(render)
        if b.width<=0 or b.height<=0:continue
        l=b.x0/f.dpi*25.4
        t=(f.bbox.height-b.y1)/f.dpi*25.4
        r=b.x1/f.dpi*25.4
        bot=(f.bbox.height-b.y0)/f.dpi*25.4
        box=Bbox.from_extents(l,t,r,bot)
        if min(l,t,p.w-r,p.h-bot)<-.15:traps.append(['page edge',q.get_text(),round(l,1),round(t,1),round(r,1),round(bot,1)])
        orient=oriented_box(q,box,render,f.dpi)
        for text,b0,o0 in texts:
            v=Bbox.intersection(b0,box)
            if v is not None and v.width>.34 and v.height>.39 and touches(o0,orient):traps.append(['overlap',q.get_text(),text,round(v.width,1),round(v.height,1)])
        texts.append((q.get_text(),box,orient))
    from matplotlib.collections import PathCollection,LineCollection
    for j,ax in enumerate(f.axes[1:],start=1):
        if not ax.get_visible():continue
        def inspect(artist,xy,typ):
            if not artist.get_clip_on() or not artist.get_visible() or not len(xy):return
            x,y=np.asarray(xy).T
            xmin,xmax=sorted(ax.get_xlim());ymin,ymax=sorted(ax.get_ylim())
            dx=(xmax-xmin)*1e-6;dy=(ymax-ymin)*1e-6
            out=(x<xmin-dx)|(x>xmax+dx)|(y<ymin-dy)|(y>ymax+dy)
            if out.any():traps.append(['outside data limits',j,typ,int(out.sum())])
        for line in ax.lines:
            if line.get_transform()==ax.transData:inspect(line,line.get_xydata(),'line')
        for obj in ax.collections:
            if isinstance(obj,PathCollection) and obj.get_offset_transform()==ax.transData:inspect(obj,obj.get_offsets(),'scatter')
            if isinstance(obj,LineCollection) and obj.get_transform()==ax.transData:
                seq=[v for v in obj.get_segments() if len(v)]
                if seq:inspect(obj,np.vstack(seq),'interval')
    rec={'width':p.w,'height':p.h,'text_boxes':[(n,b.extents.tolist()) for n,b,o in texts],'flags':traps}
    (OUT/(p.name+'.json')).write_text(json.dumps(rec,ensure_ascii=False,indent=1))
    print(p.name,len(texts),'text items',len(traps),'layout flags',traps[:14],flush=True)
    return rec

def publication_type(fig):
    """Set consistent lettering at the final two-column width."""
    fig.canvas.draw()
    for artist in fig.findobj(mpl.text.Text):
        size = artist.get_fontsize()
        if not artist.get_text().strip():
            continue
        if artist.get_gid() == 'quadrant': continue
        if size<7.7:
            artist.set_fontsize(8.12 if artist.get_weight()=='bold' else 8.0)
        elif 7.2<=size<8:
            artist.set_fontsize(8.05 if artist.get_weight()=='bold' else 8.0)

def export(p,title):
    publication_type(p.fig)
    checkfig(p)
    p.fig.savefig(OUT/(p.name+'.pdf'),dpi=800,metadata={'Title':title,'Author':'Chanhee Lee and Jae Yong Ryu'})
    p.fig.savefig(OUT/(p.name+'.svg'),dpi=800)
    p.fig.savefig(OUT/(p.name+'.png'),dpi=220)
    p.fig.savefig(OUT/(p.name+'_print.png'),dpi=600)
    plt.close(p.fig)
