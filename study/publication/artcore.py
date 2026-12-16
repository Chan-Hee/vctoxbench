"""Journal artwork in millimetres. Lines and lettering set at the final publication size.
Run in env/figures.txt. Inputs reside in the original analysis archive and in extension results.
"""
from pathlib import Path
import os,sys,json,itertools,hashlib,io,re,math
from functools import lru_cache
import numpy as np
import pandas as pd
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle,Polygon,FancyArrowPatch
from matplotlib.lines import Line2D
from matplotlib.font_manager import findfont,FontProperties
from matplotlib.textpath import TextPath
from matplotlib.transforms import Bbox
from scipy import stats
os.environ.setdefault('SOURCE_DATE_EPOCH','1797292800')
P=Path(__file__).resolve().parent
B=Path(os.environ.get('AOT_BASE',P.parents[1]/'work/benchmark')).resolve()
X=Path(os.environ.get('AOT_ANALYSIS',P.parents[1]/'work/extend')).resolve()
OUT=Path(os.environ.get('AOT_OUT',P.parents[1]/'work/edition')).resolve()
BASE='Liberation Sans'
# A single local release prevents font-cache order changing glyphs on a new machine.
from matplotlib.font_manager import fontManager
fontManager.ttflist[:]=[row for row in fontManager.ttflist if row.name!=BASE]
for file in sorted((P/'fonts').glob('LiberationSans-*.ttf')):
    fontManager.addfont(file)
for weight in ['regular','bold']:
    for style in ['normal','italic']:
        family=FontProperties(family=BASE,weight=weight,style=style)
        assert Path(findfont(family,fallback_to_default=False)).parent==P/'fonts'
# Hue assignments follow the authors' original journal.py (gcol and cset).
DARK='#142637'
INK='#111820'
DIM='#39434B'
SOFT='#9FA7B2'
GRID='#E0E4E8'
LIGHT='#F6F8FA'
M='#495A9F'
V='#4EAFA6'
W='#C31A7D'
H='#60B7AF'
F='#5B6BA9'
Q='#808080'
S='#234E65'
XTRA='#AE562A'
VINK='#00665E'
HINK='#145E5B'
GOLD='#C85731'
LIGHTORANGE='#F6AC80'
WHITE='#FFFFFF'
PAPER='#FFFFFF'
# Cut a second channel through colour alone by marking every trace with a different shape.
ST={'Q':(Q,'s',False),'QS':(S,'s',True),'M':(M,'o',True),'V':(V,'D',False),'W':(W,'^',True),
    'H':(H,'o',False),'F':(F,'s',True),'X':(XTRA,'v',False),'A':(S,'o',True),'B':(S,'o',False)}
EP=['LDH','Ames','ARE','MMP','AhR','ERa']
AUX=['p53','HSE','ATAD5','AR','AR_LBD','ER_LBD','Aromatase','PPARg']
CT=['HepaRG','MCF7']
CNAME={'HepaRG':'HepaRG','MCF7':'MCF-7','F':'MCF-7','H':'HepaRG'}
EN={k:k for k in EP+AUX}
EN.update(ERa='ERα',AR_LBD='AR-LBD',ER_LBD='ER-LBD',PPARg='PPARγ')
SYM={'PR':'PRnet','LDM':'LDM','DIC':'DeepICER','cell':'Setting','MCF7':'MCF-7','ERa':'ERα',
     'Q':'Single QSAR','QS':'Ensemble','M':'Measured','V':'Predicted','Whole':'Broad panel','W':'Broad panel'}
mpl.rcParams.update({'font.family':[BASE,'DejaVu Sans'],'font.size':8.5,'axes.labelsize':8.5,
    'figure.facecolor':WHITE,'savefig.facecolor':WHITE,'savefig.edgecolor':'none',
    'axes.unicode_minus':True,'text.color':INK,'axes.labelcolor':INK,'xtick.color':DIM,'ytick.color':DIM,
    'lines.solid_capstyle':'round','lines.dash_capstyle':'butt','lines.solid_joinstyle':'round',
    'axes.linewidth':.65,'pdf.fonttype':42,'ps.fonttype':42,'pdf.compression':9,'svg.fonttype':'none',
    'svg.hashsalt':'response-ranking-2026','axes.grid':False,'path.simplify':False,
    'mathtext.fontset':'custom','mathtext.rm':BASE,'mathtext.it':BASE+':italic','mathtext.bf':BASE+':bold','mathtext.cal':BASE})
def read(file):
    return pd.read_table(file,keep_default_na=False,na_values=[''],float_precision='round_trip')
def orig(key):return read(B/'source'/('Fig'+key+'.tsv'))
def bt(key):return read(B/'stats'/(key+'.tsv'))
def xt(key):return read(X/'results'/(key+'.tsv'))
def only(t,**filters):
    for k,v in filters.items():t=t[t[k]==v]
    assert len(t)==1,(filters,t.shape)
    return t.iloc[0]
def nice(v,n=2,plus=False,zero=True):
    if abs(v)<.5*10**-n and zero:return '0'
    return (f'{v:+.{n}f}' if plus else f'{v:.{n}f}').replace('-','−')
def comma(n):return f'{int(n):,}'
def fnaming(k):return 'Fig'+str(k)
def linearrange(v,left,right,x0,x1):
    return left+(right-left)*(np.asarray(v)-x0)/(x1-x0)
def ticks_out(z,fs=8):
    z.tick_params(labelsize=fs,length=2.25,width=.48,pad=2.3,colors=INK,direction='out')
    for k in ['left','bottom']:
        z.spines[k].set_color(DIM)
        z.spines[k].set_linewidth(.47)
    for k in ['top','right']:z.spines[k].set_visible(False)
def triline(r,key,scale=1):
    return [r[key+t]*scale for t in ['','_lo','_hi']]
def extend(ax,v=.02):
    return ax.get_xlim()[0]-v
class Drawing:
    def __init__(self,num,h,w=174):
        self.num=str(num)
        self.w=w
        self.h=h
        self.name=fnaming(self.num)
        self.fig=plt.figure(figsize=(w/25.4,h/25.4),dpi=144,layout='none')
        self.a=self.fig.add_axes([0,0,1,1],frameon=False)
        self.a.set(xlim=(0,w),ylim=(h,0))
        self.a.set_axis_off()
        self.fonts=[]
        self.paths=[]
        self.info={}
        self.under=0
        self.used={}
    def txt(self,x,y,t,sz=8.5,align='left',col=INK,bold=False,italic=False,rot=0,va='center',z=10,check=True,**kw):
        assert sz>=8.0 and sz<=12.2,(t,sz)
        p=self.a.text(x,y,str(t),fontsize=sz,ha=align,va=va,color=col,rotation=rot,
                      weight='bold' if bold else 'normal',fontstyle='italic' if italic else 'normal',
                      linespacing=1.08,zorder=z,**kw)
        if check:self.fonts.append(p)
        return p
    def label(self,x,y,t,sz=9.2,**k):
        return self.txt(x,y,t,sz=sz,bold=True,**k)
    def panel(self,x,y,t):
        self.txt(x,y,t,11.7,bold=True,align='left')
    def line(self,x0,y0,x1,y1,color=GRID,lw=.53,ls='-',z=1,**k):
        assert lw>=.30
        self.a.plot([x0,x1],[y0,y1],lw=lw,c=color,ls=ls,zorder=z,**k)
    def poly(self,x,y,c=INK,lw=.72,ls='-',z=3):
        assert lw>=.30
        self.a.plot(x,y,c=c,lw=lw,ls=ls,zorder=z)
    def rect(self,x,y,w,h,fc=LIGHT,ec='none',lw=.5,z=0,**k):
        self.a.add_patch(Rectangle((x,y),w,h,linewidth=lw,edgecolor=ec,facecolor=fc,zorder=z,**k))
    def dot(self,x,y,key='M',size=4.9,lw=.9,z=6,**kw):
        c,marker,fill=ST[key] if isinstance(key,str) else key
        self.a.plot(x,y,ls='none',marker=marker,markersize=size,
                    markeredgewidth=(min(lw,.93) if not fill else .38),markerfacecolor=c if fill else WHITE,
                    markeredgecolor=(VINK if c==V else (HINK if c==H else c)),zorder=z,**kw)
    def key(self,x,y,key,t,sz=8.5,col=None,whisker=False,bold=False):
        c=ST[key][0] if isinstance(key,str) else key[0]
        if whisker:self.line(x-3.5,y,x+3.5,y,c,.92,ls=(0,(2.7,1.5)) if key=='V' else '-',z=4)
        self.dot(x,y,key,5.0)
        self.txt(x+(5 if whisker else 2.65),y,t,sz,col=col or INK,bold=bold)
    def axis(self,x,y,w,h):
        q=self.fig.add_axes([x/self.w,1-(y+h)/self.h,w/self.w,h/self.h])
        q.set_facecolor('none')
        ticks_out(q)
        return q
    def ruler(self,x0,x1,top,bottom,span,ticks,title=None,fmt=None,ref=0,side='bottom',
              minor=(),labels=True,refstyle=(0,(3.3,2.5)),ticksize=8.1,titleoffset=9,weight=False,gridlines=False):
        u,v=span
        fx=lambda val:linearrange(val,x0,x1,u,v)
        if ref is not None:
            assert u<=ref<=v
            self.line(fx(ref),top,fx(ref),bottom,'#7A8184',.55,ls=refstyle,z=2)
        a=bottom if side=='bottom' else top
        s=1 if side=='bottom' else -1
        for t in list(ticks)+list(minor):
            x=fx(t)
            assert min(x0,x1)-.001<=x<=max(x0,x1)+.001
            if gridlines and (ref is None or abs(t-ref)>1e-8):self.line(x,top,x,bottom,GRID,.44,z=1)
            if t in ticks:
                self.line(x,a,x,a+s*1,DIM,.55)
                if labels:self.txt(x,a+s*3.2,fmt(t) if fmt else nice(t),ticksize,'center',DIM)
        self.line(x0,a,x1,a,DIM,.55)
        if title:self.txt((x0+x1)/2,a+s*titleoffset,title,8.6,'center',bold=weight)
        return fx
    def ci(self,fx,y,est,lo,hi,key='M',size=4.6,lw=.76,cap=.68,ls=None):
        c=ST[key][0] if isinstance(key,str) else key[0]
        if np.isfinite(lo) and np.isfinite(hi):
            a,b=fx(lo),fx(hi)
            # A short interval can lie wholly behind the point.
            self.line(a,y,b,y,c,lw,ls=ls or '-',z=4)
            if cap and abs(a-b)>2.3:
                for q in (a,b):self.line(q,y-cap,q,y+cap,c,lw*.7,z=4)
        self.dot(fx(est),y,key,size)
    def data(self,k,t,fromfile=''):
        k=str(k)
        assert k not in self.used
        assert not t.empty and t.columns.is_unique
        self.used[k]=(t.copy(),fromfile)
    def save(self):
        out=OUT/('Supplementary_Figures' if self.num.startswith('S') else 'Figures')
        d=OUT/'Source_data'/self.name
        debug=OUT/'layout'
        for x in (out,d,debug):x.mkdir(exist_ok=True,parents=True)
        self.fig.canvas.draw()
        renderer=self.fig.canvas.get_renderer()
        boxes=[]
        collisions=[]
        for text in self.fonts:
            r=text.get_window_extent(renderer=renderer).transformed(self.a.transData.inverted())
            row=(text.get_text(),[r.xmin,r.ymin,r.xmax,r.ymax])
            if min(r.xmin,r.ymin,self.w-r.xmax,self.h-r.ymax)<-.08:collisions.append(['edge',row])
            for t,box in boxes:
                z=Bbox.intersection(r,Bbox.from_extents(*box))
                if z is not None and z.width>.2 and z.height>.25:collisions.append([t,text.get_text(),z.width,z.height])
            boxes.append(row)
        # Quantitative check before export, including observations beyond the drawn scales.
        # Some reference lines, density curves and annotations intentionally extend past the panel.
        from matplotlib.collections import PathCollection
        bounds=[]
        for j,ax in enumerate(self.fig.axes[1:],1):
            if not ax.get_visible():continue
            def within(obj,x,y,tag):
                if not obj.get_visible() or not obj.get_clip_on():return
                if not len(x) or not len(y):return
                bad=np.zeros(len(x),dtype=bool)
                limits=[]
                for v,lim in [(x,ax.get_xlim()),(y,ax.get_ylim())]:
                    z=np.ma.filled(np.ma.asarray(v,dtype=float),np.nan)
                    if not np.isfinite(z).any():return
                    lo,hi=sorted(lim)
                    tol=(hi-lo)*1e-6+1e-12
                    bad|=np.isfinite(z)&((z<lo-tol)|(z>hi+tol))
                    limits.append([float(k) for k in (lo,np.nanmin(z),np.nanmax(z),hi)])
                if bad.any():
                    bounds.append(dict(axis=j,kind=tag,label=str(obj.get_label()),outside=int(bad.sum()),limits=limits))
            for line in ax.lines:
                if line.get_transform()==ax.transData:
                    within(line,line.get_xdata(orig=False),line.get_ydata(orig=False),'line')
            for curve in ax.collections:
                if isinstance(curve,PathCollection) and curve.get_offset_transform()==ax.transData:
                    offsets=curve.get_offsets()
                    if len(offsets):within(curve,offsets[:,0],offsets[:,1],'scatter')
                elif curve.__class__.__name__=='LineCollection' and curve.get_transform()==ax.transData:
                    paths=[v for v in curve.get_segments() if len(v)]
                    if paths:within(curve,*np.asarray(np.vstack(paths)).T,'interval')
        (debug/(self.name+'.json')).write_text(json.dumps(dict(text=boxes,overlap=collisions,bounds=bounds),ensure_ascii=False,indent=1))
        if collisions:print('Inspect text in',self.name,str(collisions[:6])[:510],len(collisions),flush=True)
        path=out/self.name
        self.fig.savefig(path.with_suffix('.pdf'),format='pdf',dpi=1200,metadata={'Title':self.name,'Creator':'Matplotlib','Author':'Chanhee Lee and Jae Yong Ryu'})
        if self.num.isdigit():
            from importlib.util import spec_from_file_location,module_from_spec
            spec=spec_from_file_location('eps',B/'src'/'pdf_to_eps.py')
            eps=module_from_spec(spec)
            spec.loader.exec_module(eps)
            eps.export(path.with_suffix('.pdf'),path.with_suffix('.eps'))
            self.fig.savefig(path.with_suffix('.svg'),format='svg',dpi=1200,metadata={'Creator':'Matplotlib'})
        elif self.num=='1proof':
            self.fig.savefig(path.with_suffix('.svg'),format='svg',dpi=1200,metadata={'Creator':'Matplotlib'})
        self.fig.savefig(debug/(self.name+'.png'),dpi=166)
        table_index=[]
        for k,(t,fn) in self.used.items():
            f=d/(k+'.tsv')
            t.to_csv(f,index=False,sep='\t',lineterminator='\n')
            table_index.append(dict(file=f.name,rows=len(t),source=fn,sha256=hashlib.sha256(f.read_bytes()).hexdigest()))
        (debug/(self.name+'.data.json')).write_text(json.dumps(table_index,indent=1))
        plt.close(self.fig)
        print(self.name,self.h,'mm,',len(boxes),'labels and',len(self.used),'data files.',flush=True)
def rows_flat(x):
    return list(itertools.chain.from_iterable(x))
def axes_labels(ax,x=None,y=None):
    if x:ax.set_xlabel(x,fontsize=8.7,labelpad=3)
    if y:ax.set_ylabel(y,fontsize=8.7,labelpad=4)
def grid(ax,axis='both'):
    ax.set_axisbelow(True)
    ax.grid(axis=axis,c=GRID,lw=.42)
def baseline(ax,t=0):
    ax.axhline(t,c='#737779',lw=.55,ls=(0,(3.3,2.5)),zorder=1)
def vary(n,how):
    return (np.arange(n)-(n-1)/2)*how
def main_run(fn,allids):
    keys=sys.argv[1:] or list(map(str,allids))
    for key in keys:fn(key)

