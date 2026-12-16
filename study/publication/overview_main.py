"""Study overview. Use the archived chemical graph, original assay symbols and two NIH BioArt plates.
The optional author-only rendering requires the separately held illustrated atlas. It is outside
the submission and is never read by a normal build.
"""
from artcore import *
from matplotlib.patches import Ellipse, Circle
from matplotlib import colors as mc
K='#111820'
Q1='#184C80'
H1='#B23B21'
full=dict(zip(EP,['LDH release','Ames test','ARE activation','MMP loss','AhR activation','ERα activation']))
ID='RZVAJINKPMORJF'
def blend(col,other,fraction):return mc.to_hex((1-fraction)*np.array(mc.to_rgb(col))+fraction*np.array(mc.to_rgb(other)))
class Art:
    def __init__(self,d,local):
        self.d=d
        self.illustrated=local
        if local:
            path=Path(os.environ['AOT_PROOF_ATLAS'])
            self.meta=json.loads(path.read_text())
            self.atlas=plt.imread(path.parent/self.meta['file'])
    def line(self,x,y,a,b,c,lw):self.d.line(x,y,a,b,c,max(.32,lw),z=4)
    def poly(self,xy,fill,edge='none',lw=.4,closed=True,z=5):
        self.d.a.add_patch(Polygon(xy,closed=closed,facecolor=fill,edgecolor=edge,lw=max(.32,lw),zorder=z))
    def pt(self,x,y,r,fill,edge='none',lw=.4,z=6):self.oval(x,y,2*r,2*r,fill,edge,lw,z)
    def oval(self,x,y,w,h,fill,edge='none',lw=.4,z=6):
        self.d.a.add_patch(Ellipse((x,y),w,h,facecolor=fill,edgecolor=edge,lw=max(.32,lw),zorder=z))
    def trace(self,xy,col,lw,z=6):self.d.poly(*np.asarray(xy).T,c=col,lw=lw,z=z)
    def arrow(self,x,y,a,b,c=INK,lw=.58,length=4.7):
        self.d.a.add_patch(FancyArrowPatch((x,y),(a,b),arrowstyle='-|>',mutation_scale=length,
                         lw=lw,color=c,zorder=8,shrinkA=0,shrinkB=0))
    def txt(self,x,y,t,sz,col,bold=False):return self.d.txt(x,y,t,max(8,sz),'center',col,bold)
    def label(self,*args):return self.txt(*args)
    def icon(self,name,x,y,w,h,label):
        # The source PNGs are placed intact. Only the author plate uses the original atlas views.
        if self.illustrated:
            img=self.atlas
            a,b,r,t=self.meta['windows'][name]
        elif name in ['hep','mcf']:
            img=plt.imread(B/'assets'/('nih_838_'+('pink' if name=='hep' else 'purple')+'.png'))
            a,b,r,t=0,0,img.shape[1],img.shape[0]
        else:return False
        my,mx=img.shape[:2]
        k=min(w/(r-a),h/(t-b))
        u,v=x-k*(r-a)/2,y-k*(t-b)/2
        art=self.d.a.imshow(img,extent=(u-k*a,u+k*(mx-a),v+k*(my-b),v-k*b),interpolation='none',resample=False,
                            zorder=6,origin='upper',aspect='equal')
        art.set_clip_path(Rectangle((u,v),(r-a)*k,(t-b)*k,transform=self.d.a.transData))
        self.d.a.set(xlim=(0,self.d.w),ylim=(self.d.h,0))
        return True

# Scientific drawing primitives adapted from base/src/overview.py and base/src/figure1.py.

def cross(p, x, y, size=1.0, color=K):
    p.line(x - size, y, x + size, y, color, 0.49)
    p.line(x, y - size, x, y + size, color, 0.49)


def lattice(p, x, y, spacing=2.54):
    # Representative fully connected layers; no claims about a particular hidden width.
    pts = []
    for i, nv in enumerate([4, 6, 5, 3]):
        row = [
            (x + (i - 1.5) * spacing * 1.33, y + (i0 - (nv - 1) / 2) * spacing * 0.91)
            for i0 in range(nv)
        ]
        if pts:
            for u in pts:
                for v in row:
                    p.line(*u, *v, "#83B2BD", 0.24)
        for u in row:
            p.pt(
                *u,
                spacing * 0.268,
                ["#AFF0D9", "#87D6C9", "#5DAFC6", "#6584BA"][i],
                "#336976",
                0.33,
            )
        pts = row


def plate(p, x, y, w=18):
    # Perspective view of the wells, as a generic exposure design.
    dx = w / 14.4
    dy = dx * 0.77

    def at(i, j):
        return (x + (i - 5.5) * dx - (j - 3.5) * dx * 0.29, y + (j - 3.5) * dy)

    a, b, c, d = np.array(
        [at(i, j) for i, j in [(-0.8, -0.9), (11.8, -0.9), (11.8, 7.9), (-0.8, 7.9)]]
    )
    for u, v in [(b, c), (c, d)]:
        p.poly([u, v, v + [0, 1.4], u + [0, 1.4]], "#C6D9EA", "#6B839B", 0.3)
    p.poly([a, b, c, d], "#F4F7FA", "#6B839B", 0.37)
    for j in range(8):
        for i in range(12):
            p.oval(
                *at(i, j),
                0.77 * dx,
                0.75 * dy,
                "#F5A59D" if j in [3, 5, 7] else "#D7E6EF",
                "#93A9C0",
                0.21,
            )


def rna(p, x, y):
    ts = np.linspace(0, 1, 81)
    for j in range(3):
        xx = x - 5.3 + 10.6 * ts + (1 - j) * 0.53
        yy = y + (j - 1) * 2.67 + 0.68 * np.sin(2 * np.pi * (ts * 1.41 - 0.05 * j))
        p.trace(np.c_[xx, yy], ["#6B69B0", "#B5699C", "#519B9A"][j], 0.71, 6)
        for i in range(3, 80, 6):
            phi = np.arctan2(yy[i + 1] - yy[i - 1], xx[i + 1] - xx[i - 1])
            p.line(
                xx[i],
                yy[i],
                xx[i] + np.sin(phi) * 0.89,
                yy[i] - 0.89 * np.cos(phi),
                ["#7374BB", "#B86BA2", "#5CAAA8"][j],
                0.45,
            )


def readout(p, kind, x, y):
    """Assay schematics. Molecular shapes denote functions and are not measured structures."""
    label = full[kind]
    if p.icon(kind.lower() if kind != "ERa" else "er", x, y, 21, 12.0, label):
        return
    if kind == "LDH":
        # A discontinuity in the membrane and the appearance of extracellular LDH.
        ph = np.linspace(-0.22, 2 * np.pi - 1.21, 100)
        ring = np.c_[x - 1.25 + 4.81 * np.cos(ph), y + 0.46 + 4.7 * np.sin(ph)]
        p.poly(ring, "#FCE0D9")
        p.trace(ring, "#C46750", 0.77)
        p.oval(x - 2, y + 0.67, 4.0, 3.4, "#C3B4DA", "#9172AA", 0.4)
        p.pt(x - 2.37, y + 0.42, 0.67, "#A890C9")
        for u, v in [
            (-3.45, -1.70),
            (-0.25, -2.04),
            (-4.3, 1.79),
            (0.57, 2.48),
            (1.28, -0.59),
            (3.4, -2.72),
            (4.48, -4.68),
            (6.78, -3.83),
            (6.65, -1.38),
        ]:
            p.pt(x + u, y + v, 0.54, "#F19F6D", "#AC5141", 0.29)
        p.arrow(x + 2.04, y - 1.70, x + 6.15, y - 5.32, "#925145", 0.42, 3.90)
    elif kind == "Ames":
        # Colonies on a plate.
        p.oval(x, y + 0.84, 13.8, 8.5, "#EBC188", "#976438", 0.4)
        p.oval(x, y - 0.4, 13.8, 8.5, "#FFEFCC", "#976438", 0.43)
        p.oval(x, y - 0.33, 12.3, 7.2, "#F7D69C", "#CB945D", 0.24)
        for j in range(24):
            vox = (j + 1) ** 0.5
            th = j * np.pi * (3.0 - np.sqrt(5.0))
            p.oval(
                x + 1.1 * vox * np.cos(th),
                y - 0.33 + vox * 0.58 * np.sin(th),
                0.77 + 0.19 * (j % 2),
                0.52 + 0.11 * (j % 2),
                "#FFFAEB",
                "#D3A75B",
                0.24,
            )
    elif kind == "MMP":
        # A mitochondrial membrane and its cristae.
        u = np.linspace(0, 2 * np.pi, 160)

        def xy(xx, yy):
            return np.c_[x + xx * 0.930 + yy * 0.368, y + yy * 0.93 - xx * 0.368]

        xv = 7.6 * np.cos(u)
        yv = 4.31 * np.sin(u) + 1.0 * np.cos(u * 2)
        p.poly(xy(xv, yv), "#FCC1A2", "#C9685C", 0.59)
        p.poly(xy(xv * 0.89, yv * 0.82), "#E67A66", "#ECA082", 0.44, True, 6)
        a = np.linspace(-5.79, 5.79, 120)
        b = 1.69 * np.sin(a * 2) * np.sqrt(1 - (a / 6.3) ** 2) - 0.66 + 0.82 * (a / 5.79) ** 2
        p.trace(xy(a, b), "#FFE3BC", 1.04, 7)
        for u in (-4, 1, 5):
            cross(p, x + u, y + 4.2 - 0.3 * u, 0.43, "#C9584C")
    else:
        # Reporter response elements. Dimer symbols distinguish the reporter systems.
        t = np.linspace(-7.8, 7.8, 101)

        def phi(z):
            return y + 1.92 + 1.27 * np.sin(z * 0.71)

        for j in t[1::4]:
            p.line(x + j, phi(j), x + j, phi(-j), "#8DAFCA", 0.46)
        p.trace(np.c_[x + t, phi(t)], "#658FBD", 0.85)
        p.trace(np.c_[x + t, phi(-t)], "#99BFD4", 0.85)
        pairs = {
            "ARE": ("#79CDA2", "#8CD3C1"),
            "AhR": ("#928BC5", "#87BEBC"),
            "ERa": ("#C18DBF", "#C18DBF"),
        }
        for j, col in enumerate(pairs[kind]):
            f = -1 if j == 0 else 1
            t = np.linspace(0, 2 * np.pi, 81)
            r = 1 + 0.14 * np.cos(3 * t - 0.9) - 0.09 * np.sin(2 * t)
            cx = x + f * 2.06
            p.poly(
                np.c_[cx + f * r * 1.93 * np.cos(t), y - 1.52 + r * 2.68 * np.sin(t)],
                col,
                blend(col, "#192D4D", 0.35),
                0.49,
                True,
                7,
            )
            if kind == "ERa" or (not j and kind == "AhR"):
                p.pt(cx + 0.41 * f, y - 3.68, 1.03, "#FFC29E", "#C87164", 0.37, 9)
        if kind == "ARE":
            for a in [-1, 1]:
                p.line(x + 2.6 * a, y - 4.66, x + 3.12 * a, y - 5.26, "#468977", 0.63)
            p.line(x, y - 4.44, x, y - 5.36, "#468977", 0.64)

def example_structure(p, x, y):
    """Draw the molecule represented by the two adjacent response matrices."""
    from rdkit import Chem
    from rdkit.Chem import rdDepictor

    smiles = orig("1/a_structure").smiles.iat[0]
    assert smiles == "CC(=O)Nc1ccc(O)cc1"
    mol = Chem.MolFromSmiles(smiles)
    rdDepictor.Compute2DCoords(mol)
    Chem.Kekulize(mol, clearAromaticFlags=True)
    pos = mol.GetConformer().GetPositions()[:, :2] * [2.86, -2.86] + [x - 0.80, y]
    center = pos[list(mol.GetRingInfo().AtomRings()[0])].mean(0)
    labels = {2: "O", 3: "N", 8: "OH"}
    bonds = []
    for b in mol.GetBonds():
        a, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        p0, p1 = pos[a], pos[j]
        assert a != 8 and a != 2
        e = (p1 - p0) / np.linalg.norm(p1 - p0)
        d = np.array([e[1], -e[0]])
        if d @ (center - p0) < 0:
            d = -d
        r = p0 + e * (1.50 if a in labels else 0)
        t = p1 - e * (1.55 if j in labels else 0)
        double = b.GetBondTypeAsDouble() == 2.0
        both = double and not b.IsInRing()

        def seg(i, j):
            p.line(*i, *j, K, 0.66)

        if both:
            seg(r - d * 0.24, t - d * 0.24)
            seg(r + d * 0.24, t + d * 0.24)
        else:
            seg(r, t)
            if double:
                seg(r + d * 0.58 + e * 0.39, t + d * 0.58 - e * 0.39)
        bonds.append(
            dict(
                compound="Acetaminophen",
                smiles=smiles,
                source=a,
                target=j,
                bond_order=int(b.GetBondTypeAsDouble()),
                element_a=mol.GetAtomWithIdx(a).GetSymbol(),
                element_b=mol.GetAtomWithIdx(j).GetSymbol(),
            )
        )
    for a, label in labels.items():
        col = Q1 if a == 3 else H1
        p.txt(pos[a][0] + (1.0 if a == 8 else 0), pos[a][1], label, 6.8, col, False)
    p.txt(pos[3][0], pos[3][1] + 2.83, "H", 6.8, Q1, False)
    return pd.DataFrame(bonds)


def core(p, key, x, y):
    from rdkit import Chem
    from rdkit.Chem import rdDepictor

    mol = Chem.MolFromSmiles(key)
    assert mol is not None
    rdDepictor.Compute2DCoords(mol)
    Chem.Kekulize(mol, clearAromaticFlags=True)
    xy = mol.GetConformer().GetPositions()[:, :2] * [1.0, -1.0]
    xy = (xy - (xy.max(0) + xy.min(0)) / 2) * min(
        1.72, 12.9 / np.ptp(xy[:, 0]), 6.4 / np.ptp(xy[:, 1])
    ) + [x, y]
    rings = mol.GetRingInfo().AtomRings()
    labs = {a.GetIdx(): a.GetSymbol() for a in mol.GetAtoms() if a.GetSymbol() != "C"}
    for b in mol.GetBonds():
        a, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        u, v = xy[a], xy[j]
        e = (v - u) / np.linalg.norm(v - u)
        d = np.array([e[1], -e[0]])
        r = u + e * (1.28 if a in labs else 0)
        t = v - e * (1.28 if j in labs else 0)
        double = b.GetBondTypeAsDouble() == 2
        both = double and not b.IsInRing()

        def seg(i, j):
            p.line(*i, *j, "#171E2B", 0.47)

        if both:
            seg(r - d * 0.165, t - d * 0.165)
            seg(r + d * 0.165, t + d * 0.165)
        else:
            seg(r, t)
            if double:
                rc = next(g for g in rings if a in g and j in g)
                if d @ (xy[list(rc)].mean(0) - u) < 0:
                    d = -d
                seg(r + d * 0.449 + e * 0.27, t + d * 0.449 - e * 0.27)
    for i, s in labs.items():
        p.label(*xy[i], s, 5.81, "#204682" if s == "N" else "#BC3F2A")



def exposure_series(d,p):
    d.panel(1,3.25,'a')
    d.label(7,3.3,'One chemical, two exposure settings')
    d.txt(172.7,3.3,'1,964 chemicals   ·   816 in both studies',8.5,'right')
    d.data('a_overlap',orig('1/a_overlap'),'source/Fig1/a_overlap.tsv')
    d.rect(1,8,68.6,58.7,'#F3F6F8')
    d.txt(14.7,13.9,'Structure',8.55,'center')
    drawing=example_structure(p,14.45,26.6)
    pd.testing.assert_frame_equal(drawing.reset_index(drop=True),orig('1/a_structure'),check_dtype=False)
    d.data('a_structure',drawing,'source/Fig1/a_structure.tsv')
    d.txt(14.6,39.4,'Acetaminophen',8,'center')
    cross(p,29.0,28.1,1.12)
    for c,x,cell,h,n in [('HepaRG',39.9,'hep',24,1159),('MCF7',59.1,'mcf',6,1621)]:
        d.txt(x,14.0,CNAME[c]+'\n'+str(h)+' h',8.2,'center')
        assert p.icon(cell,x,27.05,18.8,16,'Cell culture')
        d.txt(x,39.4,'n = '+comma(n),8.05,'center')
        d.data('a_levels_'+c,orig('1/a_levels_'+c),'source/Fig1/a_levels_'+c+'.tsv')
    if not p.icon('dose',11.5,55.5,19,17,'Exposure'):
        plate(p,11.5,55.6,17.7)
    d.txt(44.3,47.0,'Nominal concentration (µM)',8.1,'center')
    xs=np.linspace(23.5,65.,8)
    d.line(xs[0],54.7,xs[-1],54.7,DIM,.6)
    for j,x in enumerate(xs):
        use=j in [3,5,7]
        p.pt(x,54.7,1.16 if use else .85,M if use else WHITE,'#34488F' if use else '#7D8792',.5)
        if use:d.txt(x,60.5,str(10**((j-3)//2)),8.1,'center')
    d.txt(1.4,71.7,'969 landmarks among 18,917 measured genes',8.25)
    p.line(72.0,21.74,72.0,52.8,K,.5)
    p.line(69.6,37.3,72.0,37.3,K,.5)
    p.pt(72,37.3,.57,K)
    prof=orig('1/a_profiles')
    assert len(prof)==144
    d.data('a_profiles',prof,'source/Fig1/a_profiles.tsv')
    cmap=mpl.colormaps['RdBu_r']
    genes=prof.gene.unique()
    x0=122.4
    dx,dy=3.33,3.16
    for j,(code,title,band,col) in enumerate([('PR','Predicted RNA','#E9F6F1',VINK),('M','Measured RNA','#EEF0FA',M)]):
        y=8+j*31.1
        center=y+13.74
        d.rect(75,y,87.4,27.55,band)
        p.arrow(72,center,77,center)
        d.txt(87.3,y+3.08,'PRnet' if j==0 else 'TempO-Seq',8.5,'center',bold=True)
        if not j:
            if not p.icon('vc',87.6,center,14.5,13.7,'Response predictor'):lattice(p,87.4,center,2.46)
            d.txt(87.2,y+24.55,'Model output',8.05,'center')
        else:
            if not p.icon('seq',83.0,center,11.7,12.35,'Expression profiling'):plate(p,82.9,center,11.6)
            if not p.icon('rna',94.4,center,8.95,12.8,'RNA readout'):rna(p,94.9,center)
            d.txt(88.4,y+24.55,'Treated vs vehicle',8.0,'center')
        p.arrow(100.36,center,103.67,center)
        d.txt(x0+6*dx,y+3.06,title,8.6,'center',col,True)
        for k,c in enumerate(CT):
            yp=y+6.15+k*(dy*3+.86)
            d.txt(114.3,yp+1.5*dy,CNAME[c],8.0,'right')
            u=prof[(prof.cell==c)&(prof.model==code)]
            assert np.array_equal(u.gene.values,np.tile(genes,3))
            for i,row in enumerate(u['rank'].values.reshape(3,12)):
                d.txt(x0-.7,yp+(i+.5)*dy,[1,10,100][i],8,'right')
                for l,v in enumerate(row):d.rect(x0+dx*l,yp+dy*i,dx+.012,dy+.015,cmap((v+1)/2))
    for i,g in enumerate(genes):
        # Keep the gene symbols legible while giving the response matrices visual priority.
        d.a.text(x0+(i+.35)*dx,67.45,g,fontsize=7.1,ha='right',va='top',
                 rotation=61,fontstyle='italic',color='#657481',zorder=10)
    for i in range(96):
        d.rect(165.3,23.85+i*.26,2.03,.28,cmap(1-i/95))
    for i,t in enumerate(('1','0','−1')):d.txt(168.3,23.85+12.4*i,t,8.05)
    d.txt(168.25,17.25,'Signed\nrank',8.,'center')

def assays(d,p):
    y=82.
    d.panel(1,y,'b')
    d.label(7,y,'Six assays in the 816 shared chemicals')
    a=orig('1/b')
    assert np.array_equal(a.endpoint,EP)
    d.data('b',a,'source/Fig1/b.tsv')
    co=['#494685','#96CEC5','#E4E6EA']
    for x,c,n in zip([100,121.1,145],co,['Active','Inactive','No label']):
        d.rect(x,y-1.11,4.0,2.22,c)
        d.txt(x+5.4,y,n,8.35)
    for x,row in zip(np.linspace(14.7,159.3,6),a.itertuples()):
        readout(p,row.endpoint,x,y+10.95)
        d.txt(x,y+20.02,full[row.endpoint],8.23,'center')
        u=x-12.25
        for n,c in zip([row.positive,row.n-row.positive,816-row.n],co):
            w=24.5*n/816
            d.rect(u,y+24.02,w+.01,2.35,c)
            u+=w
        d.txt(x,y+30.42,str(row.positive)+' / '+str(row.n),8.17,'center')


def selection(d,p):
    y=120.7
    d.panel(1,y,'c')
    d.label(7,y,'Scaffolds held out together')
    d.panel(88,y,'d')
    d.label(94,y,'Reranking candidates for 26 tests')
    folds=orig('1/c_folds')
    d.data('c_folds',folds,'source/Fig1/c_folds.tsv')
    x=np.arange(5)*16.55+9.75
    d.txt(x[:4].mean(),y+6.28,'Training and validation',8.3,'center')
    d.txt(x[-1]+1,y+6.28,'Test fold',8.3,'center')
    for i,(xx,fold) in enumerate(zip(x,folds.itertuples())):
        d.rect(xx-7.94,y+9,15.88,11.2,'#EFF2F4' if i<4 else '#DBE7FD')
        core(p,fold.scaffold,xx,y+14.6)
    data=P.parent/'panels/ranking/results/decisions.tsv.gz'
    t=pd.read_table(data,float_precision='round_trip',low_memory=False).query("context=='MCF7' & outer_fold==3 & endpoint=='MMP' & design=='paired'").sort_values('rank').reset_index(drop=True)
    t=t[['parent_key','context','endpoint','outer_fold','selected','y','slots','rank','candidate','structure','eight','measured','take_structure','take_eight','take_measured']].rename(columns={'structure':'QS','eight':'QS+V','measured':'QS+M','take_structure':'take_baseline','take_eight':'take_predicted'})
    t['protected']=t['rank']<=t.slots//2
    assert t.selected.eq('DIC').all()
    assert t.y[t.take_baseline].sum()==19 and t.y[t.take_measured].sum()==18
    assert len(t)==261 and t.slots.nunique()==1 and t.slots.iat[0]==26
    assert t.candidate.sum()==26 and t.protected.sum()==13
    t['example']=t.parent_key.eq(ID)
    t['rerank']=t['QS+M'].where(t.candidate).rank(ascending=False)
    ex=only(t,example=True)
    assert ex['rank']==37 and ex.rerank==22 and not ex.take_measured and ex.y==0
    d.data('c_scores',t[['parent_key','outer_fold','y','QS','QS+V','QS+M','endpoint','context','example','selected']],'panels/ranking/results/decisions.tsv.gz')
    d.txt(1.6,y+25.4,'MMP with MCF-7 RNA (n = 261)',8.13)
    d.key(56.9,y+25.4,(GOLD,'o',True),'Acetaminophen',8.1)
    grid=np.linspace(0,1,241)
    for j,(g,col,edge,name) in enumerate([('QS',S,S,'Ensemble'),('QS+V',V,VINK,'+ Predicted RNA'),('QS+M',M,M,'+ Measured RNA')]):
        v=stats.gaussian_kde(t[g].to_numpy(),bw_method=.18)
        den=v(grid)+v(-grid)+v(2-grid)
        den/=den.max()
        xx=30.2+grid*51.9
        yy=y+34.7+7.48*j
        d.txt(28.3,yy-2.1,name,8.12,'right')
        d.a.fill_between(xx,yy-den*5.3,yy,color=col,alpha=.49,edgecolor='none',zorder=3)
        d.poly(xx,yy-den*5.3,c=edge,lw=.68,z=5)
        d.line(xx[0],yy,xx[-1],yy,DIM,.43,z=4)
        d.dot(xx[0]+51.9*ex[g],yy-.97,(GOLD,'o',True),5.3,z=7)
    for v in np.arange(0,1.01,.25):
        xx=30.2+51.9*v
        d.line(xx,yy,xx,yy+1.05,DIM,.49)
        d.txt(xx,yy+3.41,str(v).rstrip('0').rstrip('.'),8,'center')
    d.txt(56.2,y+58.8,'Predicted probability of activity',8.3,'center')
    d.data('d',t,'panels/ranking/results/decisions.tsv.gz')
    d.txt(131,y+6.28,'MMP screening with measured RNA',8.3,'center')
    x0,x1=101.7,172.3
    f=lambda r:x0+(r-.5)/60*(x1-x0)
    y0,y1=y+11,y+38
    yv=lambda v:y1-(v-.52)/.48*(y1-y0)
    for a,b,color in [(.5,13.5,'#D7E8F0'),(13.5,39.5,'#E3E6F7')]:
        d.rect(f(a),y0,f(b)-f(a),y1-y0,color)
    d.line(x0,y0,x0,y1,DIM,.48)
    d.line(x0,y1,x1,y1,DIM,.48)
    for val in (.6,.8,1.0):
        d.line(x0-1,yv(val),x0,yv(val),DIM,.5)
        d.txt(x0-1.7,yv(val),nice(val,1),8,'right')
    d.txt(89.7,(y0+y1)/2,'Ensemble score',8.1,'center',rot=90)
    d.poly(f(t['rank'][:60].to_numpy()),yv(t.QS[:60].to_numpy()),S,.96)
    d.line(f(26.5),y0,f(26.5),y1,S,.55,(0,(2.55,1.9)))
    d.txt(f(7.0),y+32.0,'Keep\n13',8.15,'center',S,True)
    d.txt(f(26.5),y+14.3,'Profile 26',8.2,'center',M,True,bbox=dict(facecolor='#E3E6F7',edgecolor='none',pad=.75))
    d.dot(f(37),yv(ex.QS),(GOLD,'o',True),5.3)
    d.line(f(37)+1,yv(ex.QS)-1,f(43.25),y+19.35,DIM,.48)
    d.txt(f(43.65),y+17.45,'37 overall\n22 of 26',8.1)
    for val in [1,13,26,39,50,60]:
        d.line(f(val),y1,f(val),y1+1.1,DIM,.5)
        d.txt(f(val),y1+3.45,val,8.,'center')
    d.txt(x0-1.5,y+47.5,'Tested',8.0,'right')
    for record in t.iloc[:60].itertuples(index=False):
        xx=f(record.rank)
        col=S if record.protected else M if record.take_measured else '#DEE1E4'
        d.rect(xx-.47,y+46.05,.94,2.61,col)
    d.line(f(14)-.47,y+50.2,f(39)+.47,y+50.2,M,.64)
    d.txt(f(26.5),y+53.2,'Select 13 by QSAR + measured RNA',8.22,'center',M)
    d.txt((x0+x1)/2,y+58.8,'Rank by ensemble score (first 60)',8.3,'center')
def overview(local=False):
    d=Drawing('1proof' if local else '1',182.8)
    p=Art(d,local)
    exposure_series(d,p)
    assays(d,p)
    selection(d,p)
    d.save()

