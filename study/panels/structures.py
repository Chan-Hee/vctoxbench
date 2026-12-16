"""Draw RDKit's atom and bond paths as vector artwork, preserving aligned common substructures."""
import xml.etree.ElementTree as ET
from fontTools.svgLib.path import parse_path
from fontTools.pens.basePen import BasePen
from matplotlib.path import Path
from matplotlib.patches import PathPatch
from rdkit import Chem
from rdkit.Chem import rdDepictor
from rdkit.Chem.Draw import rdMolDraw2D as rd
class Pen(BasePen):
    def __init__(self):
        super().__init__(None);self.points=[];self.actions=[]
    def put(self,p,c):self.points.append(p);self.actions.append(c)
    def _moveTo(self,p):self.first=p;self.put(p,Path.MOVETO)
    def _lineTo(self,p):self.put(p,Path.LINETO)
    def _curveToOne(self,a,b,c):
        for pt in [a,b,c]:self.put(pt,Path.CURVE4)
    def _qCurveToOne(self,a,b):
        for pt in [a,b]:self.put(pt,Path.CURVE3)
    def _closePath(self):self.put(self.first,Path.CLOSEPOLY)
def draw_molecule(p,smiles,assay,cx,cy,width,height):
    mol=Chem.MolFromSmiles(smiles)
    core=Chem.MolFromSmiles({'ARE':'Nc1ccc(Cl)cc1','MMP':'O=C(c1ccccc1)c1ccccc1'}[assay])
    assert mol.HasSubstructMatch(core)
    rdDepictor.Compute2DCoords(core,canonOrient=True)
    rdDepictor.GenerateDepictionMatching2DStructure(mol,core)
    scale=18
    w,h=round(width*scale),round(height*scale)
    drawer=rd.MolDraw2DSVG(w,h)
    d=drawer.drawOptions()
    d.clearBackground=False;d.padding=.028;d.bondLineWidth=2.35
    d.fixedFontSize=round(2.62*scale)
    d.fixedBondLength=round(scale*(3.04 if assay=='MMP' else 3.6))
    d.updateAtomPalette({6:(.08,.09,.12),7:(.12,.32,.69),8:(.80,.21,.23),17:(.0,.48,.32)})
    drawer.DrawMolecule(mol);drawer.FinishDrawing()
    root=ET.fromstring(drawer.GetDrawingText())
    ax=p.axes(cx-width*.5,cy-height*.5,width,height,show=False)
    ax.set(xlim=(0,w),ylim=(h,0))
    n=0
    for elem in root:
        if not elem.tag.endswith('path'):continue
        style=dict(v.split(':') for v in elem.attrib.get('style','').split(';') if ':' in v)
        fill=style.get('fill',elem.get('fill','none'));stroke=style.get('stroke','none')
        pen=Pen();parse_path(elem.attrib['d'],pen)
        patch=PathPatch(Path(pen.points,pen.actions),lw=.53 if stroke!='none' else 0,edgecolor=stroke,facecolor=fill,capstyle='round',joinstyle='round')
        ax.add_patch(patch);n+=1
    assert n>8
