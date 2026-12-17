"""Export the 24 submitted graphics from a full graphics replay (optional PyMuPDF)."""
import argparse
from pathlib import Path
import re
import pymupdf as pdf
FULL_IDS=(1,13,8,14,25,2,9,35,28,20,36,38,39,23,41,34,40,15)
def export(source,destination,replace=False):
    source=source.resolve()
    destination=destination.resolve()
    if destination==source or destination in source.parents or source in destination.parents:
        raise ValueError('Choose a separate directory.')
    destination.mkdir(exist_ok=replace,parents=True)
    for folder, ids, fmt in [('Figures',range(1,7),'Fig'),('Supplementary_Figures',FULL_IDS,'FigS')]:
        (destination/folder).mkdir(exist_ok=True)
        for j,i in enumerate(ids,1):
            old=source/folder/f'{fmt}{i}.pdf'
            new=destination/folder/f'{fmt}{j}.pdf'
            with pdf.open(old) as page:
                if len(page)!=1:raise ValueError(old)
                meta=page.metadata
                if re.fullmatch(r'FigS\d+',meta['title']) and meta['title']!=new.stem:
                    meta['title']=new.stem
                    page.set_metadata(meta)
                    data=page.tobytes(no_new_id=True, garbage=0)
                else:data=old.read_bytes()
            new.write_bytes(data)
            with pdf.open(new) as d, pdf.open(old) as src:
                if not d[0].get_pixmap(dpi=144).samples == src[0].get_pixmap(dpi=144).samples:
                    raise ValueError('Raster mismatch in '+new.name)
                assert d[0].get_text()==src[0].get_text()
                title=d.metadata['title']
                if re.fullmatch(r'FigS\d+',title) and title!=new.stem:raise ValueError(title)
    print('Verified 24 publication figures in',destination)
if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('edition',type=Path,help='Edition directory with Figures/ and Supplementary_Figures/')
    ap.add_argument('destination',type=Path,help='New output directory')
    ns=ap.parse_args()
    export(ns.edition,ns.destination)
