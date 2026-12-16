"""Join the two PDF proofs for internal reading, preserving their page images and links."""
from pathlib import Path
import argparse
import collections
import hashlib
import re
import pymupdf as pdf


def rendered(page):
    pix = page.get_pixmap(dpi=120, alpha=False)
    return hashlib.sha256(pix.samples_mv).digest()


def destinations(d, start):
    targets = {}
    for _, text, page in d.get_toc():
        hit = re.match(r'(?:Supplementary )?(Fig\.|Table|Note)\s+(S?\d+)\b', text)
        if hit:
            targets[hit.groups()] = start + page - 1
    return targets


def add_links(page, targets):
    text, data = '', []
    for block in page.get_text('rawdict', flags=pdf.TEXTFLAGS_RAWDICT & ~pdf.TEXT_PRESERVE_IMAGES)['blocks']:
        for line in block.get('lines', []):
            chars = [c for span in line['spans'] for c in span['chars']]
            text += ''.join(c['c'] for c in chars) + '\n'
            data.extend(chars + [None])
    boxes = {}
    def mark(start, stop, dest):
        box = pdf.Rect()
        for c in data[start:stop]+[None]:
            if c is None:
                if not box.is_empty:
                    boxes[tuple(box)] = dest
                box = pdf.Rect()
            else:
                box.include_rect(c['bbox'])
    token = r'(S?\d+)(?:[a-j](?:[,–][a-j])*)?\b'
    for q in re.finditer(r'\b(Figs?\.|Tables?|Notes?|Resources?)\s+'+token, text):
        tag = q[1].replace('Figs.', 'Fig.').rstrip('s')
        key = (tag, q[2])
        if key not in targets:
            continue
        mark(q.start(), q.end(), targets[key])
        if q[1] in ('Figs.', 'Tables', 'Notes', 'Resources'):
            pos = q.end()
            while more := re.match(r'(?:,\s*(?:and\s+)?|\s+and\s+|–)('+token+r')', text[pos:]):
                key = (tag,more[2])
                if key not in targets:
                    break
                mark(pos+more.start(1),pos+more.end(1),targets[key])
                pos += more.end()
    for key, dest in boxes.items():
        page.insert_link({'kind':pdf.LINK_GOTO,'from':pdf.Rect(key),'page':dest,'to':pdf.Point(0,0)})
    return sorted(boxes.values())


def build(main, supp, output):
    documents=[pdf.open(main),pdf.open(supp)]
    n=len(documents[0])
    to_main=destinations(documents[0],0)
    to_supp=destinations(documents[1],n)
    expected = {'Fig.':41,'Table':17,'Note':22}
    catalogues = {('Table', '1'), ('Table', '2')}
    assert catalogues <= set(to_main) or catalogues <= set(to_supp)
    assert not set(to_main).intersection(to_supp)
    assert set(to_main)-catalogues=={('Fig.',str(i)) for i in range(1,7)}
    assert set(to_supp)-catalogues=={(k,prefix+str(i)) for k,n0 in expected.items()
                                     for prefix in ['' if k=='Note' else 'S'] for i in range(1,n0+1)}
    to_supp['Resource','1']=n
    d=pdf.open()
    toc=[]
    original=[]
    links=[]
    for doc, title in zip(documents,['Manuscript','Supplementary information']):
        offset=len(d)
        toc.append([1,title,offset+1])
        toc.extend([h+1,t,p+offset] for h,t,p in doc.get_toc())
        d.insert_pdf(doc)
        for pg in doc:
            # insert_pdf omits the page transparency group used for compositing coloured text.
            kind, value = doc.xref_get_key(pg.xref, 'Group')
            if kind != 'null':
                if kind != 'dict' or re.search(r'\d+ \d+ R', value):
                    raise ValueError('Unexpected indirect transparency group')
                d.xref_set_key(d.page_xref(offset + pg.number), 'Group', value)
            original.append(rendered(pg))
            links.append([(l['kind'],l.get('page',-1)+offset if l['kind']==pdf.LINK_GOTO else l['uri']) for l in pg.get_links()])
    meta=documents[0].metadata.copy()
    meta['subject']='Manuscript and supplementary information for author review'
    d.set_metadata(meta)
    d.set_toc(toc,collapse=2)
    d.set_page_labels([{'startpage':0,'prefix':'','style':'D','firstpagenum':1},
                       {'startpage':n,'prefix':'S','style':'D','firstpagenum':1}])
    added=collections.Counter()
    for i in range(len(d)):
        more=add_links(d[i],to_supp if i<n else to_main)
        added['to_supplement' if i<n else 'to_manuscript']+=len(more)
        links[i].extend([(pdf.LINK_GOTO,j) for j in more])
    d.save(output,garbage=2,deflate=True)
    d.close()
    with pdf.open(output) as merged:
        assert len(merged)==len(original) and merged.get_toc()==toc
        for k,pg in enumerate(merged):
            assert rendered(pg)==original[k],k
            actual=[(l['kind'], l['page'] if l['kind']==pdf.LINK_GOTO else l['uri']) for l in pg.get_links()]
            assert sorted(actual)==sorted(links[k]), (k,len(actual),len(links[k]))
            assert all(0<=q<len(merged) for key,q in actual if key==pdf.LINK_GOTO)
        print(len(merged),'pages,',len(toc),'bookmarks,',sum(map(len,links)),'verified links,',dict(added))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('manuscript',type=Path)
    parser.add_argument('supplement',type=Path)
    parser.add_argument('combined',type=Path)
    args=parser.parse_args()
    build(args.manuscript,args.supplement,args.combined)

