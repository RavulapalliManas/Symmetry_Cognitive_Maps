"""Trim and center editable print figures and verify vector text preservation."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import re
import subprocess
import sys

import pdfplumber
from pypdf import PdfReader, PdfWriter, Transformation

from render_publication_sources import WIDTH

MM_TO_PT = 72 / 25.4


def text(path):
    return subprocess.check_output(["pdftotext","-raw",str(path),"-"],text=True)


def numbers(t):
    return Counter(re.findall(r"(?<![A-Za-z])[-+]?\d+(?:\.\d+)?",t.replace("−","-")))


def render(item, dest, work, prior):
    tmp=work/item.name
    p=subprocess.run(["pdfcrop","--margins","3",str(item),str(tmp)],
                     capture_output=True,text=True,check=True)
    (work/(item.stem+".crop.log")).write_text(p.stdout+p.stderr)
    source=PdfReader(tmp)
    assert len(source.pages)==1
    panel=source.pages[0]
    w,h=float(panel.mediabox.width),float(panel.mediabox.height)
    width=WIDTH.get(item.name,176)*MM_TO_PT
    scale=min(1.,width/w,168*MM_TO_PT/h)
    height=h*scale
    writer=PdfWriter()
    page=writer.add_blank_page(width=width,height=height)
    page.merge_transformed_page(panel,Transformation().scale(scale).translate((width-w*scale)/2,0))
    output=dest/item.name
    with output.open("wb") as f:
        writer.write(f)
    x,y=text(item),text(output)
    original=prior/item.name
    old=text(original) if original.exists() else None
    if Counter(x.split())!=Counter(y.split()):
        # Poppler can change text line boundaries after affine scaling; test numbers
        # independently and preserve the result instead of substituting an image.
        assert numbers(x)==numbers(y),item.name
    with pdfplumber.open(output) as f:
        glyphs=[float(c["size"]) for c in f.pages[0].chars if c["text"].strip() and c["upright"]]
        image_count=len(f.pages[0].images)
    return dict(name=item.name,width_mm=width/MM_TO_PT,height_mm=height/MM_TO_PT,
                min_upright_glyph_pt=min(glyphs,default=None),
                glyphs=len(glyphs),glyphs_below_5pt=sum(g<4.98 for g in glyphs),
                source_redrawn=original.exists(),images=image_count,
                numeric_tokens_preserved_from_redraw=numbers(x)==numbers(y),
                old_numeric_tokens_removed=dict(numbers(old)-numbers(x)) if old else {},
                old_numeric_tokens_added=dict(numbers(x)-numbers(old)) if old else {},
                source_sha256=sha256(item.read_bytes()).hexdigest(),
                artwork_sha256=sha256(output.read_bytes()).hexdigest())


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("source",type=Path)
    p.add_argument("prior",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("audit",type=Path)
    a=p.parse_args()
    a.out.mkdir(exist_ok=True)
    stage=a.audit/"cropped"
    stage.mkdir(exist_ok=True)
    with ThreadPoolExecutor(max_workers=3) as e:
        jobs=list(e.map(lambda path:render(path,a.out,stage,a.prior),sorted(a.source.glob("*.pdf"))))
    (a.audit/"publication_audit.json").write_text(json.dumps(jobs,indent=2))
    print(f"{len(jobs)} editable print figures")
