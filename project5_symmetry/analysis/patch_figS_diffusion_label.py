#!/usr/bin/env python3
"""Relabel 's2/parity' as 's2/flip' in figures/figS_diffusion.pdf without re-rendering it.
figS_diffusion cannot be regenerated: it needs the original-sweep checkpoints (seeds 0-9), which are not on
cpu-angad. A white box covers the old label (located with pdftotext -bbox) and the new label is drawn in the
same place. Idempotent: reads figS_diffusion_orig.pdf if present and writes figS_diffusion.pdf."""
import io, re, shutil, subprocess
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pypdf
FIG = Path('Report/elife/figures'); src, orig = FIG / 'figS_diffusion.pdf', FIG / 'figS_diffusion_orig.pdf'
if not orig.exists():
    shutil.copy(src, orig)
bbox = subprocess.run(['pdftotext', '-bbox', str(orig), '-'], capture_output=True, text=True).stdout
W, H = map(float, re.search(r'<page width="([\d.]+)" height="([\d.]+)"', bbox).groups())
x0, y0, x1, y1 = map(float, re.search(r'xMin="([\d.]+)" yMin="([\d.]+)" xMax="([\d.]+)" yMax="([\d.]+)">s2/parity<', bbox).groups())
ref = re.search(r'xMin="([\d.]+)" yMin="[\d.]+" xMax="([\d.]+)" yMax="[\d.]+">s2/full<', bbox)
import matplotlib.font_manager as fm
from matplotlib.textpath import TextPath
w10 = TextPath((0, 0), 's2/full', size=10).get_extents().width     # width of 's2/full' at 10 pt in this font
size = 10.0 * (float(ref.group(2)) - float(ref.group(1))) / w10    # match the original label's rendered width
fig = plt.figure(figsize=(W / 72, H / 72), dpi=72)
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(H, 0); ax.axis('off')
ax.add_patch(plt.Rectangle((x0 - 0.5, y0), x1 - x0 + 1.0, y1 - y0, color='white', zorder=1))
ax.text(x0, (y0 + y1) / 2 + 2.6, 's2/flip', fontsize=size, ha='left', va='center', color='black', zorder=2)
buf = io.BytesIO(); fig.savefig(buf, format='pdf', transparent=True); buf.seek(0)
page = pypdf.PdfReader(orig).pages[0]; page.merge_page(pypdf.PdfReader(buf).pages[0])
w = pypdf.PdfWriter(); w.add_page(page)
with open(src, 'wb') as f:
    w.write(f)
print('patched', src, 'font', round(size, 2))
