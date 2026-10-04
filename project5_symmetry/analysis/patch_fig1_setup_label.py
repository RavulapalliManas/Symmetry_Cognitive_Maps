#!/usr/bin/env python3
"""Relabel the signal 'parity' as 'half' in figures/fig1_setup.pdf without re-rendering it.

fig1_setup cannot be regenerated: its rate-map file (rate_maps.npz) is not in the repository or on
cpu-angad. This script overlays a white box on the word 'parity' (located with pdftotext -bbox) and
writes 'half' in the same place, colour and weight (HD_COLOR['parity'], bold, 7.5 pt, as in
make_paper_figures.fig1_setup). Vector content is kept. Run from project5_symmetry/; idempotent: it reads
fig1_setup_orig.pdf if present (the untouched original) and writes fig1_setup.pdf.
"""
import io
import re
import shutil
import subprocess
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pypdf

FIG = Path('Report/elife/figures')
src, orig = FIG / 'fig1_setup.pdf', FIG / 'fig1_setup_orig.pdf'
if not orig.exists():
    shutil.copy(src, orig)
bbox = subprocess.run(['pdftotext', '-bbox', str(orig), '-'], capture_output=True, text=True).stdout
W, H = map(float, re.search(r'<page width="([\d.]+)" height="([\d.]+)"', bbox).groups())
x0, y0, x1, y1 = map(float, re.search(
    r'xMin="([\d.]+)" yMin="([\d.]+)" xMax="([\d.]+)" yMax="([\d.]+)">parity<', bbox).groups())

fig = plt.figure(figsize=(W / 72, H / 72), dpi=72)
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(H, 0); ax.axis('off')
ax.add_patch(plt.Rectangle((x0 - 1.0, y0 - 1.0), x1 - x0 + 2, y1 - y0 + 1.2, color='white', zorder=1))
plt.rcParams['font.family'] = 'Arial'
ax.text((x0 + x1) / 2, (y0 + y1) / 2, 'half', color='#3A6B6B', fontweight='bold', fontsize=7.5,
        ha='center', va='center', zorder=2)
buf = io.BytesIO(); fig.savefig(buf, format='pdf', transparent=True); buf.seek(0)

page = pypdf.PdfReader(orig).pages[0]
page.merge_page(pypdf.PdfReader(buf).pages[0])
w = pypdf.PdfWriter(); w.add_page(page)
with open(src, 'wb') as f:
    w.write(f)
print('patched', src, 'box', round(x0, 1), round(y0, 1), round(x1, 1), round(y1, 1))
