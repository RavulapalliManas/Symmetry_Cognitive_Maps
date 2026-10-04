"""Flag overprinted text in a PDF (for example a table caption printed over a figure caption).

Uses `pdftotext -bbox` word boxes; reports word pairs whose boxes intersect by more than 2 pt in both
directions. Validated 2026-10-04 on the bioRxiv build of commit 67aa4eef, where it finds exactly the three
reported collisions (Tables 1, 2, 4 over Figs. 2, 3, 8, pages 5, 6, 10). Math such as a root sign next to an
equals sign also intersects; such pairs are listed so a person can dismiss them.

    python3 scratch/rewrite/check_text_overlap.py Report/biorxiv/main.pdf
"""
import re, subprocess, sys, tempfile

pdf = sys.argv[1]
with tempfile.NamedTemporaryFile(suffix='.html') as f:
    subprocess.run(['pdftotext', '-bbox', pdf, f.name], check=True)
    html = open(f.name, encoding='utf-8', errors='replace').read()
WORD = r'xMin="([\d.]+)" yMin="([\d.]+)" xMax="([\d.]+)" yMax="([\d.]+)">([^<]*)<'
total = 0
for i, page in enumerate(html.split('<page ')[1:], 1):
    ws = sorted([(float(a), float(b), float(c), float(d), w) for a, b, c, d, w in re.findall(WORD, page)],
                key=lambda t: (t[1], t[0]))
    pairs = []
    for a in range(len(ws)):
        for b in range(a + 1, min(a + 40, len(ws))):
            x0, y0, x1, y1, w = ws[a]; X0, Y0, X1, Y1, W = ws[b]
            if Y0 > y1:
                break
            if min(x1, X1) - max(x0, X0) > 2 and min(y1, Y1) - max(y0, Y0) > 2:
                pairs.append((w, W))
    if pairs:
        total += len(pairs)
        print(f'page {i}: {len(pairs)} overlapping word pairs, e.g. {pairs[:4]}')
print(f'{pdf}: {total} overlapping word pairs')
