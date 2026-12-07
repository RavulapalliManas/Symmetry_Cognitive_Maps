"""Build a cross-network response surface from individual native room logits."""
from pathlib import Path
import numpy as np
import pandas as pd
here=Path(__file__).resolve().parents[2]/'reports'
data=here/'data'
rows=[]
for f in sorted((data/'feedback_plane').glob('*.npz')):
    with np.load(f) as d:
        for i in range(5):
            for j in range(5):
                for t in (0,1,4,16,32):
                    a,b=d[f'g{i}v{j}_{t}']
                    rows.append(dict(seed=int(f.stem[-2:]),room_gain=i/4,report_gain=j/4,time=t,
                                     individual=((a<0).mean()+(b>0).mean())/2,
                                     inverted=((a>0)&(b<0)).mean(),correct=((a<0)&(b>0)).mean()))
x=pd.DataFrame(rows)
assert len(x)==625
x.to_csv(data/'feedback_plane.csv',index=False)
parts=[]
for t,title in [(0,'Immediately after edit'),(16,'After 16 shared inputs')]:
    z=x[x.time==t].groupby(['room_gain','report_gain']).individual.median()
    lines=''
    for i in range(5):
        for j in range(5):
            val=z[j/4,i/4];color='#236f80' if val>=.85 else '#a94827' if val<=.15 else '#d5cbb6'
            lines+=f'<rect x="{48+42*i}" y="{16+33*(4-j)}" width="40" height="31" fill="{color}"/><text x="{68+42*i}" y="{36+33*(4-j)}" text-anchor="middle" fill="{("white" if color!="#d5cbb6" else "#17242b")}">{val:.0%}</text>'
    for k in range(5):
        lines+=f'<text x="{68+42*k}" y="198" text-anchor="middle">{k*25}</text><text x="41" y="{36+33*(4-k)}" text-anchor="end">{k*25}</text>'
    parts.append(f'<section><strong>{title}</strong><svg viewBox="0 0 272 225" role="img" aria-label="{title}, percentage of correct individual room reports">{lines}<text x="155" y="219" text-anchor="middle">Report coordinate retained (%)</text><text transform="translate(12,101)rotate(-90)" text-anchor="middle">Room axis retained (%)</text></svg></section>')
page='<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><style>:root{font:15px system-ui,sans-serif;color:var(--foreground,#263440)}body{margin:0}main{display:flex;flex-wrap:wrap;gap:14px}section{flex:1;min-width:235px}svg{width:100%;height:236px}svg text{font:11px system-ui;fill:currentColor}svg text[fill]{fill:attr(fill)}svg text[fill="white"]{fill:white}p{line-height:1.4;font-size:.87rem}h3{font-size:1.02rem}</style><h3>Which room will the network report?</h3><main>'+''.join(parts)+'</main><p>Each number is the percentage of correct individual reports, median across five 500-unit networks. Each axis ranges from the shared midpoint (0%) to the original coordinate (100%). Both rooms receive the same turns after the edit.</p>'
(here/'figures'/'feedback_plane.html').write_text(page)
print(x[x.time==16].groupby(['room_gain','report_gain']).individual.median().unstack().round(3))
