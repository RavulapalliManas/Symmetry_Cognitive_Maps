"""Render matched adaptation outcomes, in native pixel MSE, with a common scale."""
from pathlib import Path
import pandas as pd
p=Path(__file__).resolve().parents[2]/'reports'
x=pd.read_csv(p/'data/compass_groups.csv')
v=x.groupby(['arm','offset']).mse.median().unstack()
names={'ctrl':'Ordinary compass','aug':'Ordinary + 180°','quarter':'Ordinary + 90°','all':'All four conventions'}
parts=[]
for arm,label in names.items():
    row='<tr><th>'+label+'</th>'
    for k in range(4):
        n=v.loc[arm,k]
        row+=f'<td><b>{n:.4f}</b><div class="track"><div style="width:{100*n/.035:.1f}%"></div></div></td>'
    parts.append(row+'</tr>')
page='''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><style>:root{font:15px system-ui,sans-serif;color:var(--foreground,#233748)}body{margin:0}h3{font-size:1.08rem;margin:.4em 0}p{font-size:.86rem;line-height:1.45}table{border-collapse:collapse;width:100%;table-layout:fixed}th,td{text-align:left;padding:8px 5px}th:first-child{width:30%}th{font-size:.85rem}td b{font:14px ui-monospace,monospace}.track{margin-top:4px;width:100%;height:6px;background:#c7ced280}.track div{height:6px;background:#427f97}tr+tr{border-top:1px solid #9aa9b144}</style><h3>Which compass conventions generalize to held-out places?</h3><table><tr><th>Training inputs</th><th>0° test</th><th>+90°</th><th>180°</th><th>−90°</th></tr>'''+''.join(parts)+'''</table><p>Median next-view mean squared error across five matched networks; lower is better. Compass conventions differ across rows. Pixels, movements, targets and training budget are identical.</p></html>'''
(p/'figures/compass_adaptation.html').write_text(page)
print(v.round(5))
d=x[x.offset==2].pivot(index='seed',columns='arm',values='mse')
print('quarter to half transfer',(d.ctrl-d.quarter)/(d.ctrl-d.aug))
