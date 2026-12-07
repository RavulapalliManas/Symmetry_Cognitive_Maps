"""Build the standalone UMAP explorer from checkpoint coordinates and input-order tests."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

here=Path(__file__).resolve().parent
reports=here.parents[1]/'reports'
base=reports/'data'
nn=json.loads((base/'input_umap_neighbors.json').read_text())
order=pd.read_csv(base/'input_history_500_20261125271_order.csv').query('delay==16')
bundle=dict(maps={},views=nn['views'],measured=sorted(order.step.unique().tolist()),top=1.5)
for f in sorted((base/'input_umap').glob('*_42.json')):
    data=json.loads(f.read_text())
    name=f.stem.removesuffix('_42')
    _,_,weight,seed=name.split('_')
    s=order[(order.weight==int(weight[1:]))&(order.seed==int(seed[1:]))].sort_values('step')
    bundle['times'],bundle['xy']=data['times'],data['xy']
    bundle['maps'][name]=dict(z=np.round(data['points'],4).tolist(),nn=nn[name],
                              quality=np.mean(np.array(data['scores'])[0,:,:,0],axis=1).tolist(),
                              curves=[s[k].round(6).tolist() for k in ['order_edges','context_order_edges']])
dose=pd.read_csv(base/'input_dose.csv')
bundle['dose']={}
for (seed,time),rows in dose.groupby(['seed','time']):
    rows=rows.sort_values('dose')
    bundle['dose'][f'{seed}_{time}']=[rows[k].round(6).tolist() for k in ('source_near','target_near')]
assert len(bundle['maps'])==10 and order.order_edges.max()<bundle['top']
(reports/'figures'/'input_history_umap.html').write_text((here/'input_history_view.html').read_text().replace(
    '/*DATA*/',json.dumps(bundle,separators=(',',':'))))
