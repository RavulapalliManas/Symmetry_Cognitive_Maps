"""Reconcile independently scored intervals, runtime replays, and the width criterion."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

p = Path(sys.argv[1])
x = pd.read_csv(p / 'development_geometry.csv')
a = pd.read_csv(p / 'development_alignment.csv')
w = pd.read_csv(p / 'development_width.csv')
d = pd.read_csv(p / 'development_delay.csv')
local = pd.read_csv(p / 'development_localize.csv')
assert len(x) == 480 and x.groupby(['seed', 'room', 'stage']).size().eq(24).all()
assert x.sha.str.len().eq(64).all()
assert len(w) == 40 and len(d) == 140 and len(local) == 560
with np.load(p / 'development_matrices.npz') as m:
    i, j = np.searchsorted(m['times'], [19356, 49850])
    for row in a.itertuples():
        for name, reconstruction in [('shape', row.shape_direct), ('axis', row.axis_direct)]:
            value = m[f'{row.room}_{row.seed}_{row.stage}_{name}'][i, j]
            np.testing.assert_allclose(value, reconstruction, rtol=0., atol=1e-10)
for row in w[w.width == 1000].itertuples():
    delay = 0 if row.stage == 'arrival' else 16
    replay = d[(d.seed == row.seed) & (d.room == row.room) & (d.motion == 'turn') & (d.delay == delay)]
    np.testing.assert_allclose(replay[['shape', 'axes']].iloc[0], [row.shape, row.axes], rtol=0., atol=1e-10)
# The room-wise and checkpoint-wise computation must recover the between-checkpoint statistic.
by_room = local.groupby(['weight', 'motion', 'seed', 'delay']).between.mean()
by_run = d.set_index(['room', 'motion', 'seed', 'delay'])['shape'].sort_index()
np.testing.assert_allclose(by_room.sort_index().to_numpy(), by_run.to_numpy(), rtol=0., atol=1e-10)
for (width, stage), g in w.groupby(['width', 'stage']):
    report = g[g.room == 1].set_index('seed')
    predict = g[g.room == 0].set_index('seed')
    keep = (report['shape'] >= .9) & (report['axes'] < predict['axes'])
    print(width, stage, int(keep.sum()), '/', len(keep), 'missed seeds', list(keep.index[~keep]))
