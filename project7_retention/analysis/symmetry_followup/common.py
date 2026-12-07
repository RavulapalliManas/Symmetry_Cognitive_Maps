"""Shared helpers of the symmetry follow-up (ledger section 41, workstream P). Thread caps are set before numpy."""
from __future__ import annotations

import os
import sys
from pathlib import Path

for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_v] = str(min(4, int(os.environ.get(_v, 4))))
REPO = Path(__file__).resolve().parents[3]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

import csv  # noqa: E402

import numpy as np  # noqa: E402

P = Path.home() / 'symm/results/project7/coverage_20261124/P'
SCRATCH = Path('/mnt/data/manasvenkatasairavulapalli/symm/scratch')
SIDE_IN = Path.home() / 'symm/scratch/p7_side_inputs'
STORE_TR = SIDE_IN / 'data/compartment/translation'
R2 = Path.home() / 'symm/results/project7/side_retention_20261118_r2'
X0 = SCRATCH / 'p7_x0'
SYM = X0 / 'data/data/symmetry'
COMP = X0 / 'data/data/compartment'


def tr_ckpt(seed, step):
    if step == 80000:
        return SIDE_IN / f'runs_l40s/j3_comp/compartment/translation/seed_{seed}/ckpt_80000.pt'
    return X0 / f'orig/runs_l40s/j3_comp/compartment/translation/seed_{seed}/ckpt_{step}.pt'


def write_csv(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, 'x', newline='') as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def tci(v, level=0.95):
    """(mean, lo, hi, n) Student-t interval over finite values."""
    from scipy import stats
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    n = len(v)
    if n < 2:
        return (float(v.mean()) if n else np.nan), np.nan, np.nan, n
    m, se = v.mean(), v.std(ddof=1) / np.sqrt(n)
    q = stats.t.ppf(0.5 + level / 2, n - 1)
    return float(m), float(m - q * se), float(m + q * se), n


def ratio_f(proj, dqq):
    """F = sum(dp.dq)/sum(dq.dq); NaN without denominator."""
    s = float(np.sum(dqq))
    return float(np.sum(proj)) / s if s > 0 else np.nan
