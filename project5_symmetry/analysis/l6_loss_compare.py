"""L6: final training loss (mean of the last 50 logged losses) per network, context model vs
the j6 pRNN baseline at the same store and seed; plus |W_gc| (Frobenius) at the end when logged.

--pairs: <ctx-root-glob-store>=<j6 store>, e.g. weakbreak/d0p86=weakbreak/d0p86 (pilot) or
IM/t1=weakbreak/d0p86 (L6b). Writes one row per (ctx net, paired j6 net).
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np


def final_loss(p):
    L = json.load(open(p))
    return float(np.mean(L['loss'][-50:])), (L.get('gc_norm') or [float('nan')])[-1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ctx-root', required=True)
    ap.add_argument('--j6-root', required=True)
    ap.add_argument('--pairs', nargs='+', required=True)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    rows = []
    for pr in a.pairs:
        c, j = pr.split('=')
        for d in sorted((Path(a.ctx_root) / c).glob('seed_*')):
            if not (d / 'training_log.json').exists():
                continue
            lc, gc = final_loss(d / 'training_log.json')
            lj, _ = final_loss(Path(a.j6_root) / j / d.name / 'training_log.json')
            rows.append({'ctx': f'{c}/{d.name}', 'j6': f'{j}/{d.name}', 'loss_ctx': lc, 'loss_j6': lj,
                         'diff': lc - lj, 'W_gc_norm_final': gc})
    with open(a.out, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    for pr in a.pairs:
        c = pr.split('=')[0]
        sub = [r for r in rows if r['ctx'].startswith(c + '/')]
        d = np.array([r['diff'] for r in sub])
        print(f"{pr}: n={len(sub)} loss_ctx {np.mean([r['loss_ctx'] for r in sub]):.6f} "
              f"loss_j6 {np.mean([r['loss_j6'] for r in sub]):.6f} diff mean {d.mean():+.6f} "
              f"[{d.min():+.6f}, {d.max():+.6f}]")


if __name__ == '__main__':
    main()
