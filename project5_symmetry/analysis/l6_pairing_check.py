"""L6: is the gated model's step-0 network the baseline's step-0 network?

For each (d', seed): max |difference| of W_in, W, W_out, bias between
<ctx-root>/weakbreak/<d>/seed_XX/ckpt_0.pt and <base-root>/weakbreak/<d>/seed_XX/ckpt_0.pt,
and max |W_gc| of the gated checkpoint (0 means every gain is exactly 1 at step 0).
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import torch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ctx-root', required=True)
    ap.add_argument('--base-root', required=True)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    rows = []
    for p in sorted(Path(a.ctx_root).glob('weakbreak/*/seed_*/ckpt_0.pt')):
        rel = p.relative_to(a.ctx_root)
        q = Path(a.base_root) / rel
        c = torch.load(p, map_location='cpu', weights_only=False)['model']
        b = torch.load(q, map_location='cpu', weights_only=False)['model']
        diff = max(float((c[n] - b[n]).abs().max()) for n in ('W_in', 'W', 'W_out', 'bias'))
        rows.append({'ckpt': str(rel), 'max_abs_diff_main': diff,
                     'max_abs_W_gc': float(c['W_gc'].abs().max())})
        print(rows[-1], flush=True)
    with open(a.out, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print(f'n={len(rows)}  all paired: {all(r["max_abs_diff_main"] == 0.0 for r in rows)}  '
          f'all W_gc zero: {all(r["max_abs_W_gc"] == 0.0 for r in rows)}')


if __name__ == '__main__':
    main()
