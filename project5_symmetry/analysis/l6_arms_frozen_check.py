"""L6b: after training, did each arm's UNUSED context matrices stay exactly at their step-0
values, and did the used ones move? Also: main weights at step 0 equal j6's step 0 (pairing).

For every <root>/<arm>/<level>/seed_XX/: max |final - step0| per context matrix, and
max |W_in, W, W_out, bias step0 - j6 ckpt_0| using <j6-root>/weakbreak/<paired name>/seed_XX/ckpt_0.pt.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import torch

USED = {'IM': ('W_hc', 'W_gc'), 'IA': ('W_hc', 'W_ac'), 'EM': ('W_oc', 'W_gc'), 'EA': ('W_oc', 'W_ac')}
CTX = ('W_hc', 'W_oc', 'W_gc', 'W_ac', 'b_c', 'P', 'sw')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', required=True)
    ap.add_argument('--j6-root', default=None)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    rows = []
    L = lambda p: torch.load(p, map_location='cpu', weights_only=False)
    for d in sorted(Path(a.root).glob('*/*/seed_*')):
        if not (d / 'ckpt_final.pt').exists():
            continue
        c0, cf = L(d / 'ckpt_0.pt'), L(d / 'ckpt_final.pt')
        arm = cf['meta']['arm']
        mv = {n: float((cf['model'][n] - c0['model'][n]).abs().max()) for n in CTX}
        unused = [n for n in ('W_hc', 'W_oc', 'W_gc', 'W_ac') if n not in USED[arm]]
        row = {'net': str(d.relative_to(a.root)), 'arm': arm,
               'max_move_unused': max(mv[n] for n in unused + ['P', 'sw']),
               'min_move_used': min(mv[n] for n in USED[arm])} | {f'move_{n}': mv[n] for n in CTX}
        if a.j6_root:
            j = L(Path(a.j6_root) / 'weakbreak' / cf['meta']['paired_j6_name'] / d.name / 'ckpt_0.pt')['model']
            row['max_diff_main_vs_j6_step0'] = max(float((c0['model'][n] - j[n]).abs().max())
                                                   for n in ('W_in', 'W', 'W_out', 'bias'))
        rows.append(row)
    with open(a.out, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print(f"n={len(rows)}  unused frozen: {all(r['max_move_unused'] == 0.0 for r in rows)}  "
          f"used moved: {all(r['min_move_used'] > 0 for r in rows)}"
          + (f"  paired with j6: {all(r['max_diff_main_vs_j6_step0'] == 0.0 for r in rows)}" if a.j6_root else ''))


if __name__ == '__main__':
    main()
