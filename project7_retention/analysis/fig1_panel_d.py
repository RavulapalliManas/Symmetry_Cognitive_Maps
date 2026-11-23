#!/usr/bin/env python3
"""Figure 1, panel d (Y2: invariance against equivariance), from scored rows. Plotting and tables only.

Reads <net>/Y2_0.jsonl and <net>/Y2_final.jsonl (written by symmetry_part1 measure --experiment Y2) and uses the
frozen functions of symmetry_part1 (y2_pass, y2_effects, Y2_KIND, t_interval). It is a separate file so that the
frozen analysis (predictions/cohortA_fig1.json) is unchanged; using it on the cohort needs an amendment that adds its
command.

    fig1_panel_d.py --net DIR --png FILE --csv FILE

csv: one row per (condition, twin latent, step): fitted R^2, identity R^2 and random-pairing R^2 (mean and 95%
t-interval over seeds), eigenvalues near -1 (mean), networks passing the registered Y2 rule, n.
png: for each cell, fitted and identity R^2 at step 0 and trained (seed means with 95% intervals).
Memory: the rows only (under 1 MB).
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from project7_retention.analysis import symmetry_part1 as s


def table(net: Path) -> list:
    out = []
    for step in ('0', 'final'):
        rows = [json.loads(l) for l in open(Path(net) / f'Y2_{step}.jsonl')]
        for (tag, lat), kind in s.Y2_KIND.items():
            pms = [r[lat] for r in rows if r['tag'] == tag and lat in r]
            if not pms:
                continue
            row = dict(tag=tag, latent=lat, kind=kind, step=step, n=len(pms),
                       passing=sum(s.y2_pass(kind, pm) for pm in pms),
                       near_minus1=float(np.mean([pm['n_near_minus1'] for pm in pms])))
            for key in ('r2', 'r2_identity', 'r2_random'):
                m, lo, hi, _ = s.t_interval([pm[key] for pm in pms])
                row.update({key: m, f'{key}_lo': lo, f'{key}_hi': hi})
            out.append(row)
    return out


def plot(rows: list, png: Path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    cells = list(dict.fromkeys((r['tag'], r['latent']) for r in rows))
    fig, ax = plt.subplots(1, len(cells), figsize=(3.4 * len(cells), 3.6), sharey=True)
    for a, (tag, lat) in zip(np.atleast_1d(ax), cells):
        for key, col, mk in (('r2', 'tab:purple', 'o'), ('r2_identity', 'tab:gray', 's')):
            pts = [r for r in rows if r['tag'] == tag and r['latent'] == lat]
            x = [0 if r['step'] == '0' else 1 for r in pts]
            y = [r[key] for r in pts]
            err = [[r[key] - r[f'{key}_lo'] for r in pts], [r[f'{key}_hi'] - r[key] for r in pts]]
            a.errorbar(x, y, yerr=err, fmt=mk + '-', color=col, label='fitted map' if key == 'r2' else 'identity')
        kind = s.Y2_KIND[(tag, lat)]
        a.set_title(f'{tag.replace("Y2_", "")}, {lat}\n({kind})', fontsize=8)
        a.set_xticks([0, 1], ['step 0', 'trained'])
        a.set_ylim(0, 1.05)
    np.atleast_1d(ax)[0].set_ylabel('held-out R^2, twin code from partner code')
    np.atleast_1d(ax)[0].legend(fontsize=7, loc='lower left')
    fig.suptitle('d  invariance (identity = fitted) against equivariance (fitted >> identity), seed means, 95% CI',
                 fontsize=9)
    fig.tight_layout()
    png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(png, dpi=130)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--net', required=True)
    ap.add_argument('--png', required=True)
    ap.add_argument('--csv', required=True)
    a = ap.parse_args(argv)
    rows = table(Path(a.net))
    with open(a.csv, 'x', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    plot(rows, Path(a.png))


if __name__ == '__main__':
    main()
