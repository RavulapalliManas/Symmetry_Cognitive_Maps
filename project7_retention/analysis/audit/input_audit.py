#!/usr/bin/env python3
"""Task 4 of the cross-figure audit: what each sense channel delivers to the network in the Y3 worlds.

For every Y3 world (predictions/Y3.json), held-out paths (bridge.paths, key (HELDOUT_STREAM,), 200 paths x 200
steps, random walk) are encoded exactly as the network receives them (bridge.encode; u8 vision scaled by 1/255,
extra channels as encoded, action columns). The input vector is split into its layout columns. Per column:
  width, kind, predicted (a prediction target or input only), min, max, total variance (sum over dims of the
  per-dim variance over all steps), fraction of steps on which the column differs from its most common value,
  participation ratio of its covariance (effective dimension).
  Break signal: the column's residual class-mean code of the quarter-turn latent (repchange.residual_means:
  class mean minus the mean over the twins of the same look-alike group), cross-fitted between path halves
  (unbiased energy). cue_energy: per-class energy; cue_vfrac: cue_energy over the column's total variance;
  cue_dim: participation ratio of the residual class means (how many input dimensions carry the break).
The world parameters (confusion, rates) are reported beside the measures.

Peak memory: 200 x 201 x (147 + extra + act) x 4 bytes (about 30 MB) per world plus the world (under 0.3 GB).

CLI: input_audit.py --repo REPO --out FILE.json   (refuses to overwrite)
     input_audit.py --ratios FILE.json --out FILE.csv  wall against odour at matched levels (n1/n2 x r1/r2):
                                                       channel variance, cue energy and cue dimension, and
                                                       their ratios; speed-bit cue energy as the noise floor
"""
from __future__ import annotations

import argparse
import json
import resource
from pathlib import Path

import numpy as np

from project7_retention.analysis.audit import repchange as rc

N_PATHS, T = 200, 200


def participation_ratio(X) -> float:
    Xc = X - X.mean(0)
    ev = np.clip(np.linalg.eigvalsh(Xc.T @ Xc / max(len(X) - 1, 1)), 0, None)
    return float(ev.sum() ** 2 / (ev ** 2).sum()) if (ev ** 2).sum() > 0 else 0.0


def column_stats(X, cls, g, path, n_cls) -> dict:
    half = path % 2 == 0
    keep = rc.kept_classes(cls, g, half, n_cls)
    out = dict(min=float(X.min()), max=float(X.max()), total_var=float(X.var(0).sum()),
               participation=participation_ratio(X))
    vals, counts = np.unique(X, axis=0, return_counts=True)
    out['frac_steps_not_modal'] = float(1 - counts.max() / len(X))
    if keep.sum() >= 2 and out['total_var'] > 0:
        RA = rc.residual_means(X[half], cls[half], g, keep)
        RB = rc.residual_means(X[~half], cls[~half], g, keep)
        E = float((RA * RB).sum())
        k = int(keep.sum())
        R = 0.5 * (RA + RB)
        out.update(cue_energy=E / k, cue_vfrac=E / k / out['total_var'], cue_dim=participation_ratio(R),
                   n_classes=k)
    return out


def audit_world(tag, doc) -> dict:
    from project7_retention.training import bridge
    w = bridge.world_from_entry(doc)
    lay = bridge.layout(w)
    st, ac = bridge.paths(w, N_PATHS, T, (bridge.HELDOUT_STREAM,))
    cols = {}
    parts = {c.name: [] for c in lay.obs}
    acts = []
    for b, lo in enumerate(range(0, N_PATHS, 50)):
        enc = bridge.encode(w, lay, st[lo:lo + 50], ac[lo:lo + 50], bridge.HELDOUT_STREAM, b)
        j = 0
        for c in lay.obs:
            if c.kind == 'u8':
                parts[c.name].append(enc['u8'].astype(np.float32) * np.float32(1 / 255))
            else:
                parts[c.name].append(enc['extra'][..., j:j + c.width])
                j += c.width
        acts.append(enc['act'])
    Tl = min(min(np.concatenate(v).shape[1] for v in parts.values()), np.concatenate(acts).shape[1])
    S = st[:, :Tl].ravel()
    path = np.repeat(np.arange(N_PATHS), Tl)
    lat = 'quarter_turn'
    cls, g, nc = rc.latent_arrays(w, lat, S)
    for c in lay.obs:
        X = np.concatenate(parts[c.name])[:, :Tl].reshape(-1, c.width).astype(np.float64)
        cols[c.name] = dict(kind=c.kind, width=int(c.width), predicted=bool(c.predicted), **column_stats(X, cls, g, path, nc))
    A = np.concatenate(acts)[:, :Tl].reshape(-1, lay.act_dim).astype(np.float64)
    j = 0
    for c in lay.act:
        cols['act:' + c.name] = dict(kind=c.kind, width=int(c.width), predicted=False,
                                     **column_stats(A[:, j:j + c.width], cls, g, path, nc))
        j += c.width
    return dict(world=tag, params=doc['params'], latent=lat, obs_dim=int(lay.obs_dim), act_dim=int(lay.act_dim),
                n_paths=N_PATHS, T=int(Tl), columns=cols)


def ratios(src: Path, out: Path):
    import csv
    rows = {r['world']: r for r in json.load(open(src))['rows']}
    tab = []
    for lvl in ('n1_r1', 'n1_r2', 'n2_r1', 'n2_r2'):
        w, o = rows[f'y3_wall_{lvl}'], rows[f'y3_odour_{lvl}']
        cw, co = w['columns']['wall'], o['columns']['odour']
        tab.append(dict(level=lvl, wall_params=json.dumps({k: v for k, v in w['params'].items() if k.startswith('wall_')}),
                        odour_params=json.dumps({k: v for k, v in o['params'].items() if k.startswith('odour_')}),
                        wall_width=cw['width'], odour_width=co['width'],
                        wall_var=cw['total_var'], odour_var=co['total_var'], var_ratio=cw['total_var'] / co['total_var'],
                        wall_cue=cw['cue_energy'], odour_cue=co['cue_energy'], cue_ratio=cw['cue_energy'] / co['cue_energy'],
                        wall_cue_dim=cw['cue_dim'], odour_cue_dim=co['cue_dim'],
                        wall_frac_steps=cw['frac_steps_not_modal'], odour_frac_steps=co['frac_steps_not_modal'],
                        floor_noise_wall_world=w['columns']['act:speed']['cue_energy'],
                        floor_noise_odour_world=o['columns']['act:speed']['cue_energy']))
    with open(out, 'x', newline='') as f:
        wr = csv.DictWriter(f, fieldnames=list(tab[0]))
        wr.writeheader()
        wr.writerows(tab)
    for t in tab:
        print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in t.items()})


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--repo', type=Path, default=Path('.'))
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--ratios', type=Path, default=None)
    a = ap.parse_args(argv)
    if a.out.exists():
        raise FileExistsError(a.out)
    if a.ratios:
        return ratios(a.ratios, a.out)
    entries = json.load(open(a.repo / 'project7_retention' / 'predictions' / 'Y3.json'))['entries']
    rows = [audit_world(t, e['document']) for t, e in entries.items()]
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(dict(rows=rows, peak_rss_gb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 20),
                                indent=1, default=float))
    print(f'{len(rows)} worlds -> {a.out}')


if __name__ == '__main__':
    main()
