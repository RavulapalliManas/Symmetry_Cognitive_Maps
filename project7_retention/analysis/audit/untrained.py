#!/usr/bin/env python3
"""Task 3 of the cross-figure audit: each figure's registered primary measure on the step-0 networks, next to
the trained value, with the difference (trained minus untrained) and its 95% t-interval over seeds.

Sources (existing step-0 values are reused, not recomputed; each row names its file):
  fig1  Y1: symmetry_part1.measure at step 0 and final on all 175 networks (audit rescoring, the registered
        command into this audit folder; run_y1.sh), forbidden-merge index and the registered rule; Y2: y2_effects
        on part1_20261120/networks_y2.
  fig2  M5 D_sidek: causal_geometry.py stage network on step-0 checkpoints written by `m5_ckpts` (paper format,
        weights from train.init_seed('j3_comp', seed), checked equal to base_tr ckpt_0), aggregated by this
        module from the parts (the registered D_k definition: R(sidek) - mean R(randk), value anchors).
  fig4  Y3 and S2 q: senses_fig4_20261120/scores/<exp>_<tag>.json (trained) and _init.json (untrained); the
        registered measure is dq = q(trained) - q(untrained, same seed).
  fig5  O1-O3: geometry_g3.py fig5 --step 0 into this audit folder; trained values from
        fig5_original_20261121b/fig5_summary.json.
  fig6  E1-E7: fig6_20261120/figure_original_A_analysis_1/figure6_stats.json (trained, init, learning).

Peak memory: m5_ckpts holds one 3 MB state dict; collect reads JSON and CSV files (under 0.2 GB).

CLI:
  untrained.py m5_ckpts --out DIR            DIR/seed_<s>/ckpt_0.pt for s in 20..27 and DIR/m5_ckpts.json
  untrained.py collect --root RESULTS --repo REPO --out FILE.json
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import os
from pathlib import Path

import numpy as np

M5_ROOT = '~/symm/scratch/p7_side_inputs/runs_l40s/j3_comp/compartment/translation'
BASE_TR = '~/symm/results/project7/gpu_mirror_61130084/training_length/timing_20261117T215158Z/base_tr'


def t_interval(v, level=0.95):
    from scipy import stats
    v = np.asarray([x for x in v if x is not None and np.isfinite(x)], float)
    n = len(v)
    if n < 2:
        return dict(mean=float(v.mean()) if n else float('nan'), lo=float('nan'), hi=float('nan'), n=n)
    m, se = v.mean(), v.std(ddof=1) / np.sqrt(n)
    h = se * stats.t.ppf(0.5 + level / 2, n - 1)
    return dict(mean=float(m), lo=float(m - h), hi=float(m + h), n=n)


def stage_m5_ckpts(a):
    import torch
    from project7_retention.training import train
    out = Path(a.out).expanduser()
    rec = {}
    for s in range(20, 28):
        dest = out / f'seed_{s}' / 'ckpt_0.pt'
        if dest.exists():
            raise FileExistsError(dest)
        trained = torch.load(Path(os.path.expanduser(M5_ROOT)) / f'seed_{s}' / 'ckpt_80000.pt', map_location='cpu',
                             weights_only=False)
        meta = trained['meta']
        net = train.build_net(meta['obs_size'], 5, meta['k'], meta['hidden_size'], train.init_seed('j3_comp', s))
        sd = net.core.state_dict()
        if set(sd) != set(trained['model']):
            raise SystemExit(f'seed {s}: state-dict keys differ from the trained network')
        ref = torch.load(Path(os.path.expanduser(BASE_TR)) / f'seed_{s}' / 'ckpt_0.pt', map_location='cpu',
                         weights_only=False)['model']
        diff = max(float((sd[k] - ref[k]).abs().max()) for k in sd)
        other = torch.load(Path(os.path.expanduser(BASE_TR)) / f'seed_{20 + (s - 19) % 8}' / 'ckpt_0.pt',
                           map_location='cpu', weights_only=False)['model']
        ctrl = max(float((sd[k] - other[k]).abs().max()) for k in sd)
        dest.parent.mkdir(parents=True, exist_ok=True)
        torch.save(dict(step=0, model=sd, meta=dict(meta, audit_note='step 0 rebuilt by train.init_seed j3_comp')), dest)
        rec[s] = dict(max_diff_base_tr_same_seed=diff, max_diff_base_tr_other_seed=ctrl, path=str(dest))
    (out / 'm5_ckpts.json').open('x').write(json.dumps(rec, indent=1))
    print(json.dumps(rec, indent=1))


def fig4(root: Path) -> list:
    rows = []
    for f in sorted(glob.glob(str(root / 'senses_fig4_20261120' / 'scores' / '*.json'))):
        if f.endswith('_init.json'):
            continue
        d = json.load(open(f))
        g = Path(f.replace('.json', '_init.json'))
        if not g.exists():
            continue
        u = json.load(open(g))
        seeds = sorted(set(d['seeds']) & set(u['seeds']))
        q = [d['seeds'][s]['at_scored']['q'] for s in seeds]
        q0 = [u['seeds'][s]['at_scored']['q'] for s in seeds]
        dq = [a - b if (a is not None and b is not None) else None for a, b in zip(q, q0)]
        rows.append(dict(figure='fig4', experiment=d['exp'], world=d['tag'], measure='q at the scored steps',
                         trained=t_interval(q), untrained=t_interval(q0), difference=t_interval(dq), seeds=seeds,
                         source_trained=f, source_untrained=str(g)))
    return rows


def fig1(root: Path, y1_dir: Path) -> list:
    """Y1: the registered forbidden-merge index (symmetry_part1.figure1_effects: step 0, final, paired change with
    95% t-interval) and the registered rule (registered_y1) on every Y1 network, from the audit rescoring in
    y1_dir (all 175 networks); falls back to the original 86-network scoring when y1_dir is absent.
    Y2: symmetry_part1.y2_effects (equivariance gap = fitted R^2 - identity R^2, step 0, final and paired change)
    on part1_20261120/networks_y2 (15 networks)."""
    from project7_retention.analysis import symmetry_part1 as sp
    rows = []
    src = y1_dir if (y1_dir / 'Y1_final.jsonl').exists() and (y1_dir / 'Y1_0.jsonl').exists() else root / 'part1_20261120' / 'networks'
    for r in sp.figure1_effects(sp.figure1_rows(src)):
        for k in ('forbidden', 'required'):
            if r[f'{k}_zero'] != r[f'{k}_zero']:
                continue
            rows.append(dict(figure='fig1', experiment='Y1', world=r['tag'], measure=f'{k}-merge index', n=r['n'],
                             trained=dict(mean=r[f'{k}_final']), untrained=dict(mean=r[f'{k}_zero']),
                             difference=dict(mean=r[f'{k}_delta'], lo=r[f'{k}_lo'], hi=r[f'{k}_hi'], n=r['n']),
                             source=str(src)))
    reg = sp.registered_y1(src)
    rows.append(dict(figure='fig1', experiment='Y1', world='all', measure='registered rule (final)', registered=reg,
                     source=str(src)))
    y2 = root / 'part1_20261120' / 'networks_y2'
    for r in sp.y2_effects(y2):
        rows.append(dict(figure='fig1', experiment='Y2', world=f"{r['tag']}:{r['latent']}", kind=r['kind'], n=r['n'],
                         measure='equivariance gap (fitted R^2 - identity R^2)', passing_final=r['passing'],
                         trained=dict(mean=r['gap_final'], lo=r['gap_final_lo'], hi=r['gap_final_hi']),
                         untrained=dict(mean=r['gap_zero'], lo=r['gap_zero_lo'], hi=r['gap_zero_hi']),
                         difference=dict(mean=r['gap_change'], lo=r['gap_change_lo'], hi=r['gap_change_hi']),
                         source=str(y2)))
    return rows


def fig6(root: Path) -> list:
    f = root / 'fig6_20261120' / 'figure_original_A_analysis_1' / 'figure6_stats.json'
    d = json.load(open(f))
    return [dict(figure='fig6', experiment='A1/A2', world=k, measure=k, trained=v['trained'], untrained=v['init'],
                 difference=v['learning'], source=str(f)) for k, v in d['effects'].items()]


def fig2(root: Path, step0: Path) -> list:
    """M5 registered outcomes (L_causal_rooms.json / M5.json), paired by seed: trained from
    causal_rooms_20261120/causal_per_network.csv, untrained from the same aggregate stage run on the step-0 parts."""
    tr_f = root / 'causal_rooms_20261120' / 'causal_per_network.csv'
    un_f = step0 / 'causal_per_network.csv'
    if not un_f.exists():
        return [dict(figure='fig2', note=f'{un_f} not written yet')]
    tr = {r['seed']: r for r in csv.DictReader(open(tr_f))}
    un = {r['seed']: r for r in csv.DictReader(open(un_f))}
    seeds = sorted(set(tr) & set(un))
    rows = []
    for k in ('D_sidek', 'D_side1', 'Fd_side1', 'Fd_sidek'):
        a = [float(tr[s][k]) for s in seeds]
        b = [float(un[s][k]) for s in seeds]
        rows.append(dict(figure='fig2', experiment='M5', world='rooms_translation', measure=k, seeds=seeds,
                         trained=t_interval(a), untrained=t_interval(b), difference=t_interval([x - y for x, y in zip(a, b)]),
                         source_trained=str(tr_f), source_untrained=str(un_f)))
    return rows


def fig5(root: Path, step0: Path) -> list:
    """Figure 5 outcomes of cohortA_fig5_v3.json, paired by seed from the per-network parts: trained
    (fig5_original_20261121b/parts) and step 0 (this audit's geometry_g3 fig5 --step 0 parts). O1: per G4 room
    world, the partial pred_k5|view,euclid,geodesic,sr and the view control; O2, O2b, O2c: median log2 elongation of
    the stretched box minus g1_box_a1, same seed; O3: second-field fraction g1_barrier_18 minus g1_box_18."""
    def load(d):
        out = {}
        for f in glob.glob(str(d / 'parts' / '*.json')):
            r = json.load(open(f))
            out[(r['tag'], int(r['seed']))] = r
        return out
    tr_dir, un_dir = root / 'fig5_original_20261121b', step0
    if not (un_dir / 'fig5_summary.json').exists():
        return [dict(figure='fig5', note=f'{un_dir} not written yet')]
    T, U = load(tr_dir), load(un_dir)
    rows = []

    def add(name, f):
        seeds = sorted({s for (_, s) in T} & {s for (_, s) in U})
        a, b = [], []
        for sd in seeds:
            try:
                x, y = f(T, sd), f(U, sd)
            except KeyError:
                continue
            if np.isfinite(x) and np.isfinite(y):
                a.append(x)
                b.append(y)
        rows.append(dict(figure='fig5', experiment='G1/G4', world=name, measure=name, trained=t_interval(a),
                         untrained=t_interval(b), difference=t_interval([x - y for x, y in zip(a, b)]),
                         source_trained=str(tr_dir / 'parts'), source_untrained=str(un_dir / 'parts')))
    for tag in ('g4_rooms_x1', 'g4_rooms_x2', 'g4_rooms_x4'):
        add(f'O1_{tag}_partial', lambda D, sd, t=tag: D[(t, sd)]['g3']['partial']['pred_k5|view,euclid,geodesic,sr'])
        add(f'O1_{tag}_view_control', lambda D, sd, t=tag: D[(t, sd)]['g3']['view_control'])
    for name, t1 in (('O2_elongation_a4_minus_a1', 'g1_box_a4'), ('O2b_elongation_a2_minus_a1', 'g1_box_a2'),
                     ('O2c_elongation_b2_minus_a1', 'g1_box_b2')):
        add(name, lambda D, sd, t1=t1: D[(t1, sd)]['fields']['median_log2_elongation'] - D[('g1_box_a1', sd)]['fields']['median_log2_elongation'])
    add('O3_second_field_barrier_minus_open', lambda D, sd: D[('g1_barrier_18', sd)]['fields']['frac_second_field_across_barrier']
        - D[('g1_box_18', sd)]['fields']['frac_second_field_across_barrier'])
    return rows


def stage_collect(a):
    root, repo = Path(a.root).expanduser(), Path(a.repo).expanduser()
    out = Path(a.out).expanduser()
    if out.exists():
        raise FileExistsError(out)
    rows = (fig1(root, Path(a.y1_dir).expanduser()) + fig2(root, Path(a.m5_step0).expanduser()) + fig4(root) + fig5(root, Path(a.fig5_step0).expanduser())
            + fig6(root))
    out.write_text(json.dumps(rows, indent=1, default=float))
    print(f'{len(rows)} rows -> {out}')


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='stage', required=True)
    m = sub.add_parser('m5_ckpts')
    m.add_argument('--out', required=True)
    c = sub.add_parser('collect')
    c.add_argument('--root', required=True)
    c.add_argument('--repo', required=True)
    c.add_argument('--fig5-step0', required=True)
    c.add_argument('--m5-step0', required=True)
    c.add_argument('--y1-dir', required=True)
    c.add_argument('--out', required=True)
    a = ap.parse_args(argv)
    {'m5_ckpts': stage_m5_ckpts, 'collect': stage_collect}[a.stage](a)


if __name__ == '__main__':
    main()
