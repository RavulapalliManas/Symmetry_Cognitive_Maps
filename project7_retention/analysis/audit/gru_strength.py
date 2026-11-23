#!/usr/bin/env python3
"""T_gru_control measurement and registered primary (T_gru_control.json 1413a444, amendment 1 400f912e; code hashed in
amendment 2 before any GRU network is scored).

Measure: timing_strength.run_network unchanged (final S, L, S* of the registered latent, held-out paths timing.PATHS, and
the planted step-0 validation at timing_floor.STRENGTHS), with repchange.load_core replaced by load_core_any, which builds
the network with its config's cell (train.build_net(..., cell=cfg['cell'])) and loads the state strictly; a tanh-RNN run
(no cell key, or layernorm_rnn) goes through the original repchange.load_core.
Primary (amendment 1): networks above the detection limit (S >= L, S > 0); per world with >= 2 above-limit networks in
each cell, d_w = mean log10 S* (GRU) - mean log10 S* (tanh) over them; OLS of d_w on log2(1 + delay_w) over those worlds;
slope and 95% t-interval (df = worlds - 2); not computable with < 4 such worlds. Prediction (H-hold): slope > 0 with the
interval above 0; an interval containing 0 or below 0 counts against it.
Beside it, per cell: the planted bias at the cell's median final strength: the validation slope b_k of planted log10 S* on
log2(1 + delay) at each planted strength s_k (timing_strength.clustered_slope, by world), m_k = the median planted log10
S* at s_k over the cell's rows, u = the log10 strength where m equals the cell's median above-limit log10 S* (linear,
clamped), bias = b interpolated at u (linear in log10 s, clamped). tanh: the 200 T_timing_strength rows; GRU: the 40 GRU
rows (step-0 GRU networks of the 8 worlds).
CLI: gru_strength.py run --runs-glob GLOB --out DIR          (one strength row per GRU network; resumes)
     gru_strength.py analyze --gru DIR --tanh DIR --out FILE.json
Peak memory: as timing_strength.run_network (three hidden arrays of 156 MB, class sums in 20,000-row chunks): under 1.5 GB.
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import resource
import time
from pathlib import Path

import numpy as np

from project7_retention.analysis.audit import repchange as rc
from project7_retention.analysis.audit import timing as tm
from project7_retention.analysis.audit import timing_floor as tf
from project7_retention.analysis.audit import timing_strength as ts

WORLDS = ('y3_odour_n2_r2', 'y3_wall_n2_r1', 'y3_wall_n2_r2', 'y3_wall_n1_r2', 'y3_vision_patch', 'y3_floor_n1_r1',
          'y3_odour_n1_r1', 'y3_wall_n1_r1')
SEEDS = (20, 21, 22, 23, 24)
_ORIG = rc.load_core


def load_core_any(run, step, world=None):
    import torch
    from project7_retention.training import train
    run = Path(run)
    cfg = json.load(open(run / 'config.json')) if (run / 'config.json').exists() else {}
    cell = cfg.get('cell', train.DEFAULT_CELL)
    if cell == train.DEFAULT_CELL:
        return _ORIG(run, step, world)
    lay = cfg['layout']
    obs_dim, act_dim = sum(c['width'] for c in lay['obs']), sum(c['width'] for c in lay['act'])
    net = train.build_net(obs_dim, act_dim, cfg['k'], cfg['hidden'], 0, cell=cell)
    ck = torch.load(run / f'ckpt_{step}.pt', map_location='cpu', weights_only=False)
    net.core.load_state_dict(ck['model'], strict=True)
    core = net.core
    core.eval()
    return core, {k: v.clone() for k, v in core.state_dict().items()}, cfg


def stage_run(a):
    rc.load_core = load_core_any
    runs = sorted({str(Path(c).parent) for c in glob.glob(a.runs_glob + '/config.json')})
    a.out.mkdir(parents=True, exist_ok=True)
    target = a.out / 'strength_gru.jsonl'
    done = {json.loads(l)['run'] for l in open(target)} if target.exists() else set()
    for i, run in enumerate(runs):
        if run in done:
            continue
        cfg = json.load(open(Path(run) / 'config.json'))
        if cfg['world'] not in WORLDS or int(cfg['seed']) not in SEEDS or cfg.get('cell') != 'layernorm_gru':
            raise SystemExit(f'{run}: not a registered GRU network')
        row = dict(figure='fig4', experiment='Y3', world=cfg['world'], seed=cfg['seed'], run=run, n_steps=cfg['n_steps'])
        t0 = time.time()
        res = ts.run_network(row)
        res.update(cell=cfg['cell'], seconds=round(time.time() - t0, 1),
                   peak_rss_gb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 20)
        with open(target, 'a') as f:
            f.write(json.dumps(res, default=float) + '\n')
    (a.out / 'DONE_strength_gru').write_text(f'{len(runs)} runs\n')


def _log(v):
    return math.log10(v) if v is not None and v == v and v > 0 else float('nan')


def above(r):
    return bool(not r['real']['below_limit'] and r['real']['S'] > 0)


def planted_bias(rows):
    P = tm.predictors()
    ld = [tm.scale('delay', P[r['world']]['delay']) for r in rows]
    wl = [r['world'] for r in rows]
    logs = np.log10(np.array(tf.STRENGTHS))
    b = np.array([ts.clustered_slope([_log(r['planted'][str(s)]['S_star']) for r in rows], ld, wl)['slope']
                  for s in tf.STRENGTHS])
    m = np.array([np.nanmedian([_log(r['planted'][str(s)]['S_star']) for r in rows]) for s in tf.STRENGTHS])
    ab = [_log(r['real']['S_star']) for r in rows if above(r)]
    med = float(np.median(ab)) if ab else float('nan')
    o = np.argsort(m)
    u = float(np.interp(med, m[o], logs[o])) if ab else float('nan')
    return dict(slopes=b.tolist(), planted_medians=m.tolist(), median_above_log10_S=med, u_log10_strength=u,
                bias=float(np.interp(u, logs, b)) if ab else float('nan'), n_rows=len(rows), n_above=len(ab))


def primary(gru, tanh):
    from scipy.stats import t as tdist
    P = tm.predictors()
    per, used, dropped = {}, [], []
    for w in WORLDS:
        g = [_log(r['real']['S_star']) for r in gru if r['world'] == w and above(r)]
        t = [_log(r['real']['S_star']) for r in tanh if r['world'] == w and above(r)]
        per[w] = dict(n_above_gru=len(g), n_above_tanh=len(t), delay=P[w]['delay'])
        if len(g) >= 2 and len(t) >= 2:
            per[w].update(d=float(np.mean(g) - np.mean(t)), mean_gru=float(np.mean(g)), mean_tanh=float(np.mean(t)))
            used.append(w)
        else:
            dropped.append(w)
    out = dict(per_world=per, worlds_used=used, worlds_dropped=dropped, n_worlds=len(used))
    if len(used) < 4:
        return dict(out, verdict='not computable: fewer than 4 worlds with >= 2 above-limit networks in each cell')
    x = np.array([tm.scale('delay', P[w]['delay']) for w in used])
    y = np.array([per[w]['d'] for w in used])
    X = np.column_stack([np.ones(len(x)), x])
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    df = len(used) - 2
    s2 = float(resid @ resid) / df
    se = math.sqrt(s2 * np.linalg.inv(X.T @ X)[1, 1])
    h = tdist.ppf(0.975, df) * se
    ci = [float(beta[1] - h), float(beta[1] + h)]
    verdict = ('gating lowers the delay penalty (H-hold supported): slope interval above 0' if ci[0] > 0 else
               'counts against H-hold\'s gating account: the slope interval contains 0' if ci[0] <= 0 <= ci[1] else
               'counts against H-hold\'s gating account: the slope interval is below 0')
    return dict(out, slope=float(beta[1]), intercept=float(beta[0]), se=se, df=df, ci95=ci, verdict=verdict)


def stage_analyze(a):
    if a.out.exists():
        raise FileExistsError(a.out)
    gru = [json.loads(l) for l in open(a.gru / 'strength_gru.jsonl')]
    tanh_all = [json.loads(l) for f in sorted(glob.glob(str(a.tanh / 'strength_*.jsonl'))) for l in open(f)]
    tanh = [r for r in tanh_all if r['world'] in WORLDS and int(r['seed']) in SEEDS]
    res = dict(n_gru=len(gru), n_tanh=len(tanh), primary=primary(gru, tanh),
               planted_bias=dict(tanh=planted_bias(tanh_all), gru=planted_bias(gru),
                                 note='tanh from the 200 T_timing_strength rows; GRU from the 40 GRU rows; descriptive'))
    with open(a.out, 'x') as f:
        json.dump(res, f, indent=1, default=float)
    print(json.dumps(res, indent=1, default=float)[:4000])


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='stage', required=True)
    s = sub.add_parser('run'); s.add_argument('--runs-glob', required=True); s.add_argument('--out', type=Path, required=True)
    s = sub.add_parser('analyze'); s.add_argument('--gru', type=Path, required=True); s.add_argument('--tanh', type=Path, required=True)
    s.add_argument('--out', type=Path, required=True)
    a = ap.parse_args()
    dict(run=stage_run, analyze=stage_analyze)[a.stage](a)


if __name__ == '__main__':
    main()
