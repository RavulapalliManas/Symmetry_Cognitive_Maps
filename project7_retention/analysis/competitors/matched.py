#!/usr/bin/env python3
"""One table per world at matched held-out paths: every model and the networks scored by run.measures on the first
N_PATHS = 200 held-out paths (key (HELDOUT_STREAM,); path j uses default_rng([key, j]), so these are the same paths
as in repchange (200 paths), input_drive and the CSCG measures).

Stages:
  rnn     the networks of run.WORLDS at checkpoints 0, the first >= 100, the first >= 1,000 and the last
          (rc.load_core, rc.hidden_many, torch seed 0), aligned with st[:, :Tl] as in carpenter_twin; this also
          scores the A2 networks and gives the L4 networks their own side decoding and fold index
  models  oracle, sr_analytic and input_phi (as run.stage_static), and the final learned sr_td, sf_single and
          sf_multi of every seed from sr/learn_<world>_s<seed>_final.npz
  table   matched_table.csv: per world, model and training amount, median, min and max over seeds of every measure,
          with n and the source files; the CSCG rows are read from cscg/cscg_*.jsonl (Viterbi stage, already on these
          200 paths); the training amount is paths seen (8 per update); the oracle and sr_analytic have none

Peak memory per job (stated before launch): rnn, one network's hidden states 200 x 195 x 500 x 4 B = 78 MB plus the
measures' copies (under 0.4 GB) and torch (about 0.8 GB); models, the oracle posteriors over 200 paths (under 0.1 GB),
one population of at most 151 units 40,200 x 151 x 8 B = 49 MB. Under 1.5 GB. 4 threads, nice 19.

    python -m project7_retention.analysis.competitors.matched rnn --world M6_junction --out DIR
    python -m project7_retention.analysis.competitors.matched models --world M6_junction --out DIR
    python -m project7_retention.analysis.competitors.matched table --out DIR
"""
from __future__ import annotations

import os

for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_v] = str(min(4, int(os.environ.get(_v, 4))))

import argparse  # noqa: E402
import csv  # noqa: E402
import glob  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

from project7_retention.analysis.competitors import run  # noqa: E402

N_PATHS = 200
METRICS = ('median_r_active', 'repetition_floored', 'acc', 'chance', 'fold_index')


def heldout200(world):
    st, ac, phi = run.heldout(world)
    return st[:N_PATHS], ac[:N_PATHS], phi[:N_PATHS]


def rnn_steps(key, seed):
    s = run.checkpoint_steps(key, seed)
    pick = [s[0]]
    for lo in (100, 1000):
        c = [x for x in s if x >= lo]
        if c:
            pick.append(c[0])
    pick.append(s[-1])
    return sorted(set(pick))


def stage_rnn(a):
    rc = run.rc
    world, cfg = run.world_of(a.world)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    f = out / f'matched_rnn_{a.world}.jsonl'
    done = {(r['seed'], r['step']) for r in map(json.loads, open(f))} if f.exists() else set()
    st, ac, _ = heldout200(world)
    sha = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    for seed in run.WORLDS[a.world][2]:
        d = run.seed_dir(a.world, seed)
        cfg_s = json.load(open(d / 'config.json'))
        for step in rnn_steps(a.world, seed):
            if (seed, step) in done:
                continue
            t0 = time.time()
            core, _, c2 = rc.load_core(d, step)
            if c2.get('spec_hash', world.spec_hash()) != world.spec_hash():
                raise SystemExit('world spec_hash differs from the network config')
            H = rc.hidden_many([core], world, st, ac, 0)[0]
            m = run.measures(world, a.world, st, H)
            del H, core
            run._write(f, dict(world=a.world, model='rnn', seed=seed, step=step,
                               paths_seen=step * int(cfg_s['batch_size']), run=str(d), n_paths=N_PATHS,
                               script_sha256=sha, **m, seconds=round(time.time() - t0, 1)))
    (out / f'DONE_matched_rnn_{a.world}').write_text('done\n')


def stage_models(a):
    from project7_retention.models import successor, successor_td
    from project7_retention.pomdp.calibrate import WALK
    world, cfg = run.world_of(a.world)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    f = out / f'matched_models_{a.world}.jsonl'
    if f.exists():
        raise SystemExit(f'{f} exists; a result is never overwritten')
    st, ac, phi = heldout200(world)
    sha = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    base = dict(world=a.world, n_paths=N_PATHS, script_sha256=sha)
    post, ob = run.oracle_bound(world, a.world, st, ac)
    run._write(f, dict(base, model='oracle', oracle=ob, **run.measures(world, a.world, st, post)))
    del post
    Mc = run.sr_cells(successor.policy_sr(world, WALK, run.GAMMA), world)
    run._write(f, dict(base, model='sr_analytic', **run.measures(world, a.world, st, Mc[st])))
    run._write(f, dict(base, model='input_phi', **run.measures(world, a.world, st, phi)))
    bins_lat = run.WORLDS[a.world][3]
    comp = np.asarray(world.latents[bins_lat].label)[st]
    for g in sorted(glob.glob(str(Path(a.sr) / f'learn_{a.world}_s*_final.npz'))):
        z = np.load(g)
        seed = int(Path(g).name.split('_s')[-1].split('_')[0])
        step = int(z['step'])
        meta = dict(base, seed=seed, step=step, paths_seen=step * 8, source=g)
        run._write(f, dict(meta, model='sr_td', **run.measures(world, a.world, st, run.sr_cells(z['M'], world)[st])))
        sf = successor_td.LinearSF(phi.shape[-1], run.GAMMA, run.ALPHA, 1)
        sf.W = z['W_single']
        run._write(f, dict(meta, model='sf_single', **run.measures(world, a.world, st, sf.code(phi))))
        sk = successor_td.LinearSF(phi.shape[-1], run.GAMMA, run.ALPHA, z['W_multi'].shape[0])
        sk.W = z['W_multi']
        run._write(f, dict(meta, model='sf_multi', **run.measures(world, a.world, st, sk.code(phi, comp))))
    (out / f'DONE_matched_models_{a.world}').write_text('done\n')


def stage_table(a):
    out = Path(a.out)
    root = out.parent
    by = {}

    def add(world, model, amount, r, src):
        dec = run.WORLDS[world][4]
        vals = dict(r, acc=r.get(f'{dec}_acc_TT'), chance=r.get(f'{dec}_chance'))
        if 'oracle' in r:
            vals.update(bound_mean=r['oracle']['bound_mean'], bound_lookalike=r['oracle']['bound_lookalike'])
        if r.get('split_filtered'):
            vals.update(split_acc=r['split_filtered']['acc'], split_chance=r['split_filtered']['chance'])
        for m in METRICS + ('bound_mean', 'bound_lookalike', 'split_acc', 'split_chance'):
            if vals.get(m) is not None:
                by.setdefault((world, model, amount, m), []).append((vals[m], src, r.get('seed', '')))
    for f in sorted(glob.glob(str(out / 'matched_*.jsonl'))):
        for r in map(json.loads, open(f)):
            add(r['world'], r['model'], r.get('paths_seen', ''), r, f)
    for f in sorted(glob.glob(str(root / 'cscg' / 'cscg_*.jsonl'))):
        for r in map(json.loads, open(f)):
            if r.get('stage') == 'viterbi':
                add(r['world'], 'cscg', r['paths_seen'], r, f)
    rows = []
    for (world, model, amount, m), v in sorted(by.items(), key=lambda kv: (kv[0][0], kv[0][1], str(kv[0][2]).zfill(9), kv[0][3])):
        x = np.array([float(t[0]) for t in v], float)
        fin = x[np.isfinite(x)]
        rows.append(dict(world=world, model=model, paths_seen=amount, metric=m,
                         median=float(np.median(fin)) if fin.size else np.nan,
                         min=float(fin.min()) if fin.size else np.nan, max=float(fin.max()) if fin.size else np.nan,
                         n=int(fin.size), n_nan=int(x.size - fin.size),
                         seeds=','.join(str(t[2]) for t in v), source=';'.join(sorted({t[1] for t in v}))))
    with open(out / 'matched_table.csv', 'w', newline='') as fh:
        w = csv.DictWriter(fh, list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f'{len(rows)} rows -> {out / "matched_table.csv"}')


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('stage', choices=('rnn', 'models', 'table'))
    ap.add_argument('--world', choices=tuple(run.WORLDS))
    ap.add_argument('--sr', default=str(run.RESULTS / 'competitors_20261121' / 'sr'))
    ap.add_argument('--out', required=True)
    a = ap.parse_args(argv)
    {'rnn': stage_rnn, 'models': stage_models, 'table': stage_table}[a.stage](a)


if __name__ == '__main__':
    main()
