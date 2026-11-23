#!/usr/bin/env python3
"""T_CL_pilot (predictions/T_CL_pilot.json): survival of the A distinction (quarter_turn) after an A network is
trained further, on B (A -> B) or on A (A -> A, continued). No training here.

Per pair (source = the A network, target = a network started from the source's ckpt_final):
  paths      the A world (Y3.json entry of the source config; spec hash checked), random walk, held-out key
             (bridge.HELDOUT_STREAM,), timing.PATHS['Y3'] = 400 paths x 200 steps; hidden states of the source
             ckpt_final, the source ckpt_0 and the target ckpt_final on the same paths and draws
             (repchange.hidden_many, torch seed 0)
  classes    repchange.latent_arrays(A, 'quarter_turn'); kept classes repchange.kept_classes; even paths fit,
             odd paths read
  decoder    timing.fit_final_decoder on the source ckpt_final states (even paths), read with timing.read_decoder
             on the odd paths of: the source (acc_src = acc_TT), the source ckpt_0 (f = acc_T0, the floor) and the
             target (acc_tgt)
  survival   S = (acc_tgt - f) / (acc_src - f); S_chance = (acc_tgt - chance) / (acc_src - chance); also the refit
             within-group accuracy of the target (repchange.decode on its own states), not used by the rule
Rule (aggregate): per world and seed, D = S(A -> A) - S(A -> B); pooled mean of the 10 D with a 95% t-interval
(audit.untrained.t_interval); "go to core" when the interval's lower end is above 0. A pair enters only if
acc_src - f >= 0.02. D's sign equals the sign of acc_tgt(A -> A) - acc_tgt(A -> B): f and acc_src are shared.

selfcheck: on the source networks themselves (target = source): S must be 1, acc_src and f must agree with the
audit's acc_TT and acc_T0 within 0.005 (timing/endpoints/endpoints_fig4_Y3_Y3b2.jsonl, 400 x 200 paths; the audit's
decoder z-scores on the kept-class fit rows, timing.fit_final_decoder on all fit rows); negative
control: the target states with their 500 units randomly permuted (seed 0) must read near chance.

Peak memory: 3 hidden arrays of 400 x 195 x 500 x 4 bytes (156 MB each), the A world (< 0.1 GB), class sums in
chunks of 20,000 rows (timing.py's setting): under 1.0 GB. 4 BLAS threads, nice 19.

CLI (repository root, PYTHONPATH=.):
  pilot.py selfcheck --endpoints FILE --sources S1 S2 ... --out FILE.json
  pilot.py measure --pairs PAIRS.json --out FILE.jsonl      PAIRS: [{arm, world, seed, source, target}, ...]
  pilot.py aggregate --rows FILE.jsonl --out FILE.json
"""
from __future__ import annotations

import argparse
import json
import resource
import time
from pathlib import Path

import numpy as np

from project7_retention.analysis.audit import repchange as rc
from project7_retention.analysis.audit import timing as tm
from project7_retention.analysis.audit.untrained import t_interval

EXP, LATENT = 'Y3', 'quarter_turn'
MIN_MARGIN = 0.02
REPO = Path(__file__).resolve().parents[3]


def _final(run: Path):
    return 'final' if (Path(run) / 'ckpt_final.pt').exists() else None


def survival(source: Path, target: Path | None, permute_target: bool = False) -> dict:
    """The survival record of one pair (module docstring). target None: the source itself."""
    source = Path(source)
    core_s, _, cfg = rc.load_core(source, 'final')
    core_0, _, _ = rc.load_core(source, 0)
    core_t = core_s if target is None else rc.load_core(Path(target), 'final')[0]
    world = rc.world_for(EXP, cfg, REPO)
    n_paths, T = tm.paths_for(EXP)
    st, ac = rc.run_paths(world, 'random_walk', n_paths, T)
    Hs, H0, Ht = rc.hidden_many([core_s, core_0, core_t], world, st, ac, 0)
    n, Tl = Hs.shape[:2]
    cls_state, g, nc = rc.latent_arrays(world, LATENT, st[:, :Tl])
    cls = cls_state.ravel()
    half = np.repeat(np.arange(n), Tl) % 2 == 0
    keep = rc.kept_classes(cls, g, half, nc)
    Xs, X0, Xt = (H.reshape(-1, H.shape[-1]) for H in (Hs, H0, Ht))
    del Hs, H0, Ht
    if permute_target:
        Xt = Xt[:, np.random.default_rng(0).permutation(Xt.shape[1])]
    dec = tm.fit_final_decoder(Xs, cls, g, keep, half)
    acc_src = tm.read_decoder(dec, Xs, cls, g, keep, ~half)
    f = tm.read_decoder(dec, X0, cls, g, keep, ~half)
    acc_tgt = tm.read_decoder(dec, Xt, cls, g, keep, ~half)
    te = ~half & keep[cls]
    grp_te = g[cls[te]]
    chance = float(np.mean([1.0 / (keep & (g == gg)).sum() for gg in grp_te]))
    sel = keep[cls]
    mu, sd = Xt[half].mean(0), Xt[half].std(0)
    sd = np.where(sd > 1e-8, sd, 1.0)
    p = rc.decode(Xt[half & sel], cls[half & sel], Xt[te], grp_te, nc, g, keep, mu, sd)
    out = dict(source=str(source), target=None if target is None else str(target), world=cfg['world'],
               seed=int(cfg['seed']), latent=LATENT, n_paths=n_paths, T=T, n_classes=int(keep.sum()),
               n_test=int(te.sum()), acc_src=acc_src, floor=f, acc_tgt=acc_tgt, chance=chance,
               acc_refit_tgt=float(np.mean(p == cls[te])), margin=acc_src - f,
               S=(acc_tgt - f) / (acc_src - f) if acc_src - f > 0 else float('nan'),
               S_chance=(acc_tgt - chance) / (acc_src - chance) if acc_src - chance > 0 else float('nan'),
               eligible=bool(acc_src - f >= MIN_MARGIN))
    return out


def stage_selfcheck(a):
    ends = {(r['world'], int(r['seed'])): r for r in map(json.loads, open(a.endpoints)) if r['experiment'] == EXP}
    res = []
    for s in a.sources:
        t0 = time.time()
        r = survival(Path(s), None)
        e = ends[(r['world'], r['seed'])]
        neg = survival(Path(s), None, permute_target=True)
        r.update(audit_acc_TT=e['acc_TT'], audit_acc_T0=e['acc_T0'],
                 # the audit's decoder (repchange.distinction_measures) z-scores on kept-class fit rows, this one
                 # (timing.fit_final_decoder) on all fit rows: agreement within 0.005 is required, not equality
                 pass_identity=bool(r['S'] == 1.0 and abs(r['acc_src'] - e['acc_TT']) <= 0.005
                                    and abs(r['floor'] - e['acc_T0']) <= 0.005),
                 permuted_acc=neg['acc_tgt'], permuted_S=neg['S'],
                 pass_negative=bool(abs(neg['acc_tgt'] - neg['chance']) < 0.02), seconds=round(time.time() - t0, 1),
                 peak_rss_gb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 20)
        print(json.dumps({k: r[k] for k in ('world', 'seed', 'acc_src', 'audit_acc_TT', 'floor', 'audit_acc_T0', 'S',
                                             'permuted_acc', 'chance', 'pass_identity', 'pass_negative')}), flush=True)
        res.append(r)
    with open(a.out, 'x') as f:
        json.dump(res, f, indent=1)


def stage_measure(a):
    pairs = json.load(open(a.pairs))
    done = {(r['arm'], r['world'], r['seed']) for r in map(json.loads, open(a.out))} if Path(a.out).exists() else set()
    for p in pairs:
        if (p['arm'], p['world'], int(p['seed'])) in done:
            continue
        r = survival(Path(p['source']), Path(p['target']))
        if (r['world'], r['seed']) != (p['world'], int(p['seed'])):
            raise ValueError(f'{p}: the source is {r["world"]} seed {r["seed"]}')
        r.update(arm=p['arm'], peak_rss_gb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 20)
        with open(a.out, 'a') as f:
            f.write(json.dumps(r) + '\n')


def decide(rows: list) -> dict:
    by = {}
    for r in rows:
        by.setdefault((r['world'], r['seed']), {})[r['arm']] = r
    D, per_world, excluded = [], {}, []
    for (w, s), arms in sorted(by.items()):
        if set(arms) != {'A_to_A', 'A_to_B'}:
            excluded.append(dict(world=w, seed=s, reason=f'arms {sorted(arms)}'))
            continue
        if not (arms['A_to_A']['eligible'] and arms['A_to_B']['eligible']):
            excluded.append(dict(world=w, seed=s, reason='margin below 0.02'))
            continue
        d = arms['A_to_A']['S'] - arms['A_to_B']['S']
        D.append(d)
        per_world.setdefault(w, []).append(d)
    pooled = t_interval(D)
    return dict(n_pairs=len(D), D=D, pooled=pooled, per_world={w: t_interval(v) for w, v in per_world.items()},
                excluded=excluded, go_to_core=bool(np.isfinite(pooled['lo']) and pooled['lo'] > 0))


def stage_aggregate(a):
    res = decide([json.loads(l) for l in open(a.rows)])
    with open(a.out, 'x') as f:
        json.dump(res, f, indent=1)
    print(json.dumps(res, indent=1))


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='stage', required=True)
    s = sub.add_parser('selfcheck')
    s.add_argument('--endpoints', required=True)
    s.add_argument('--sources', nargs='+', required=True)
    s.add_argument('--out', required=True)
    m = sub.add_parser('measure')
    m.add_argument('--pairs', required=True)
    m.add_argument('--out', required=True)
    g = sub.add_parser('aggregate')
    g.add_argument('--rows', required=True)
    g.add_argument('--out', required=True)
    a = ap.parse_args(argv)
    rc.CHUNK_ROWS = 20_000
    dict(selfcheck=stage_selfcheck, measure=stage_measure, aggregate=stage_aggregate)[a.stage](a)


if __name__ == '__main__':
    main()
