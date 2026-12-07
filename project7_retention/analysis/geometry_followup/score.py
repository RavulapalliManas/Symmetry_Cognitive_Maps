#!/usr/bin/env python3
"""Geometry follow-up, workstream G of EXPERIMENT_LEDGER.md section 40: network scoring jobs.
Reuses geometry_g3 (collect_trained, network_partials, field_measures, cell_maps, bvc_code, synthetic_codes,
world caches), symmetry_part1 (measure_network) and scenes_ed (decode). New measures: geometry_followup/measures.py.

Jobs (python score.py JOB --out DIR ...):
  frozen    write DIR/frozen.json: every choice and bar, code hashes, network counts, UTC time. No network is read.
  worlds    oracle-distance caches for the population (world caches of earlier runs are reused when found).
  nets      score population networks, trained and step 0: G7 readout and partial, G4 and G1 field measures, G2
            partition matrices. One JSON per (network, step) in DIR/parts, written once ('x').
  old230    G7 readout on the 230 earlier networks (stored codes, trained only).
  models    synthetic codes: G1 fields on the predictive and BVC codes; G2 model matrices; G4 autocorrelation lengths.
  rows      Y1, Y2 (source and N3a rows), N1, N1b measures, trained and step 0.
Memory: one network at a time; the largest world (G4 arena x4, 20,736 states) holds sums 83 MB + one P^k O stack
+ 1,500-state distance arrays (~100 MB) + torch (~0.6 GB). Stated peak 1.5 GB; measured values go in each part.
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import resource
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))

from project7_retention.analysis import geometry_g3 as g3                       # noqa: E402
from project7_retention.analysis.geometry_followup import measures as ms          # noqa: E402

HOME = Path('~').expanduser()
RUNS = str(HOME / 'symm/results/project7/gpu_mirror_*/runs/*')
PRED = REPO / 'project7_retention' / 'predictions'
SEEDS = set(range(20, 25))
G7_EXPS = ('Y1', 'Y2', 'G1', 'G2', 'G3', 'G4', 'G5')                  # populations of the registered G7
FIELD_EXPS = ('G1', 'G4')
EXCLUDED_FAMILIES = ('hex_arena',)                                      # 4-connected geodesic is wrong on a hex lattice
ALPHAS = (10.0, 100.0, 1000.0)
ALPHA_PRIMARY = 100.0
WORLD_CACHE_ROOTS = [HOME / 'symm/results/project7' / d / 'worlds' for d in (
    'cohortA_fig5_20261121', 'fig5_original_20261121b', 'geometry_G3_originals_20261123', 'g5_auc_20261123/trained',
    'geometry_G3_originals_step0_20261123', 'audit_20261121/untrained/fig5_step0', 'g5_auc_20261123/step0')]


def now() -> str:
    return datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')


def sha(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def rss_gb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6


def js(x):
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, np.floating):
        return float(x)
    if isinstance(x, np.ndarray):
        return x.tolist()
    return str(x)


def beat(path):
    def f(msg):
        Path(path).write_text(f'{now()} {msg}\n')
    return f


# ------------------------------------------------------------------ population
def population(exps=G7_EXPS, step: str = 'final', extra=()):
    """[(run_dir, cfg, exp, tag, doc)] of the train.py networks of the experiments, seeds 20-24, hex worlds out."""
    files = [PRED / f'{e}.json' for e in exps] + [PRED / f'{e}.json' for e in extra]
    out = []
    for rd, cfg, (exp, tag, doc) in g3.match_runs(RUNS, files, SEEDS, step):
        if doc['params'].get('family') in EXCLUDED_FAMILIES:
            continue
        out.append((rd, cfg, exp, tag, doc))
    return sorted(out, key=lambda r: (r[3], int(r[1]['seed'])))


def scored_population(step: str = 'final'):
    """The population of the nets job: G7 experiments, G1 and G4 included, plus the N3a g1 rows (fields only)."""
    return [r for r in population(extra=('N3a',), step=step) if r[2] != 'N3a' or r[3].startswith('n3_g1')]


def pop_counts(pop) -> dict:
    c = {}
    for _, _, e, t, _ in pop:
        c.setdefault(e, {}).setdefault(t, 0)
        c[e][t] += 1
    return {e: dict(n_networks=sum(v.values()), n_tags=len(v)) for e, v in c.items()}


def family_label(doc) -> str:
    p = doc['params']
    if p.get('family') == 'arena':
        return 'arena'
    return str(p.get('family'))


# ------------------------------------------------------------------ world caches
def find_world_cache(spec_hash: str, mine: Path):
    for root in [mine] + WORLD_CACHE_ROOTS:
        f = root / f'{spec_hash}.npz'
        if f.exists():
            try:
                return f, g3.load_world_cache(f, spec_hash)
            except Exception:
                continue
    return None, None


def job_worlds(a):
    from project7_retention.training import bridge
    out = Path(a.out).expanduser()
    (out / 'worlds').mkdir(parents=True, exist_ok=True)
    pop = scored_population()
    seen, log = set(), []
    for rd, cfg, exp, tag, doc in pop:
        h = cfg['spec_hash']
        if h in seen:
            continue
        seen.add(h)
        f, got = find_world_cache(h, out / 'worlds')
        if f is not None:
            log.append(dict(spec_hash=h, tag=tag, source=str(f), reused=True))
            continue
        beat(out / 'heartbeat_worlds.txt')(f'world {tag}')
        g3.fig5_world_cache(doc, out / 'worlds' / f'{h}.npz')
        log.append(dict(spec_hash=h, tag=tag, source=str(out / 'worlds' / f'{h}.npz'), reused=False))
    (out / 'worlds_log.json').open('x').write(json.dumps(dict(worlds=log, maxrss_gb=rss_gb()), indent=1))
    (out / 'DONE_worlds').write_text('done\n')


# ------------------------------------------------------------------ one network
def barrier_arg(doc):
    p = doc['params']
    if p.get('family') == 'box' and p.get('height') == 18 and p.get('width') == 18:
        b = 8
        brow = (18 + 1) // 2 - 1
        c0 = (18 - b) // 2
        return brow, (c0, c0 + b - 1)
    return None, None


def score_net(rd, cfg, exp, tag, doc, step, w, wc, targets, hb):
    idx, d, coll = wc
    sums, counts, info = g3.collect_trained(rd, w, g3.n_paths_for(w), step=step, beat=hb)
    ok = counts[idx] >= g3.MIN_VISITS
    keep = idx[ok]
    dk = {k: g3.squareform(g3.squareform(v, checks=False)[np.ix_(ok, ok)], checks=False) for k, v in d.items()} if not ok.all() else d
    Mk = sums[keep] / counts[keep, None]
    row = dict(id=f'{exp}__{tag}__seed{cfg["seed"]}__{step}', exp=exp, tag=tag, family=family_label(doc),
               seed=int(cfg['seed']), step=step, run=str(rd), spec_hash=cfg['spec_hash'], N=int(w.N),
               scored_states=int(len(keep)), subset_states=int(len(idx)),
               policy=cfg.get('policy'), **info)
    row['partial'] = g3.network_partials(Mk, dk, np.arange(len(keep)), len(keep))
    row['g3'] = g3.g3_from_codes(Mk, dk)
    if exp in G7_EXPS:
        st = np.flatnonzero(counts >= g3.MIN_VISITS)
        row['g7'] = ms.g7_readout(sums[st] / counts[st, None], st, targets[0], targets[1], alphas=ALPHAS)
    if exp in FIELD_EXPS or tag.startswith('n3_g1'):
        maps, occ = g3.cell_maps(w, sums, counts)
        row['fields'] = g3.field_measures(maps, occ, *barrier_arg(doc))
    if exp == 'G2':
        cells, F = ms.cell_means(w.pose[:, :2], sums, counts, 5)
        bid, pid = ms.lee_block_index(cells)
        R = ms.partition_pv_corr(F, bid, pid)['R']
        row['_R'] = R
    row['maxrss_gb'] = rss_gb()
    return row


def job_nets(a):
    import torch
    from project7_retention.training import bridge
    torch.set_num_threads(4)
    out = Path(a.out).expanduser()
    for sub in ('parts', 'pv'):
        (out / sub).mkdir(parents=True, exist_ok=True)
    fz = json.loads((out / 'frozen.json').read_text())
    for fn, h in fz['code_sha256'].items():
        if sha(REPO / fn) != h:
            raise SystemExit(f'{fn} differs from frozen.json: refuse to score')
    hbf = beat(out / f'heartbeat_nets_lane{a.lane}.txt')
    mine_final = [r for i, r in enumerate(scored_population()) if i % a.lanes == a.lane]
    steps = a.steps.split(',')
    cache = {}
    for n, (rd, cfg, exp, tag, doc) in enumerate(mine_final):
        for step in steps:
            dest = out / 'parts' / f'{exp}__{tag}__seed{cfg["seed"]}__{step}.json'
            if dest.exists():
                continue
            hbf(f'net {n + 1} of {len(mine_final)} {tag} seed {cfg["seed"]} step {step}')
            if cfg['spec_hash'] not in cache:
                cache.clear()
                w = bridge.world_from_entry(doc)
                f, wc = find_world_cache(cfg['spec_hash'], out / 'worlds')
                if wc is None:
                    raise SystemExit(f'no world cache for {tag}: run the worlds job first')
                tg = None
                if exp in G7_EXPS:
                    goals = ms.goal_cells(len(np.unique(w.pose[:, :2], axis=0)))
                    tg = ms.goal_targets(w.pose[:, :2], goals)
                cache[cfg['spec_hash']] = (w, wc, tg)
            w, wc, tg = cache[cfg['spec_hash']]
            try:
                row = score_net(rd, cfg, exp, tag, doc, step, w, wc, tg, lambda m: hbf(f'{tag} {m}'))
            except Exception as e:                     # recorded, never swallowed: the aggregate counts these
                row = dict(id=f'{exp}__{tag}__seed{cfg["seed"]}__{step}', exp=exp, tag=tag, seed=int(cfg['seed']),
                           step=step, run=str(rd), error=repr(e))
            R = row.pop('_R', None)
            if R is not None:
                np.save(out / 'pv' / f'{row["id"]}.npy', R)
            dest.open('x').write(json.dumps(row, default=js))
    hbf('done')
    (out / f'DONE_nets_lane{a.lane}').write_text('done\n')


# ------------------------------------------------------------------ the 230 earlier networks
def job_old230(a):
    from project7_retention.pomdp import layouts
    out = Path(a.out).expanduser()
    (out / 'old230').mkdir(parents=True, exist_ok=True)
    nets = json.loads(Path(a.list).read_text())
    base = Path(a.codes).expanduser()
    cache = {}
    for i, n in enumerate(nets):
        dest = out / 'old230' / f"{n['id']}.json"
        f = base / 'parts' / f"{n['id']}_codes.npz"
        if dest.exists() or not f.exists():
            continue
        if n['world_key'] not in cache:
            cache.clear()
            w = layouts.make(n['family'], **n['params'])
            goals = ms.goal_cells(len(np.unique(w.pose[:, :2], axis=0)))
            cache[n['world_key']] = (w, g3.world_distances(w, g3.random_walk_probs(w)), ms.goal_targets(w.pose[:, :2], goals))
        w, dist, tg = cache[n['world_key']]
        z = np.load(f)
        keep, M = z['keep'], z['means'].astype(float)
        part = g3.network_partials(M, dist, keep, w.N)
        row = dict(id=n['id'], source=n['source'], condition=n['condition'], family=n['family'], seed=n['seed'],
                   spec_hash=str(z['spec_hash']), N=int(w.N), states_kept=int(len(keep)), partial=part,
                   g7=ms.g7_readout(M, keep, tg[0], tg[1], alphas=ALPHAS), maxrss_gb=rss_gb())
        dest.open('x').write(json.dumps(row, default=js))
        beat(out / 'heartbeat_old230.txt')(f'{i + 1} of {len(nets)}')
    (out / 'DONE_old230').write_text('done\n')


# ------------------------------------------------------------------ synthetic codes and world quantities
_wd_cache = {}


def _cached_wall_distances(cells, rays=g3.BVC_RAYS, step=0.05, r_max=200.0):
    key = (cells.tobytes(), rays, step, r_max)
    if key not in _wd_cache:
        _wd_cache[key] = _orig_wd(cells, rays, step, r_max)
    return _wd_cache[key]


_orig_wd = g3.wall_distances


def code_fields(w, doc, M):
    maps, occ = g3.cell_maps(w, M, np.ones(w.N))
    return g3.field_measures(maps, occ, *barrier_arg(doc))


def job_models(a):
    """G1 fields on synthetic codes; G2 model matrices; G4 autocorrelation lengths. One writer per file."""
    from project7_retention.training import bridge
    out = Path(a.out).expanduser()
    (out / 'models').mkdir(parents=True, exist_ok=True)
    g3.wall_distances = _cached_wall_distances                      # same function, cached per cell set
    g3.SYN_NOISE = 0.0                                              # noise-free predictive code (frozen)
    # ---- G1
    g1 = json.loads((PRED / 'G1.json').read_text())['entries']
    rows = []
    for tag, e in g1.items():
        w = bridge.world_from_entry(e['document'])
        probs = g3.random_walk_probs(w)
        codes = {'predictive_d5': [g3.synthetic_codes(w, probs, k=5, seed=0)['predictive']]}
        codes['predictive_d5_tanh'] = [g3.synthetic_codes(w, probs, k=5, seed=s)['predictive_tanh'] for s in range(20, 25)]
        codes['bvc'] = [g3.bvc_code(w, seed=s) for s in range(20, 25)]
        for name, lst in codes.items():
            for j, M in enumerate(lst):
                rows.append(dict(tag=tag, code=name, draw=j, **code_fields(w, e['document'], M)))
        beat(out / 'heartbeat_models.txt')(f'g1 {tag}')
    (out / 'models' / 'g1_codes.json').open('x').write(json.dumps(rows, default=js))
    # ---- G2 model matrices
    e = json.loads((PRED / 'G2.json').read_text())['entries']['g2_lee_all']
    w = bridge.world_from_entry(e['document'])
    probs = g3.random_walk_probs(w)
    P = w.policy_matrix(probs)
    Q = g3.channel_stack(w, sorted(w.channels))
    for _ in range(5):
        Q = P @ Q
    cells, inv = np.unique(w.pose[:, :2], axis=0, return_inverse=True)
    inv = inv.ravel()
    bid, pid = ms.lee_block_index(cells)
    mats = {}
    _, F = ms.cell_means(w.pose[:, :2], Q, np.ones(w.N), 1)
    mats['predictive_d5'] = ms.partition_pv_corr(F, bid, pid)['R']
    for j, s in enumerate(range(20, 25)):
        _, F = ms.cell_means(w.pose[:, :2], g3.bvc_code(w, seed=s), np.ones(w.N), 1)
        mats[f'bvc_{j}'] = ms.partition_pv_corr(F, bid, pid)['R']
    # SR rows on the local 18 x 18 grid: per connected component, M = (I - gamma P)^-1, columns summed over headings
    from scipy.sparse.csgraph import connected_components
    ncomp, lab = connected_components(P, directed=False)
    local = np.zeros(w.N, np.int64)
    col, row_ = w.pose[:, 0], w.pose[:, 1]
    block = 19
    local = ((row_ - 1) % block) * block + ((col - 1) % block)                   # 0 .. 360, cell id inside a shape
    SRc = np.zeros((w.N, block * block))
    for c in range(ncomp):
        st = np.flatnonzero(lab == c)
        Pc = P[st][:, st].toarray()
        Mc = np.linalg.inv(np.eye(len(st)) - g3.SR_GAMMA * Pc)
        for j, s_ in enumerate(st):
            np.add.at(SRc[s_], local[st], Mc[j])
    _, F = ms.cell_means(w.pose[:, :2], SRc, np.ones(w.N), 1)
    mats['sr'] = ms.partition_pv_corr(F, bid, pid)['R']
    shape_of_block = np.arange(90) // 9
    np.savez(out / 'models' / 'g2_models.npz', shape_of_block=shape_of_block, spec_hash=w.spec_hash(), **mats)
    # ---- G4: autocorrelation length of the view along random-walk paths, per world
    g4 = json.loads((PRED / 'G4.json').read_text())['entries']
    seen, res = {}, []
    for tag, e in g4.items():
        h = e['document']['spec_hash']
        if h in seen:
            res.append(dict(tag=tag, **seen[h]))
            continue
        w = bridge.world_from_entry(e['document'])
        st, ac = bridge.paths(w, 200, 200, (bridge.HELDOUT_STREAM,))
        V = g3.channel_stack(w, ['vision'])[st].astype(np.float32)
        pose = w.pose[st]
        r = ms.autocorr_length(V, pose[..., :2], pose[..., 2])
        r_all = ms.autocorr_length(V, pose[..., :2], pose[..., 2], same_heading=False)
        seen[h] = dict(spec_hash=h, N=int(w.N), side=int(np.ptp(w.pose[:, 0]) + 1), same_heading=r, any_heading=r_all)
        res.append(dict(tag=tag, **seen[h]))
        beat(out / 'heartbeat_models.txt')(f'g4 {tag}')
    (out / 'models' / 'g4_autocorr.json').open('x').write(json.dumps(res, default=js))
    (out / 'DONE_models').write_text('done\n')


# ------------------------------------------------------------------ rows: Y1, Y2, N1, N1b, N3a
def job_rows(a):
    import torch
    from project7_retention.analysis import scenes_ed, symmetry_part1 as sp
    from project7_retention.training import bridge
    torch.set_num_threads(4)
    out = Path(a.out).expanduser()
    (out / 'rows').mkdir(parents=True, exist_ok=True)
    fz = json.loads((out / 'frozen.json').read_text())
    for fn, h in fz['code_sha256'].items():
        if sha(REPO / fn) != h:
            raise SystemExit(f'{fn} differs from frozen.json: refuse to score')
    hbf = beat(out / f'heartbeat_rows_lane{a.lane}.txt')
    pops = []
    for e, keep in (('Y1', lambda t: t.startswith('Y1_s')), ('Y2', lambda t: True), ('N3a', lambda t: not t.startswith('n3_g1') and not t.startswith('n3_l4')),
                    ('N1', lambda t: True), ('N1b', lambda t: True)):
        pops += [r for r in population((e,)) if keep(r[3])]
    pops = [r for i, r in enumerate(pops) if i % a.lanes == a.lane]
    cache = {}
    for n, (rd, cfg, exp, tag, doc) in enumerate(pops):
        for step in ('0', 'final'):
            dest = out / 'rows' / f'{exp}__{tag}__seed{cfg["seed"]}__{step}.json'
            if dest.exists():
                continue
            hbf(f'{n + 1} of {len(pops)} {tag} seed {cfg["seed"]} step {step}')
            if cfg['spec_hash'] not in cache:
                cache.clear()
                cache[cfg['spec_hash']] = bridge.world_from_entry(doc)
            w = cache[cfg['spec_hash']]
            row = dict(id=dest.stem, exp=exp, tag=tag, seed=int(cfg['seed']), step=step, run=str(rd),
                       policy=cfg.get('policy'), spec_hash=cfg['spec_hash'])
            try:
                if exp in ('Y1', 'Y2') or (exp == 'N3a' and ('_Y1_' in tag or '_Y2_' in tag)):
                    kind = 'Y1' if '_Y1_' in tag or tag.startswith('Y1_') else 'Y2'
                    row['measure'] = sp.measure_network(rd, w, kind, step)
                else:                                          # N1, N1b: scenes_ed.decode on 200 held-out paths
                    row['kernel_sha256'] = scenes_ed.check_policy_kernel(cfg)
                    col = sp.collect(rd, w, 200, step=step)
                    row['measure'] = scenes_ed.decode(w, col['states'], col['hidden'])
            except Exception as e:
                row['error'] = repr(e)
            row['maxrss_gb'] = rss_gb()
            dest.open('x').write(json.dumps(row, default=js))
    hbf('done')
    (out / f'DONE_rows_lane{a.lane}').write_text('done\n')


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('job', choices=('worlds', 'nets', 'old230', 'models', 'rows'))
    ap.add_argument('--out', required=True)
    ap.add_argument('--lane', type=int, default=0)
    ap.add_argument('--lanes', type=int, default=1)
    ap.add_argument('--steps', default='0,final')
    ap.add_argument('--list', default=str(HOME / 'symm/results/project7/geometry_20261120/networks.json'))
    ap.add_argument('--codes', default=str(HOME / 'symm/results/project7/geometry_20261120'))
    a = ap.parse_args(argv)
    os.environ.setdefault('OMP_NUM_THREADS', '4')
    {'worlds': job_worlds, 'nets': job_nets, 'old230': job_old230, 'models': job_models, 'rows': job_rows}[a.job](a)


if __name__ == '__main__':
    main()
