#!/usr/bin/env python3
"""EXPERIMENT_LEDGER.md section 43: field size and scene correlation at fixed arena size.

N1 and N1b networks share a geometry within three families (translated rooms; C4 arena, full head direction; C4
arena, constant head direction) and differ in texture (plain, random_cells, white, natural) and policy
(random_walk, rodent). Question: across textures at one geometry and policy, does field area follow the spatial
autocorrelation length of the view, or is it equal (arena size)?

Reused unchanged: measures.autocorr_length (the G4 length), geometry_g3.collect_trained / cell_maps /
field_measures (the G4 field area), measures.t_ci / spearman / exact_permutation_p, score.population.

Jobs (python -I texture_fields.py JOB --out DIR):
  lengths    lengths of the arms only (no network is read). lengths.json, written once.
  freeze     apply the void rule to lengths.json, write frozen.json (code hashes, choices, void decisions). Once.
  score      field measures of every network of the non-void families, step 0 and final. One JSON per (network,
             step) in DIR/parts, written once ('x').
  aggregate  tables from lengths.json and parts: summary.json (the formulas of frozen.json, no new threshold).

Peak memory (stated before launch): lengths: 200 paths x 201 steps x 147 x float32 = 24 MB per view array, three
arrays plus centred copies <= 0.2 GB; static map: N x N float64 Gram = 13 MB at N = 1,296. score: sums
(1,296 x 500) float64 = 5 MB, hidden batches 25 x 200 x 500 x 4 = 10 MB, torch ~0.6 GB. Stated peak 1.5 GB.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))

from project7_retention.analysis.geometry_followup import measures as ms          # noqa: E402

ARMS = ('plain', 'random_cells', 'white', 'natural')
GEOMS = {'rooms': 'n1_rooms_', 'arena_full': 'n1_arena_s4_', 'arena_const': 'n1b_arena_s4_const_'}
POLICIES = ('random_walk', 'rodent')
EXPS = ('N1', 'N1b')
VOID_SPREAD = 0.10                                  # ledger section 43: void if the lengths differ by less than 10%
N_PATHS, T_PATHS = 200, 200                         # the G4 collection (score.job_models)
FILES = ['project7_retention/analysis/geometry_followup/measures.py',
         'project7_retention/analysis/geometry_followup/score.py',
         'project7_retention/analysis/geometry_followup/texture_fields.py',
         'project7_retention/analysis/geometry_g3.py', 'project7_retention/analysis/scenes_ed.py',
         'project7_retention/rodent.py']


def parse_tag(tag: str):
    """(geometry, arm, policy) of an N1 or N1b tag, e.g. n1_arena_s4_natural_rodent -> (arena_full, natural, rodent)."""
    pol = 'rodent' if tag.endswith('_rodent') else 'random_walk'
    t = tag[:-len('_rodent')] if pol == 'rodent' else tag
    for g, pre in GEOMS.items():
        if t.startswith(pre) and t[len(pre):] in ARMS:
            return g, t[len(pre):], pol
    raise ValueError(f'not an N1 or N1b texture tag: {tag}')


# ------------------------------------------------------------------ the length of the static map
def static_autocorr_length(V: np.ndarray, xy: np.ndarray, hd: np.ndarray, r_max: int = 60, same_heading: bool = True,
                           min_pairs: int = 30) -> dict:
    """Spatial autocorrelation length of the view over the whole map, in cells, same definition as
    measures.autocorr_length with every ordered pair of states (i, j) in place of the pairs along paths.

    V (N, D) one view per state, xy (N, 2), hd (N,). mu is the mean over states, var = mean |V - mu|^2; the pair
    contributes C = (V_i - mu).(V_j - mu) / var to the bin round(|xy_j - xy_i|), pairs of equal heading only when
    same_heading (i = j is the r = 0 pair). The length is the first bin (count >= min_pairs) whose mean falls below
    1/e, by linear interpolation from the previous bin; nan when none does. Memory: N x N float64."""
    V = np.asarray(V, float)
    Vc = V - V.mean(0)
    var = float((Vc ** 2).sum(-1).mean())
    G = (Vc @ Vc.T) / var
    r = np.linalg.norm(xy[:, None, :].astype(float) - xy[None, :, :].astype(float), axis=-1)
    keep = (hd[:, None] == hd[None, :]) if same_heading else np.ones(G.shape, bool)
    b = np.rint(r[keep]).astype(int)
    w = G[keep]
    ok = b <= r_max
    sums = np.bincount(b[ok], weights=w[ok], minlength=r_max + 1)
    cnts = np.bincount(b[ok], minlength=r_max + 1).astype(float)
    good = cnts >= min_pairs
    rr = np.flatnonzero(good)
    C = sums[good] / cnts[good]
    return dict(length_cells=first_crossing(rr, C), bins=rr.tolist(), C=C.tolist(), n_pairs=int(cnts.sum()), var=var)


def first_crossing(x, C, thr: float = 1.0 / np.e) -> float:
    """First x where the binned mean C falls below thr, linear interpolation from the previous bin (the rule of
    measures.autocorr_length); nan if it never does."""
    for i in range(len(C)):
        if C[i] < thr:
            if i == 0:
                return float(x[0])
            f = (C[i - 1] - thr) / (C[i - 1] - C[i])
            return float(x[i - 1] + f * (x[i] - x[i - 1]))
    return float('nan')


# ------------------------------------------------------------------ properties that can ride along with the length
def view_properties(Vmean: np.ndarray, Vreal: np.ndarray | None = None) -> dict:
    """Properties of an arm's views, all on the same states.
    Vmean (N, D): the world's mean view per state. Vreal (n, D): realised network inputs (any number of draws).
    contrast_between_states  mean over pixels of the SD of the mean view across states (how much the scene varies)
    view_variance            mean |V - mu|^2 over states (the denominator of the autocorrelation)
    mean_level               mean of the mean view
    n_distinct_mean_views    distinct rows of the mean table at 1e-6 (the number of distinguishable places)
    realised_*               level, SD across pixels and fraction of distinct rows of the realised inputs given
    (the noise SD of the realised input about the mean view is added by condition_lengths)
    """
    Vmean = np.asarray(Vmean, float)
    mu = Vmean.mean(0)
    out = dict(contrast_between_states=float(Vmean.std(0).mean()),
               view_variance=float(((Vmean - mu) ** 2).sum(-1).mean()),
               mean_level=float(Vmean.mean()),
               n_distinct_mean_views=int(len(np.unique(np.round(Vmean, 6), axis=0))),
               n_states=int(len(Vmean)))
    if Vreal is not None:
        Vreal = np.asarray(Vreal, float)
        out['realised_mean_level'] = float(Vreal.mean())
        out['realised_sd_across_pixels'] = float(Vreal.std(0).mean())
        out['realised_distinct_fraction'] = float(len(np.unique(np.round(Vreal, 5), axis=0)) / len(Vreal))
    return out


def void_rule(lengths: dict, spread: float = VOID_SPREAD) -> dict:
    """Ledger section 43: the family is void if the lengths of its arms differ by less than `spread` (10%).
    lengths: arm -> length (nan when undefined). Primary spread = max / min - 1; the alternative
    (max - min) / mean is recorded. Void when the primary spread is below `spread`; a family with fewer than
    two defined lengths is `undefined` and also void (no length order exists)."""
    v = {a: float(x) for a, x in lengths.items() if np.isfinite(x) and x > 0}
    if len(v) < 2:
        return dict(void=True, reason='fewer than two defined lengths', spread=float('nan'), spread_alt=float('nan'),
                    n_defined=len(v))
    hi, lo = max(v.values()), min(v.values())
    s = hi / lo - 1.0
    s_alt = (hi - lo) / float(np.mean(list(v.values())))
    return dict(void=bool(s < spread), reason='spread below threshold' if s < spread else 'spread at or above threshold',
                spread=float(s), spread_alt=float(s_alt), n_defined=len(v), arm_max=max(v, key=v.get),
                arm_min=min(v, key=v.get))


# ------------------------------------------------------------------ area against length: the registered reading
def rho_by_seed(area: dict, length: dict, seeds) -> dict:
    """area[(arm, seed)] and length[arm] over the arms of one family. Per seed the Spearman of the arm areas
    against the arm lengths (arms with a finite area and length only), mean and 95% t interval over seeds; and the
    Spearman of the seed-mean areas against the lengths with the exact one-sided permutation p over the arm
    orderings (n arms <= 8)."""
    arms = [a for a in length if np.isfinite(length[a])]
    per = []
    for s in seeds:
        xs = [length[a] for a in arms if np.isfinite(area.get((a, s), float('nan')))]
        ys = [area[(a, s)] for a in arms if np.isfinite(area.get((a, s), float('nan')))]
        per.append(ms.spearman(xs, ys) if len(xs) >= 3 else float('nan'))
    mean_area = [float(np.nanmean([area.get((a, s), float('nan')) for s in seeds])) for a in arms]
    lens = [length[a] for a in arms]
    perm = ms.exact_permutation_p(lens, mean_area) if len(arms) >= 3 and np.isfinite(mean_area).all() else dict(rho=float('nan'), p=float('nan'), n=len(arms))
    return dict(per_seed=per, seed_interval=ms.t_ci(per), arm_means=perm, arms=arms)


# ------------------------------------------------------------------ jobs
def _imports():
    from project7_retention.analysis import geometry_g3 as g3
    from project7_retention.analysis.geometry_followup import score as sc
    from project7_retention.training import bridge
    return g3, sc, bridge


def conditions():
    """[(tag, geometry, arm, policy, document, [(run_dir, cfg)])] of the 24 N1 and N1b conditions that have networks."""
    g3, sc, bridge = _imports()
    pop = sc.population(EXPS)
    by = {}
    for rd, cfg, exp, tag, doc in pop:
        by.setdefault(tag, dict(doc=doc, runs=[]))['runs'].append((rd, cfg))
    out = []
    for tag, v in sorted(by.items()):
        g, arm, pol = parse_tag(tag)
        out.append((tag, g, arm, pol, v['doc'], sorted(v['runs'], key=lambda r: int(r[1]['seed']))))
    return out


def policy_paths(w, policy, bridge):
    if policy == 'random_walk':
        return bridge.paths(w, N_PATHS, T_PATHS, (bridge.HELDOUT_STREAM,))
    from project7_retention import rodent
    return rodent.policy_paths(w, N_PATHS, T_PATHS, (bridge.HELDOUT_STREAM,), policy=policy)


def realised_views(w, st, ac, bridge, batch: int = 25):
    """(n, T + 1, 147) float32 network input views on paths (st, ac), drawn as the held-out batches of
    geometry_g3.collect_trained draw them (bridge.encode, HELDOUT_STREAM, batch index lo // batch)."""
    lay = bridge.layout(w)
    out = []
    for lo in range(0, st.shape[0], batch):
        enc = bridge.encode(w, lay, st[lo:lo + batch], ac[lo:lo + batch], bridge.HELDOUT_STREAM, lo // batch)
        if enc['u8'] is not None and enc['extra'] is None:
            out.append(enc['u8'].astype(np.float32) * np.float32(1 / 255))
        elif enc['u8'] is None and enc['extra'] is not None and enc['extra'].shape[-1] == 147:
            out.append(enc['extra'].astype(np.float32))
        else:
            raise ValueError('the network input is not a single 147-value view')
    return np.concatenate(out)


def condition_lengths(w, policy, bridge, g3):
    st, ac = policy_paths(w, policy, bridge)
    pose = w.pose[st]
    xy, hd = pose[..., :2], pose[..., 2]
    Vm = g3.channel_stack(w, ['vision']).astype(np.float32)                      # (N, 147), the G4 view
    res = dict(policy=policy, N=int(w.N), side=int(np.ptp(w.pose[:, 0]) + 1), n_paths=int(st.shape[0]),
               n_steps=int(st.shape[1]))
    res['mean_view_policy_paths'] = ms.autocorr_length(Vm[st], xy, hd)             # primary: the G4 code, the arm's own policy
    res['mean_view_any_heading'] = ms.autocorr_length(Vm[st], xy, hd, same_heading=False)
    if policy != 'random_walk':
        st0, _ = bridge.paths(w, N_PATHS, T_PATHS, (bridge.HELDOUT_STREAM,))
        p0 = w.pose[st0]
        res['mean_view_random_walk_paths'] = ms.autocorr_length(Vm[st0], p0[..., :2], p0[..., 2])
    Vr = realised_views(w, st, ac, bridge)
    res['realised_view_policy_paths'] = ms.autocorr_length(Vr, xy, hd)
    res['static_mean_map'] = static_autocorr_length(Vm.astype(float), w.pose[:, :2], w.pose[:, 2])
    ch = w.channels['vision']
    one_draw = np.asarray(ch.sample(np.arange(w.N), np.random.default_rng(0)), float).reshape(w.N, -1)
    res['static_one_draw_map'] = static_autocorr_length(one_draw, w.pose[:, :2], w.pose[:, 2])
    res['properties'] = view_properties(Vm, Vr.reshape(-1, Vr.shape[-1])[::50])
    diff = Vr - Vm[st]                                                           # realised input minus the mean view, every step
    res['properties']['realised_minus_mean_sd'] = float(diff.std())
    res['properties']['realised_minus_mean_bias'] = float(diff.mean())
    for k in ('mean_view_policy_paths', 'mean_view_any_heading', 'mean_view_random_walk_paths', 'realised_view_policy_paths'):
        if k in res:
            res[k] = {a: b for a, b in res[k].items() if a not in ('bins', 'C')} | dict(bins=res[k]['bins'][:12], C=res[k]['C'][:12])
    return res


def job_lengths(a):
    g3, sc, bridge = _imports()
    out = Path(a.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    rows, cache = [], {}
    for tag, g, arm, pol, doc, runs in conditions():
        h = doc['spec_hash']
        if h not in cache:
            cache.clear()
            cache[h] = bridge.world_from_entry(doc)
        r = condition_lengths(cache[h], pol, bridge, g3)
        rows.append(dict(tag=tag, geometry=g, arm=arm, spec_hash=h, n_networks=len(runs), **r))
        sc.beat(out / 'heartbeat_lengths.txt')(f'{tag}')
    with (out / 'lengths.json').open('x') as f:
        f.write(json.dumps(dict(written_utc=sc.now(), n_conditions=len(rows), maxrss_gb=sc.rss_gb(), rows=rows), default=sc.js))
    (out / 'DONE_lengths').write_text('done\n')


def families_from_lengths(rows, key=('mean_view_policy_paths', 'length_cells')):
    fam = {}
    for r in rows:
        fam.setdefault((r['geometry'], r['policy']), {})[r['arm']] = r[key[0]][key[1]]
    return fam


CHOICES = {
    'unit': 'the network (5 seeds, 20-24 per condition). A family is one geometry and one policy: 3 geometries x 2 policies = 6 families of 4 textures; networks trained from the same seed share their initial weights, so arms are paired by seed',
    'length_primary': 'measures.autocorr_length (the G4 code, unchanged) on the mean view channel_stack(w, [vision]) along 200 held-out paths of 200 steps of the family policy (bridge.paths for random_walk, rodent.policy_paths for rodent; HELDOUT_STREAM), same-heading pairs, lags 1-150, 1/e crossing in cells',
    'length_secondary': 'the same on the realised network input (bridge.encode batches of collect_trained; equal to the mean view for a frozen texture up to uint8 rounding, one fresh draw per step for random_cells); the same on random_walk paths for the rodent families; any-heading pairs; static map: static_autocorr_length (all pairs of states of equal heading) on the mean view and on one draw per state',
    'void_rule': 'ledger section 43: a family is void when max/min - 1 of its four primary lengths is below 0.10 (alternative (max - min)/mean recorded). A void family is not a test of length: its fields are still scored and reported as description, and it is left out of the reading. A family with fewer than two defined lengths is void',
    'field_measures': 'geometry_g3.collect_trained on n_paths_for(world) held-out paths of the training policy, per-state mean hidden state, cell_maps (all headings pooled), geometry_g3.field_measures without a barrier: median_field_area (cells; median over spatially tuned units of the mean area of the unit fields), mean_fields (mean number of fields per tuned unit), n_tuned (units with Skaggs information > 0.3 and at least one field, of 500). Step 0 = ckpt_0.pt, trained = ckpt_final.pt. scenes_ed.check_policy_kernel: a rodent network whose training rodent.py hash differs is an error row',
    'reported': 'per family, arm and step: mean and 95% t interval over seeds of area, number of fields, tuned-unit count; trained minus step 0 per seed; each arm minus the arm of smallest primary length per seed, trained and step 0',
    'area_against_length': 'per family and step: Spearman of arm area against arm primary length per seed (mean and 95% t over the 5 seeds) and of the seed-mean areas with the exact one-sided permutation p (4 arms: smallest possible p 1/24); the same with the realised-view length and the static-map length; area divided by length squared per arm',
    'reading': 'follows scene correlation: in non-void families the trained per-seed rho interval lies above 0 and the step-0 rho is smaller; follows arena size: every trained arm contrast interval includes 0. Anything else is reported as mixed. Exploratory; no bar',
    'confounds': 'per family, the four arms are ranked by the primary length and by each other property (contrast between states, view variance, mean level, number of distinct mean views, realised-view length, static length, realised distinct fraction, noise SD); Spearman between the length order and each property order (n = 4), |rho| >= 0.8 is called confounded in this design',
    'limits_stated_before_scoring': 'area is a median over tuned units and the set of tuned units changes with the arm, so n_tuned is reported next to it; 4 arms per family cannot separate a length effect from any other property that orders the arms the same way; random_cells and the other arms differ in the input path (float against uint8)',
}


def job_freeze(a):
    g3, sc, bridge = _imports()
    out = Path(a.out).expanduser()
    L = json.loads((out / 'lengths.json').read_text())
    fam = families_from_lengths(L['rows'])
    fam_alt = families_from_lengths(L['rows'], ('realised_view_policy_paths', 'length_cells'))
    decisions = {}
    for (g, p), lens in sorted(fam.items()):
        d = void_rule(lens)
        d['lengths'] = lens
        d['void_if_realised_view_used'] = void_rule(fam_alt[(g, p)])['void']
        d['spread_without_plain'] = void_rule({k: v for k, v in lens.items() if k != 'plain'})['spread']
        d['realised_lengths'] = fam_alt[(g, p)]
        decisions[f'{g}__{p}'] = d
    pop = sc.population(EXPS)                                      # every network is scored; void families are descriptive only
    fz = dict(written_utc=sc.now(), purpose='EXPERIMENT_LEDGER.md section 43; written after the lengths of the arms and before any field is scored',
              code_sha256={f: sc.sha(REPO / f) for f in FILES}, lengths_json_sha256=sc.sha(out / 'lengths.json'),
              n_conditions=L['n_conditions'], families=decisions, n_networks_to_score=len(pop),
              n_networks_in_population=len(pop), choices=CHOICES)
    with (out / 'frozen.json').open('x') as f:
        f.write(json.dumps(fz, indent=1, default=sc.js))
    print(json.dumps({k: dict(void=v['void'], spread=v['spread'], spread_alt=v['spread_alt'], void_realised=v['void_if_realised_view_used']) for k, v in decisions.items()}, indent=1))
    print('networks to score', len(pop), 'of', fz['n_networks_in_population'])


def job_score(a):
    import torch
    g3, sc, bridge = _imports()
    from project7_retention.analysis import scenes_ed
    torch.set_num_threads(4)
    out = Path(a.out).expanduser()
    (out / 'parts').mkdir(parents=True, exist_ok=True)
    fz = json.loads((out / 'frozen.json').read_text())
    for fn, h in fz['code_sha256'].items():
        if sc.sha(REPO / fn) != h:
            raise SystemExit(f'{fn} differs from frozen.json: refuse to score')
    todo = [(tag, g, arm, pol, doc, rd, cfg) for tag, g, arm, pol, doc, runs in conditions() for rd, cfg in runs]
    hb = sc.beat(out / 'heartbeat_score.txt')
    cache = {}
    for n, (tag, g, arm, pol, doc, rd, cfg) in enumerate(todo):
        for step in ('0', 'final'):
            dest = out / 'parts' / f'{tag}__seed{cfg["seed"]}__{step}.json'
            if dest.exists():
                continue
            hb(f'{n + 1} of {len(todo)} {tag} seed {cfg["seed"]} step {step}')
            if cfg['spec_hash'] not in cache:
                cache.clear()
                cache[cfg['spec_hash']] = bridge.world_from_entry(doc)
            w = cache[cfg['spec_hash']]
            row = dict(id=dest.stem, tag=tag, geometry=g, arm=arm, policy=pol, seed=int(cfg['seed']), step=step,
                       run=str(rd), spec_hash=cfg['spec_hash'])
            try:
                row['kernel_sha256'] = scenes_ed.check_policy_kernel(cfg)
                sums, counts, info = g3.collect_trained(rd, w, g3.n_paths_for(w), step=step, beat=lambda m: hb(f'{tag} {m}'))
                maps, occ = g3.cell_maps(w, sums, counts)
                row['fields'] = g3.field_measures(maps, occ)
                row['info'] = info
                row['states_below_min_visits'] = int((counts < g3.MIN_VISITS).sum())
            except Exception as e:                      # recorded, never swallowed; the aggregate counts these
                row['error'] = repr(e)
            row['maxrss_gb'] = sc.rss_gb()
            with dest.open('x') as f:
                f.write(json.dumps(row, default=sc.js))
    hb('done')
    (out / 'DONE_score').write_text('done\n')


# ------------------------------------------------------------------ aggregate
def _vals(rows, key):
    return {(r['arm'], r['seed']): r['fields'][key] for r in rows}


def spearman_n(x, y):
    return ms.spearman(x, y)


def job_aggregate(a):
    out = Path(a.out).expanduser()
    fz = json.loads((out / 'frozen.json').read_text())
    L = json.loads((out / 'lengths.json').read_text())
    parts = [json.loads(p.read_text()) for p in sorted((out / 'parts').glob('*.json'))]
    errors = [p for p in parts if 'error' in p]
    ok = [p for p in parts if 'error' not in p]
    seeds = sorted({p['seed'] for p in ok})
    measures = ('median_field_area', 'mean_fields', 'n_tuned')
    lens = {(r['geometry'], r['policy'], r['arm']): r for r in L['rows']}
    res = dict(n_parts=len(parts), n_errors=len(errors), errors=[(e['id'], e['error']) for e in errors], families={})
    for key, d in fz['families'].items():
        g, pol = key.split('__')
        fam = dict(void=d['void'], spread=d['spread'], lengths=d['lengths'])
        res['families'][key] = fam
        if d['void'] and d['n_defined'] < 2:
            continue
        rows = [p for p in ok if p['geometry'] == g and p['policy'] == pol]
        fam['n_networks'] = len({(p['arm'], p['seed']) for p in rows})
        small = d['arm_min']
        fam['per_arm'], fam['trained_minus_step0'], fam['arm_minus_smallest'] = {}, {}, {}
        for arm in ARMS:
            for m in measures:
                for step in ('0', 'final'):
                    v = [p['fields'][m] for p in rows if p['arm'] == arm and p['step'] == step]
                    fam['per_arm'].setdefault(arm, {}).setdefault(m, {})[step] = ms.t_ci(v)
                dv = []
                for s in seeds:
                    t = [p['fields'][m] for p in rows if p['arm'] == arm and p['seed'] == s and p['step'] == 'final']
                    z = [p['fields'][m] for p in rows if p['arm'] == arm and p['seed'] == s and p['step'] == '0']
                    dv.append(t[0] - z[0] if t and z else float('nan'))
                fam['trained_minus_step0'].setdefault(arm, {})[m] = ms.t_ci(dv)
        for arm in ARMS:
            if arm == small:
                continue
            for m in measures:
                for step in ('0', 'final'):
                    dv = []
                    for s in seeds:
                        x = [p['fields'][m] for p in rows if p['arm'] == arm and p['seed'] == s and p['step'] == step]
                        y = [p['fields'][m] for p in rows if p['arm'] == small and p['seed'] == s and p['step'] == step]
                        dv.append(x[0] - y[0] if x and y else float('nan'))
                    fam['arm_minus_smallest'].setdefault(arm, {}).setdefault(m, {})[step] = ms.t_ci(dv)
        fam['smallest_length_arm'] = small
        fam['area_against_length'] = {}
        for lname, lget in (('primary', lambda r: r['mean_view_policy_paths']['length_cells']),
                            ('realised', lambda r: r['realised_view_policy_paths']['length_cells']),
                            ('static', lambda r: r['static_mean_map']['length_cells'])):
            length = {arm: lget(lens[(g, pol, arm)]) for arm in ARMS}
            for step in ('0', 'final'):
                area = {(p['arm'], p['seed']): p['fields']['median_field_area'] for p in rows if p['step'] == step}
                fam['area_against_length'].setdefault(lname, {})[step] = rho_by_seed(area, length, seeds) | dict(lengths=length)
        fam['area_over_length_squared'] = {arm: {step: fam['per_arm'][arm]['median_field_area'][step]['mean']
                                                 / lens[(g, pol, arm)]['mean_view_policy_paths']['length_cells'] ** 2
                                                 for step in ('0', 'final')} for arm in ARMS}
    for key, fam in res['families'].items():
        if fam['void']:
            fam['reading'] = 'void: lengths differ by less than 10%, not a test of length'
            continue
        a = fam['area_against_length']['primary']
        tr, z = a['final']['seed_interval'], a['0']['seed_interval']
        flat = all(c['median_field_area']['final']['lo'] <= 0 <= c['median_field_area']['final']['hi']
                   for c in fam['arm_minus_smallest'].values())
        if tr['lo'] > 0 and z['mean'] < tr['mean']:
            fam['reading'] = 'follows scene correlation'
        elif flat:
            fam['reading'] = 'follows arena size (every trained arm contrast includes 0)'
        else:
            fam['reading'] = 'mixed'
    # properties and the confound table: all 6 families, void or not (lengths only)
    props = ('contrast_between_states', 'view_variance', 'mean_level', 'n_distinct_mean_views', 'realised_distinct_fraction',
             'realised_minus_mean_sd')
    conf = {}
    for key, d in fz['families'].items():
        g, pol = key.split('__')
        length = [lens[(g, pol, arm)]['mean_view_policy_paths']['length_cells'] for arm in ARMS]
        row = {}
        for pn in props:
            v = [lens[(g, pol, arm)]['properties'][pn] for arm in ARMS]
            row[pn] = dict(values=dict(zip(ARMS, v)), rho_with_length=ms.spearman(length, v))
        for ln, lg in (('realised_view_length', lambda r: r['realised_view_policy_paths']['length_cells']),
                       ('static_length', lambda r: r['static_mean_map']['length_cells']),
                       ('static_one_draw_length', lambda r: r['static_one_draw_map']['length_cells'])):
            v = [lg(lens[(g, pol, arm)]) for arm in ARMS]
            row[ln] = dict(values=dict(zip(ARMS, v)), rho_with_length=ms.spearman(length, v))
        conf[key] = row
    res['confounds'] = conf
    with (out / 'summary.json').open('x') as f:
        f.write(json.dumps(res, indent=1, default=sc_js))
    print('parts', len(parts), 'errors', len(errors), 'seeds', seeds)


def sc_js(x):
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, np.floating):
        return float(x)
    if isinstance(x, np.ndarray):
        return x.tolist()
    return str(x)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('job', choices=('lengths', 'freeze', 'score', 'aggregate'))
    ap.add_argument('--out', required=True)
    a = ap.parse_args(argv)
    os.environ.setdefault('OMP_NUM_THREADS', '4')
    {'lengths': job_lengths, 'freeze': job_freeze, 'score': job_score, 'aggregate': job_aggregate}[a.job](a)


if __name__ == '__main__':
    main()
