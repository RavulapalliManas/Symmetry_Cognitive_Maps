#!/usr/bin/env python3
"""Why most L4 target distinctions never split (owner decisions of 21 November 2026, item 3). Diagnostics only; no
registered rule changes and nothing here feeds a registered test. Outputs go to
cpu-angad:~/symm/results/project7/L4_scoring_seeds20-24/diagnostics/.

  value    (a) V5 of last_room for every payoff and cue-lag world, from the information sheets; rooms_translation's
           V5 of derived_m4 and side recomputed with info_sheet.sheet (the sheet's own arguments, seed 0, and a fresh
           seed 1); drho4 per cue-lag world at the final checkpoint, mean and 95% t interval over seeds, at the
           L4_amendment8 single-lag count
  window   (b) the training window from the run configs (path length, BPTT truncation, prediction horizon k) against
           the cue-payoff lags 2-32; the fraction of payoff steps whose cue lies inside the same training path;
           rooms_translation's median and mean secondary delay at payoff onsets, recomputed by info_sheet.sheet
  planted  (c) the rho-at-lag-4 probe and the A5 split-time rule on synthetic hidden states with planted retention
           0.1, 0.2 and 0.3 and a shuffled null, built on the kept steps of a real cache (cue-lag L8, 20,000 paths):
           in each state, with probability r, the hidden state carries the twin label
Peak memory: value and window run info_sheet.sheet for rooms_translation (its stored --max-mem-gb); planted holds
one cache (about 2,400 kept steps) and 64-unit synthetic states.

    python project7_retention/analysis/l4_diagnostics.py value   --out <dir>
    python project7_retention/analysis/l4_diagnostics.py window  --out <dir>
    python project7_retention/analysis/l4_diagnostics.py planted --out <dir> [--reps 5]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

R = Path.home() / 'symm/results/project7'
SCORES = R / 'L4_scoring_seeds20-24/L4_v2'
COUNTS = R / 'L4_scoring_counts_20261120'
FINAL = 320_000
CUE = [f'l4_cue_lag_refractory_L{x}' for x in (2, 4, 8, 16, 32)]
PAYOFF = ['l4_payoff_views_v2', 'l4_payoff_views_v4', 'l4_payoff_views_v8', 'l4_payoff_views_v16']


def write(out, name, doc):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    f = out / name
    if f.exists():
        raise FileExistsError(f)
    f.write_text(json.dumps(doc, indent=1, default=float))
    print(f, flush=True)


def rooms_sheet(seed):
    """info_sheet.sheet for rooms_translation with the stored sheet's arguments and the given seed."""
    from project7_retention.analysis import info_sheet as I
    from project7_retention.analysis import retention_l4 as L
    world, stored = L.heldout_world('rooms_translation')
    args = stored.get('args') or {}
    n, T = int(args.get('n', stored.get('n', 500))), int(args.get('T', stored.get('T', 200)))
    ob = args.get('obs_batches', stored.get('obs_batches', 'quantities'))
    t0 = time.time()
    doc = I.sheet(world, n, T, seed, ob, max_mem_gb=1.5, tag='rooms_translation')   # 1.5 GB: under the 2 GB bar
    return doc, stored, dict(n=n, T=T, seed=seed, obs_batches=ob, seconds=round(time.time() - t0, 1))


def drho4_table():
    from project7_retention.analysis import retention_l4 as L
    plan = L.count_plan(COUNTS / 'count_table.csv')
    rows = {}
    for w in CUE:
        out = {}
        for clk in L.NAMED_CLOCKS:
            k = f'last_room:{clk}'
            n_w, n_c = plan.get((w, k, 'single'), 10000), plan.get((L.value_zero_of(w), k, 'single'), 10000)
            vals = []
            for s in range(20, 25):
                fw = SCORES / f'n{n_w}' / f'score_{w}_s{s}_{FINAL}.json'
                fc = SCORES / f'n{n_c}' / f'score_{L.value_zero_of(w)}_s{s}_{FINAL}.json'
                if not (fw.exists() and fc.exists()):
                    continue
                a, b = json.loads(fw.read_text())['sets'][k], json.loads(fc.read_text())['sets'][k]
                ok = (a.get('n4') or 0) >= L.MIN_SPLIT and (b.get('n4') or 0) >= L.MIN_SPLIT
                vals.append(a['rho4'] - b['rho4'] if ok and a.get('rho4') is not None and b.get('rho4') is not None else np.nan)
            m, lo, hi = L._t_interval(vals)
            out[clk] = dict(paths_world=n_w, paths_control=n_c, per_seed=vals, n=int(np.isfinite(vals).sum()), mean=m, lo=lo, hi=hi,
                            interval_above_0=bool(np.isfinite(lo) and lo > 0))
        rows[w] = dict(V5_last_room=L._sheet_v5(w, 'last_room'), **out)
    return rows


def value(a):
    from project7_retention.analysis import retention_l4 as L
    tab = {w: L._sheet_v5(w, 'last_room') for w in CUE + PAYOFF}
    doc0, stored, run0 = rooms_sheet(0)
    doc1, _, run1 = rooms_sheet(1)
    rq = {}
    for lat in ('derived_m4', 'side'):
        rq[lat] = dict(sheet=stored['quantities'].get(lat, {}).get('value', {}).get('5', {}).get('mean'),
                       recomputed_seed0=doc0['quantities'].get(lat, {}).get('value', {}).get('5', {}).get('mean'),
                       recomputed_seed1=doc1['quantities'].get(lat, {}).get('value', {}).get('5', {}).get('mean'))
    dr = drho4_table()
    detected = {clk: sorted(((v['V5_last_room'], w) for w, v in dr.items() if v[clk]['interval_above_0']), key=lambda x: x[0])
                for clk in L.NAMED_CLOCKS}
    write(a.out, 'value.json', dict(last_room_V5_from_sheets=tab, rooms_translation_V5=rq, rooms_runs=[run0, run1],
                                    cue_lag_drho4=dr, weakest_world_with_drho4_interval_above_0={c: (v[0] if v else None)
                                                                                                for c, v in detected.items()}))


def window(a):
    import glob
    from project7_retention.analysis import retention_l4 as L
    cfgs = {}
    for f in sorted(glob.glob(str(R / 'L4_scoring_seeds20-24/runs_L4_all/*/seed_20/config.json'))):
        c = json.loads(Path(f).read_text())
        cfgs[c['world']] = {k: c.get(k) for k in ('path_len', 'k', 'n_steps', 'batch_size', 'anchors', 'tbptt', 'trunc', 'pred_offset')}
    T = {w: v['path_len'] for w, v in cfgs.items()}
    lags = {w: L.cue_lag_of(w) for w in CUE}
    inside = {w: (max(0, (T.get(w) or 200) - lg) / (T.get(w) or 200)) for w, lg in lags.items()}
    doc0, stored, run0 = rooms_sheet(0)

    def delays(doc):
        q = doc['quantities']['derived_m4']['delay_retrospective']
        return {k: {kk: q[k].get('discriminating', {}).get(kk) for kk in ('median', 'mean', 'n')} for k in q}
    write(a.out, 'window.json', dict(
        configs=cfgs, note_tbptt='train.py: --tbptt absent means full BPTT over the path (truncation = path length)',
        cue_payoff_lags=lags, fraction_of_payoff_steps_with_cue_inside_path=inside,
        rooms_translation_delay_sheet=delays(stored), rooms_translation_delay_recomputed=delays(doc0), rooms_run=run0))


def planted(a):
    """Synthetic states on the kept steps of cache_l4_cue_lag_refractory_L8 (20,000 paths, last_room:lag_moved)."""
    from project7_retention.analysis import retention_l4 as L
    cz = dict(np.load(COUNTS / 'n20000' / 'cache_l4_cue_lag_refractory_L8.npz'))
    k = 'last_room:lag_moved'
    tid, stp, state = cz[f'{k}__tid'].astype(int), cz[f'{k}__step'].astype(int), cz[f'{k}__state'].astype(int)
    lab, cell = cz[f'{k}__label'].astype(int), cz[f'{k}__cell'].astype(int)
    y = lab[state]
    D = 64

    def rho4_of(r, rep, shuffle=False):
        rng = np.random.default_rng(1000 * rep + int(r * 1000) + (7 if shuffle else 0))
        sign = np.where(y == 1, 1.0, -1.0)
        if shuffle:
            sign = rng.permutation(sign)
        carry = rng.random(len(y)) < r
        H = rng.normal(0, 1, (len(y), D)).astype(np.float32)
        H[:, 0] += 3.0 * sign * carry
        ev = dict(H=H, x=rng.normal(0, 1, (len(y), 20)).astype(np.float32), pos=np.stack([state, np.zeros(len(y), int)], 1),
                  lag=cz[f'{k}__lag'].astype(int), tid=tid, B=cz[f'{k}__B'].astype(float))
        rws, _ = L.estimate(ev, lab, cell, rep, None)
        return L.rho_at_lag(rws, L.LAG4, 'rho_net_logit'), next((int(x['n_scored']) for x in rws if x['lo'] == L.LAG4 and x['hi'] == L.LAG4), 0)

    out = dict(cache='n20000/cache_l4_cue_lag_refractory_L8.npz', set=k, kept_steps=len(y), units=D, levels={})
    for r in (0.0, 0.1, 0.2, 0.3, 'shuffled_0.3'):
        shuffle = r == 'shuffled_0.3'
        rr = 0.3 if shuffle else r
        vals = [rho4_of(rr, rep, shuffle) for rep in range(a.reps)]
        rho = [v[0] for v in vals]
        m, lo, hi = L._t_interval(rho)
        out['levels'][str(r)] = dict(rho4=rho, n4=[v[1] for v in vals], mean=m, lo=lo, hi=hi)
        print(r, out['levels'][str(r)], flush=True)
    # A5 split-time rule: planted retention rising linearly to r over the 10 window checkpoints, control r = 0
    steps = [32000, 38108, 49720, 64871, 84638, 110429, 144079, 187982, 245264, 320000]
    ctrl = {rep: [rho4_of(0.0, 100 + 10 * rep + i)[0] for i in range(len(steps))] for rep in range(a.reps)}
    out['split'] = {}
    for r in (0.1, 0.2, 0.3):
        det = []
        for rep in range(a.reps):
            world = [rho4_of(r * (i + 1) / len(steps), 200 + 10 * rep + i)[0] for i in range(len(steps))]
            d4 = np.array(world) - np.array(ctrl[rep])
            det.append(L.split_time(steps, d4))
        out['split'][str(r)] = dict(split_times=det, n_split=int(np.isfinite(det).sum()), n=a.reps)
        print('split', r, out['split'][str(r)], flush=True)
    write(a.out, 'planted.json', out)


def lean_v5(world, latent, n, T, seed, obs_batches, max_mem_gb=2.0):
    """V5 of one latent exactly as info_sheet.compute builds it (same paths, observation batches and oracle), without
    the trace and the other quantities: mean over every step of oracle value[5]. Derived latents are added with
    derived.with_latents as compute does."""
    from project7_retention.analysis import info_sheet as I
    from project7_retention.policies import RandomWalk
    from project7_retention.pomdp import derived, oracle
    probs = RandomWalk().p[:world.A]
    W = world
    if latent.startswith('derived_'):
        d1 = derived.derive(world, probs, T, 1)
        d4 = derived.derive(world, probs, T, 4, alias1=d1.alias, named=False)
        lats = {lat.name: lat for lat in (derived.derived_latent(d1, 'derived_m1'), derived.derived_latent(d4, 'derived_m4'))}
        W = derived.with_latents(world, lats)
    states, actions = world.sample_paths(RandomWalk(), n, T, seed)
    mem = max_mem_gb * 2 ** 30
    obatch = I.batch_size(world, T, I.KS, mem) if obs_batches == 'quantities' else n
    run_batch = max(1, min(obatch, I.batch_size(W, T, I.KS, 0.5 * mem)))
    vals = []
    for b, lo in enumerate(range(0, n, obatch)):
        osl = slice(lo, min(lo + obatch, n))
        obs = W.observe(states[osl], actions[osl], seed, batch=b if obs_batches == 'quantities' else 0)
        m = osl.stop - osl.start
        for rlo in range(0, m, run_batch):
            sl = slice(rlo, min(rlo + run_batch, m))
            res = oracle.run(W, probs, states[osl][sl], I._sub(obs, sl), latents=[latent], ks=I.KS,
                             chunk=max(1, min(500, int(25e6 // (8 * W.N)))))
            vals.append(np.asarray(res[latent]['value'][5], float).ravel())
            del res
        del obs
    return I._mean(np.concatenate(vals))


def v5(a):
    """(a) recomputed V5: last_room for the timed worlds, derived_m4 and side for rooms_translation, with the stored
    sheet value beside each (the recomputation must reproduce it)."""
    from project7_retention.analysis import retention_l4 as L
    worlds = a.worlds or (PAYOFF + ['l4_cue_lag_refractory_L8', 'l4_cue_lag_refractory_L16', 'l4_cue_lag_refractory_L32'])
    out = {}
    for t in worlds:
        w, sh = L.heldout_world(t)
        lats = ['derived_m4', 'side'] if t == 'rooms_translation' else ['last_room']
        for lat in lats:
            t0 = time.time()
            r = lean_v5(w, lat, int(sh['n']), int(sh['T']), int(sh['seed']), sh['obs_batches'])
            stored = sh['quantities'][lat]['value']['5']
            out[f'{t}|{lat}'] = dict(recomputed=r, sheet=stored, identical=bool(r['mean'] == stored['mean'] and r['n'] == stored['n']),
                                     seconds=round(time.time() - t0, 1))
            print(t, lat, out[f'{t}|{lat}'], flush=True)
    write(a.out, a.name or 'v5_recomputed.json', out)


def pilot_v5(a):
    """V5 of last_room for candidate pilot worlds: cue lag L (default 6) at payoff amplitudes --amps, built as the L4
    cue-lag worlds (pomdp_derived._T), with the L4 cue-lag sheet's arguments (200 paths of 1,000 steps, seed 0, one
    observation batch). --views > 1 adds payoff_views (as the L4 payoff-views worlds) and names the file _v<views>."""
    from project7_retention.analysis import pomdp_derived as pdr
    from project7_retention.pomdp import lagged
    out = {}
    for amp in a.amps:
        w = lagged.make_lagged(**dict(pdr._T, L=a.lag, a=float(amp), **({'payoff_views': a.views} if a.views > 1 else {})))
        t0 = time.time()
        r = lean_v5(w, 'last_room', 200, 1000, 0, 'single')
        out[str(amp)] = dict(L=a.lag, a=float(amp), payoff_views=a.views, spec_hash=w.spec_hash(), V5=r, seconds=round(time.time() - t0, 1))
        print(out[str(amp)], flush=True)
    write(a.out, f'pilot_v5_L{a.lag}' + (f'_v{a.views}' if a.views > 1 else '') + '.json', out)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('what', choices=('value', 'window', 'planted', 'v5', 'pilot_v5'))
    ap.add_argument('--worlds', nargs='*', default=None)
    ap.add_argument('--name', default=None)
    ap.add_argument('--lag', type=int, default=6)
    ap.add_argument('--views', type=int, default=1)
    ap.add_argument('--amps', nargs='*', type=float, default=[80 / 255, 160 / 255, 320 / 255, 640 / 255, 1280 / 255])
    ap.add_argument('--out', required=True)
    ap.add_argument('--reps', type=int, default=5)
    a = ap.parse_args(argv)
    dict(value=value, window=window, planted=planted, v5=v5, pilot_v5=pilot_v5)[a.what](a)


if __name__ == '__main__':
    main()
