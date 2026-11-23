#!/usr/bin/env python3
"""L4d (predictions/L4d.json): finite data and over-folding. Tests T1-T3, the claim and the failure rule, as
registered; command frozen in predictions/L4d_amendment1.json before any L4d network is scored.

Arms (from each run's config.json): source 'fixed' with store.paths 1,000, 10,000 or 100,000, or 'online'; report
weight room_weight 0 (folded) or 1 (forced). The online folded arm is the L4 network itself (source online, weight 0,
predictions/L4.json runs). Worlds: the four of L4d.json (contrast_corrected_c5, _c40, _c144, rooms_translation).

Measures, per network, at the final checkpoint (320,000 updates):
  over_folding  1 - raw rho at lag 4 (the L4 estimator; retention_l4.py score at the single-lag count of
                L4_amendment8; rho is missing below the count rule)
  heldout_loss  the prediction loss on the 1,000 held-out paths that train.py logs (training_log.json,
                heldout_loss at heldout_steps = 320,000); a run without that log has no Delta
  Delta         heldout_loss(forced) - heldout_loss(folded), same world, seed and store
Tests (L4d.json, verbatim in substance):
  T1  over_folding ~ 1 + log10(store) + (1 + log10(store) | seed) per world, folded arm, stores 1k-100k:
      pass when the slope is below 0, its 95% Wald interval is below 0 and the per-seed OLS slope is below 0 in at
      least 4 of 5 seeds; the online arm is reported next to it
  T2  Delta at the 1,000-path store: pass when its mean is above 0, its 95% t interval over seeds (n - 1 df) is
      above 0 and Delta is above 0 in at least 4 of 5 seeds
  T3  Delta ~ 1 + log10(store) + (1 | seed): pass when the slope is below 0 with its 95% Wald interval below 0
  claim    T1, T2 and T3 hold in rooms_translation and in at least 2 of the 3 contrast worlds, T1 under every
           lag definition that is defined for the target (see LAGS)
  failure  a world fails the trade-off account when at no store size the 95% t interval of Delta lies above 0
T1's random-slope model falls back to a random intercept when it does not converge or its slope variance is at
most 1e-10 (L4's A1 rule; L4d_amendment1); a model that still fails, or a test with fewer than 2 seeds, is
'not computable'.
LAGS: the L4 target of these worlds is derived_m4, whose primary lag is undefined (L4_amendments 5 and 6); T1 runs
on its secondary lag alone, and the claim's 'both lag definitions' clause is read as 'every defined lag'
(L4d_amendment1 states this reading).

    python project7_retention/analysis/l4d_analysis.py stage   --seeds 20-24|cohortA --mirror-root <dir> --out <dir>
    python project7_retention/analysis/l4d_analysis.py score   --root <dir> --count-table <csv> --cache-root <dir>
    python project7_retention/analysis/l4d_heldout_posthoc.py online --root <dir> --out <dir>/posthoc_online.json
    python project7_retention/analysis/l4d_analysis.py analyze --root <dir> --count-table <csv> --posthoc <dir>/posthoc_online.json
Peak memory: the scoring is retention_l4.py (0.8 GB measured); the analysis holds a few hundred rows.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

PRED = Path(__file__).resolve().parents[1] / 'predictions'
STORES = (1_000, 10_000, 100_000)
CONTRAST = ('contrast_corrected_c5', 'contrast_corrected_c40', 'contrast_corrected_c144')
ROOMS = 'rooms_translation'
WORLDS = CONTRAST + (ROOMS,)
N_STEPS = 320_000
MIN_POSITIVE = 4
SET = 'derived_m4'
LAGS = ('secondary',)


# ---------------------------------------------------------------- staging
def arm_of(c):
    """Arm label of a run config, or None when the run is not an L4d arm."""
    w = float(c.get('room_weight', 0) or 0)
    if c.get('source') == 'fixed':
        return f"store{int(c['store']['paths'])}_w{int(w)}"
    if c.get('source') == 'online' and w in (0.0, 1.0):
        return f'online_w{int(w)}'
    return None


def seeds_arg(s):
    """'cohortA': the contrast worlds take 26-30 (seed 25 would duplicate the A7 pilot's contrast networks), rooms
    25-29 (cohort_stage.seeds_for); a range applies to every world."""
    if s == 'cohortA':
        return 'cohortA'
    lo, hi = (int(x) for x in s.split('-'))
    return tuple(range(lo, hi + 1))


def seeds_of(world, seeds):
    from project7_retention.analysis.cohort_stage import seeds_for
    return seeds_for(world, seeds)


def select(mirror_root, seeds, worlds=WORLDS):
    """{arm: [(world, seed, run_dir, config)]} for the L4d worlds and the given seeds (never runs/L4_pilot)."""
    found = {}
    for cfg in sorted(Path(mirror_root).glob('gpu_mirror_*/runs/**/seed_*/config.json')):
        if '/L4_pilot/' in str(cfg):
            continue
        c = json.loads(cfg.read_text())
        if c.get('world') not in worlds or c.get('seed') not in seeds_of(c['world'], seeds) or c.get('n_steps') != N_STEPS:
            continue
        if not list(cfg.parent.glob('ckpt_*.pt')):
            continue
        arm = arm_of(c)
        if arm is None:
            continue
        key = (arm, c['world'], int(c['seed']))
        if key in found:
            raise SystemExit(f'two runs for {key}: {found[key][2]} and {cfg.parent}')
        found[key] = (c['world'], int(c['seed']), cfg.parent, c)
    out = {}
    for (arm, _, _), v in sorted(found.items()):
        out.setdefault(arm, []).append(v)
    return out


def stage(a):
    out = Path(a.out).expanduser()
    if out.exists():
        raise FileExistsError(out)
    seeds = seeds_arg(a.seeds)
    arms = select(Path(a.mirror_root).expanduser(), seeds)
    out.mkdir(parents=True)
    man = {}
    for arm, runs in arms.items():
        for w, s, run, c in runs:
            link = out / f'runs_{arm}' / c['config_hash'] / f'seed_{s:02d}'
            link.parent.mkdir(parents=True, exist_ok=True)
            link.symlink_to(run.resolve(), target_is_directory=True)
            man.setdefault(arm, []).append(dict(world=w, seed=s, source=str(run), config_hash=c['config_hash'],
                                                config_sha256=hashlib.sha256((run / 'config.json').read_bytes()).hexdigest()))
    want = [f'store{n}_w{w}' for n in STORES for w in (0, 1)] + ['online_w0', 'online_w1']
    missing = [(arm, w, s) for arm in want for w in WORLDS for s in seeds_of(w, seeds)
               if not any(m['world'] == w and m['seed'] == s for m in man.get(arm, []))]
    (out / 'manifest.json').write_text(json.dumps(dict(seeds=seeds, arms=man, missing=missing), indent=1))
    print(f'{sum(len(v) for v in man.values())} runs in {len(man)} arms; {len(missing)} (arm, world, seed) missing')


def score(a):
    """retention_l4.py drive, unchanged, once per arm folder, at the L4_amendment8 counts (final checkpoint)."""
    root = Path(a.root).expanduser()
    l4 = Path(__file__).resolve().parent / 'retention_l4.py'
    for runs in sorted(root.glob('runs_*')):
        arm = runs.name[len('runs_'):]
        cmd = [sys.executable, str(l4), 'drive', '--runs', str(runs), '--count-table', a.count_table,
               '--cache-root', a.cache_root, '--jobs', str(a.jobs), '--threads', str(a.threads), '--out', str(root / arm)]
        print(' '.join(cmd), flush=True)
        r = subprocess.run(cmd)
        if r.returncode:
            raise SystemExit(f'drive failed for {arm}: exit {r.returncode}')


# ---------------------------------------------------------------- collection
def heldout_final(run_dir):
    """Held-out prediction loss at the final checkpoint, or NaN when the run did not log it."""
    f = Path(run_dir) / 'training_log.json'
    if not f.exists():
        return np.nan
    d = json.loads(f.read_text())
    st, hl = d.get('heldout_steps') or [], d.get('heldout_loss') or []
    if not st or st[-1] != N_STEPS or len(st) != len(hl):
        return np.nan
    return float(hl[-1])


def collect(root, plan):
    """One row per (arm, world, seed): over_folding per lag and heldout_loss. root holds <arm>/n<N>/score_*.json
    (retention_l4.py drive output) and runs_<arm>/ (the staged links)."""
    root = Path(root)
    rows = []
    for arm_dir in sorted(p for p in root.iterdir() if p.is_dir() and not p.name.startswith('runs_')):
        for f in sorted(arm_dir.glob('n*/score_*.json')):
            d = json.loads(f.read_text())
            w = d['world']
            if w not in WORLDS or d['step'] != N_STEPS:
                continue
            if int(d['n_paths']) != plan.get((w, SET, 'single')):
                continue
            v = d['sets'].get(SET, {})
            rho = v.get('rho4')
            rho = np.nan if rho is None or (v.get('n4', 0) or 0) < 200 else float(rho)
            run = Path(d['checkpoint']).parent
            c = json.loads((run / 'config.json').read_text())
            rows.append(dict(arm=arm_dir.name, world=w, seed=int(d['seed']), store=(int(c['store']['paths'])
                             if c.get('source') == 'fixed' else np.nan), weight=int(float(c.get('room_weight', 0) or 0)),
                             over_folding_secondary=1 - rho, n4=v.get('n4', 0), heldout_loss=heldout_final(run),
                             n_paths=int(d['n_paths']), checkpoint=d['checkpoint']))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- tests
VAR_ZERO = 1e-10      # as L4's A1: a random-slope variance at or below this counts as 0


OPTIMIZERS = ('bfgs', 'lbfgs', 'powell', 'nm')


def _fit(d, y, re):
    """REML fits with every optimizer in OPTIMIZERS (statsmodels' default BFGS first). Returns the fit of the first
    optimizer that converges with a finite standard error of the slope (or the last fit when none converges) and a
    record of every optimizer: converged, slope, standard error, or its error. Measured on synthetic data at 15
    observations: BFGS does not converge on the random-slope model, L-BFGS does; L-BFGS hits a singular matrix on the
    random-intercept model, BFGS converges. L4d_amendment2: every optimizer's slope is reported where several
    converge."""
    import warnings
    import statsmodels.formula.api as smf
    chosen, last, err, rec = None, None, None, []
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        for opt in OPTIMIZERS:
            try:
                m = smf.mixedlm(f'{y} ~ lx', d, groups=d['seed'], re_formula=re).fit(reml=True, method=opt)
            except Exception as e:      # this optimizer fails: recorded, the next is tried
                err = e
                rec.append(dict(optimizer=opt, converged=False, error=f'{type(e).__name__}: {e}'))
                continue
            last = m
            ok = bool(m.converged and np.isfinite(float(m.bse['lx'])))
            rec.append(dict(optimizer=opt, converged=ok, slope=float(m.params['lx']), se=float(m.bse['lx'])))
            if ok and chosen is None:
                chosen = (m, opt)
    if chosen is None and last is None:
        raise err
    m, used = chosen if chosen is not None else (last, None)
    m.optimizer_record, m.optimizer_used = rec, used
    return m


def _mixed(df, y, random_slope):
    """Wald estimate of the lx slope. Random slope (T1): when that fit does not converge or its slope variance is
    at most VAR_ZERO, the random-intercept model is used instead and model_used says so (the A1 fallback of
    L4.json, adopted for T1 by L4d_amendment1). A fit that still fails is 'not computable'."""
    d = df.dropna(subset=[y]).assign(lx=lambda z: np.log10(z['store']))
    if d['seed'].nunique() < 2 or d['lx'].nunique() < 2:
        return dict(status='not computable', reason=f'{d["seed"].nunique()} seeds, {d["lx"].nunique()} store levels')
    use, fallback, m, fits = 'random intercept', False, None, {}
    try:
        if random_slope:
            m = _fit(d, y, '~lx')
            fits['random slope'] = getattr(m, 'optimizer_record', None)
            var = float(np.asarray(m.cov_re)[1, 1]) if np.asarray(m.cov_re).shape == (2, 2) else np.nan
            if m.converged and np.isfinite(float(m.bse['lx'])) and var > VAR_ZERO:
                use = 'random slope'
            else:
                fallback, m = True, None
        if m is None:
            m = _fit(d, y, '~1')
            fits['random intercept'] = getattr(m, 'optimizer_record', None)
    except Exception as err:            # a fit that cannot run is a result
        return dict(status='not computable', reason=f'{type(err).__name__}: {err}')
    b, se = float(m.params['lx']), float(m.bse['lx'])
    if not m.converged or not np.isfinite(se):
        return dict(status='not computable', reason=f'{use} model did not converge', slope=b, model_used=use,
                    optimizers=fits)
    return dict(status='computed', slope=b, se=se, lo=b - 1.959964 * se, hi=b + 1.959964 * se, n=len(d),
                n_seeds=int(d['seed'].nunique()), model_used=use, fallback=fallback,
                optimizer_used=getattr(m, 'optimizer_used', None), optimizers=fits)


def t1(df, y):
    """T1 on the folded arm (weight 0) at stores 1k-100k, one world."""
    d = df[(df.weight == 0) & df.store.isin(STORES)]
    r = _mixed(d, y, True)
    per = {}
    for s, g in d.dropna(subset=[y]).groupby('seed'):
        per[int(s)] = float(np.polyfit(np.log10(g['store']), g[y], 1)[0]) if g['store'].nunique() > 1 else np.nan
    n_neg = int(sum(v < 0 for v in per.values() if np.isfinite(v)))
    ok = r['status'] == 'computed' and r['slope'] < 0 and r['hi'] < 0 and n_neg >= MIN_POSITIVE
    return r | dict(per_seed_slopes=per, n_negative=n_neg, passed=bool(ok))


def deltas(df, posthoc=None):
    """Delta = heldout_loss(forced) - heldout_loss(folded) per world, seed and store. Store arms: the logged
    held-out losses (registered). Online pair (L4d_amendment2): the post hoc means of both arms from `posthoc`
    (l4d_heldout_posthoc.py online), never a logged value; without it, no online Delta."""
    key = ['world', 'seed', 'store_key']
    df = df.copy()
    online = df['store'].isna()
    df.loc[online, 'heldout_loss'] = np.nan
    if posthoc is not None:
        pm = {(r['world'], int(r['seed']), r['arm']): r['mean'] for r in posthoc['rows']}
        df.loc[online, 'heldout_loss'] = [pm.get((r.world, int(r.seed), f'online_w{int(r.weight)}'), np.nan)
                                          for r in df[online].itertuples()]
    d = df.assign(store_key=df['store'].fillna(-1))
    f, u = d[d.weight == 1].set_index(key)['heldout_loss'], d[d.weight == 0].set_index(key)['heldout_loss']
    j = pd.concat([f.rename('forced'), u.rename('folded')], axis=1).dropna()
    out = j.assign(delta=j['forced'] - j['folded']).reset_index()
    out['store'] = out['store_key'].where(out['store_key'] > 0, np.nan)
    return out.drop(columns='store_key')


def t_interval(x):
    from scipy.stats import t as tdist
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if len(x) < 2:
        return np.nan, np.nan, np.nan, len(x)
    m, se = x.mean(), x.std(ddof=1) / np.sqrt(len(x))
    q = tdist.ppf(0.975, len(x) - 1)
    return float(m), float(m - q * se), float(m + q * se), len(x)


def t2(dl):
    x = dl[dl.store == 1000]['delta']
    m, lo, hi, n = t_interval(x)
    n_pos = int((x > 0).sum())
    if n < 2:
        return dict(status='not computable', reason=f'{n} seeds with Delta at the 1,000 store', passed=False)
    return dict(status='computed', mean=m, lo=lo, hi=hi, n=n, n_positive=n_pos,
                passed=bool(m > 0 and lo > 0 and n_pos >= MIN_POSITIVE))


def t3(dl):
    r = _mixed(dl[dl.store.isin(STORES)], 'delta', False)
    return r | dict(passed=bool(r['status'] == 'computed' and r['slope'] < 0 and r['hi'] < 0))


def failure(dl):
    """The trade-off account fails for a world when at no store size the 95% t interval of Delta is above 0."""
    per = {}
    for s in STORES:
        m, lo, hi, n = t_interval(dl[dl.store == s]['delta'])
        per[s] = dict(mean=m, lo=lo, hi=hi, n=n, above_zero=bool(np.isfinite(lo) and lo > 0))
    computable = any(v['n'] >= 2 for v in per.values())
    return dict(per_store=per, fails=bool(computable and not any(v['above_zero'] for v in per.values())),
                computable=computable)


def evaluate(df, posthoc=None):
    """All tests per world, the claim, the failure rule and the online reports (online Delta from `posthoc`)."""
    rep = dict(worlds={})
    for w in WORLDS:
        dw = df[df.world == w]
        dl = deltas(dw, posthoc) if len(dw) else pd.DataFrame(columns=['world', 'seed', 'store', 'delta'])
        r = dict(T1={lag: t1(dw, f'over_folding_{lag}') for lag in LAGS} if len(dw) else
                 {lag: dict(status='not computable', reason='no rows', passed=False) for lag in LAGS},
                 T2=t2(dl), T3=t3(dl) if len(dl) else dict(status='not computable', reason='no Delta', passed=False),
                 failure=failure(dl),
                 online=dict(over_folding={f'w{wt}': dw[(dw.weight == wt) & dw.store.isna()][[f'over_folding_{LAGS[0]}', 'seed']]
                                           .to_dict('records') for wt in (0, 1)},
                             delta=dl[dl.store.isna()][['seed', 'delta']].to_dict('records'),
                             delta_source='post hoc CPU means over seeds 1-10, both arms (L4d_amendment2)' if posthoc
                             else 'not computed: no post hoc file'),
                 calibration=[{k: r[k] for k in ('seed', 'logged', 'heldout_stream_loss', 'mean', 'sd', 'logged_minus_mean')}
                              for r in (posthoc or {}).get('rows', []) if r['world'] == w and r['arm'] == 'online_w1'])
        r['all_pass'] = bool(all(v['passed'] for v in r['T1'].values()) and r['T2']['passed'] and r['T3']['passed'])
        rep['worlds'][w] = r
    n_contrast = sum(rep['worlds'][w]['all_pass'] for w in CONTRAST)
    rep['claim'] = dict(rooms_translation=rep['worlds'][ROOMS]['all_pass'], contrast_worlds_passing=n_contrast,
                        supported=bool(rep['worlds'][ROOMS]['all_pass'] and n_contrast >= 2),
                        lags_tested=list(LAGS),
                        lag_reading='derived_m4 has no primary lag (L4_amendments 5 and 6); T1 runs on every defined lag')
    return rep


def analyze(a):
    from project7_retention.analysis import retention_l4 as L
    root = Path(a.root).expanduser()
    plan = L.count_plan(a.count_table)
    df = collect(root, plan)
    ph = json.loads(Path(a.posthoc).read_text()) if a.posthoc else None
    rep = evaluate(df, ph) | dict(posthoc=None if not a.posthoc else dict(file=a.posthoc, sha256=L._sha(Path(a.posthoc))),n_rows=len(df), count_table=dict(file=a.count_table, sha256=L._sha(Path(a.count_table))),
                              script_sha256=L._sha(Path(__file__)), registration='predictions/L4d.json, L4d_amendment1.json')
    df.to_csv(root / 'l4d_rows.csv', index=False)
    f = root / 'l4d_analysis.json'
    if f.exists():
        raise FileExistsError(f)
    f.write_text(json.dumps(rep, indent=1, default=float))
    print(json.dumps(dict(claim=rep['claim'], n_rows=rep['n_rows']), default=float))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('stage_name', choices=('stage', 'score', 'analyze'))
    ap.add_argument('--seeds', default='20-24')
    ap.add_argument('--mirror-root')
    ap.add_argument('--out')
    ap.add_argument('--root')
    ap.add_argument('--count-table')
    ap.add_argument('--cache-root')
    ap.add_argument('--posthoc', default=None, help='analyze: posthoc_online.json (l4d_heldout_posthoc.py online)')
    ap.add_argument('--jobs', type=int, default=2)
    ap.add_argument('--threads', type=int, default=4)
    a = ap.parse_args(argv)
    dict(stage=stage, score=score, analyze=analyze)[a.stage_name](a)


if __name__ == '__main__':
    main()
