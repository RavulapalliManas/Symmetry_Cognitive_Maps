#!/usr/bin/env python3
"""Aggregate the workstream M scores into per-network CSVs, arm tables and verdicts (ledger section 40).

Reads the result folders of jobs.py, the frozen file (frozen.json: rules, bars, floors) and the inventory. Computes nothing
about the networks itself: every number is read from a score_*.json (retention_l4.py score) or a latch parts_all json
(weights/latch.py network) and from the ideal (planted filter) parts file; the twin-swap ratio is ideal_ratio's rho:
rho(bin) = F_network(bin) / F_ideal(bin) on bins with F_ideal >= 0.1, read at the world's required median lag.

Writes (never overwrites) into --out/results:
  per_network.csv         one row per network and checkpoint (final, step 0), every statistic
  arm_table_<exp>.csv     mean and 95% t interval over networks per arm, final and step 0, with n counted from rows
  verdicts.json           one verdict per registered prediction clause, by the frozen rules
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from project7_retention.analysis.arms_followup import jobs as J  # noqa: E402
from project7_retention.analysis.arms_followup import stats as S  # noqa: E402


def _num(v):
    if v is None:
        return float('nan')
    if isinstance(v, str):
        return float('inf') if v in ('inf', 'Infinity') else float('nan')
    return float(v)


def half_life_of(s):
    """The score file writes both NaN (first scored bin already below 0.5) and inf (never below 0.5) as null. The curve tells them
    apart, as retention_l4 defines them: NaN when the first scored bin is below 0.5, inf when no scored bin is."""
    h = s.get('half_life')
    if h is not None:
        return _num(h)
    rho = [c['rho_net_logit'] for c in s.get('curve', []) if c.get('rho_net_logit') is not None]
    if not rho:
        return float('nan')
    return float('nan') if rho[0] < 0.5 else (float('inf') if min(rho) >= 0.5 else float('nan'))


def read_score(folder: Path):
    fs = sorted(folder.glob('score_*.json'))
    if not fs:
        return None
    d = json.loads(fs[0].read_text())
    out = {}
    for k, s in d['sets'].items():
        out[f'rho4__{k}'] = _num(s.get('rho4'))
        out[f'hl__{k}'] = half_life_of(s)
        out[f'n4__{k}'] = s.get('n4')
        out[f'scorable__{k}'] = s.get('scorable')
    out['score_file'] = str(fs[0])
    out['score_peak_rss_mb'] = d.get('peak_rss_mb')
    return out


def ideal_rho(part_file: Path, ideal_file: Path, oracle_json: Path):
    """rho at the required median and p90 lag, and L_half, with the code of weights/ideal_ratio.py."""
    from project7_retention.analysis.weights import ideal_ratio as ir
    from project7_retention.analysis.weights import latch as lt
    net, ideal = json.loads(part_file.read_text()), json.loads(ideal_file.read_text())
    rq = json.loads(oracle_json.read_text())['required_lag']
    rc, _ = ir.rho_curve(net['F_curve'], ideal['F_curve'])
    return dict(ts_rho_med=lt.f_at(rc, rq['median']) if rc else float('nan'),
                ts_rho_p90=lt.f_at(rc, rq['p90']) if rc else float('nan'),
                ts_Lhalf=ir.l_half(rc) if rc else float('nan'), ts_req_median=rq['median'], ts_req_p90=rq['p90'],
                ts_F_first=net['F_first'], ts_bins=len(rc), part_file=str(part_file))


def ideal_paths(tag: str, out: Path):
    if tag == 'rooms_translation':
        base = Path.home() / 'symm/results/project7/weights_20261121/latch'
        return base / 'ideal/parts_all' / f'{tag}_s9000_cTinf.json', base / 'table' / f'oracle_all_{tag}.json'
    return (out / 'latch_world/ideal/parts_all' / f'{tag}_s9000_cTinf.json', out / 'latch_world' / f'oracle_all_{tag}.json')


def collect(rows, out: Path):
    recs = []
    for r in rows:
        tag = J.world_tag(r)
        if tag is None:
            continue
        rec = {k: r[k] for k in ('experiment', 'arm', 'world', 'hidden', 'seed', 'loss_weight', 'mean_reach', 'path_len', 'tbptt',
                                 'policy', 'config_hash')}
        rec['tag'] = tag
        for which, pre in (('ckpt_final', ''), ('ckpt_0', 's0_')):
            sc = read_score(J.run_dirs(r, which, out, 'score') if which == 'ckpt_0' else J.run_dirs(r, which, out, 'score'))
            for k, v in (sc or {}).items():
                rec[pre + k] = v
            rec[pre + 'scored'] = sc is not None
            if tag in J.LATCH_WORLDS:
                d = J.run_dirs(r, which, out, 'latch')
                pf = d / 'parts_all' / f'{tag}_s{r["seed"]}_c{J.ck_step(r, which)}.json'
                idf, orj = ideal_paths(tag, out)
                if pf.exists() and idf.exists():
                    for k, v in ideal_rho(pf, idf, orj).items():
                        rec[pre + k] = v
                rec[pre + 'latched'] = pf.exists()
        recs.append(rec)
    return recs


def write_csv(path: Path, recs):
    keys = []
    for r in recs:
        keys += [k for k in r if k not in keys]
    with open(path, 'x', newline='') as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(recs)


def by(recs, **kw):
    return [r for r in recs if all(r.get(k) == v for k, v in kw.items())]


def seed_map(recs, col):
    return {r['seed']: r[col] for r in recs if col in r and r[col] is not None and not (isinstance(r[col], float) and math.isnan(r[col]))}


def arm_table(recs, cols, group=('experiment', 'tag', 'hidden', 'arm')):
    out, keys = [], sorted({tuple(r[g] for g in group) for r in recs}, key=str)
    for k in keys:
        sub = [r for r in recs if tuple(r[g] for g in group) == k]
        row = dict(zip(group, k), n_networks=len(sub))
        for c in cols:
            for pre in ('', 's0_'):
                v = [r.get(pre + c) for r in sub]
                v = [S.half_life_value(x) if c.startswith(('hl__', 'ts_Lhalf')) else x for x in v]
                ti = S.t_interval([x for x in v if x is not None])
                row |= {f'{pre}{c}_mean': ti['mean'], f'{pre}{c}_lo': ti['lo'], f'{pre}{c}_hi': ti['hi'], f'{pre}{c}_n': ti['n']}
        out.append(row)
    return out


# ------------------------------------------------------------------ verdicts by the frozen rules
def values_by_arm(recs, arms, col, value=lambda x: x, **sel):
    return {a: {r['seed']: value(r[col]) for r in recs if r['arm'] == a and all(r.get(k) == v for k, v in sel.items())
                and col in r and r[col] is not None} for a in arms}


def _is_hl(col):
    return col.startswith(('hl__', 'ts_Lhalf'))


def trend_clause(recs, arms, col, rules, **sel):
    val = S.half_life_value if _is_hl(col) else (lambda x: x)
    v = values_by_arm(recs, arms, col, val, **sel)
    v = {a: {s: x for s, x in m.items() if np.isfinite(x)} for a, m in v.items()}
    if any(len(m) == 0 for m in v.values()):
        return dict(col=col, verdict='not defined', reason='no finite value in an arm', n_per_arm={a: len(m) for a, m in v.items()})
    tr = S.trend(v, arms)
    min_eff = rules['min_effect_halflife_ratio_log'] if _is_hl(col) else rules['min_effect_rho4']
    if _is_hl(col):
        # effect of a half-life: last arm over first arm on the log scale, capped values at 1e6 are a censored half-life
        eff = S.paired_difference({s: math.log(max(x, 1e-9) + 1.0) for s, x in v[arms[-1]].items()},
                                  {s: math.log(max(x, 1e-9) + 1.0) for s, x in v[arms[0]].items()})
        tr['last_minus_first'] = eff
    verdict = S.trend_verdict(tr, min_eff)
    return dict(col=col, verdict=verdict, tau=tr['tau'], tau_per_seed=tr['tau_per_seed'], last_minus_first=tr['last_minus_first'],
                n_per_arm={a: len(m) for a, m in v.items()})


def floor_clause(recs, arms, cols, floor, **sel):
    """True when every arm mean of every column in cols lies below the world's floor."""
    ms = []
    for c in cols:
        for a in arms:
            x = [r[c] for r in recs if r['arm'] == a and c in r and np.isfinite(_num(r[c])) and all(r.get(k) == v for k, v in sel.items())]
            ms.append(float(np.mean(x)) if x else float('nan'))
    return dict(means=ms, floor=floor, at_floor=bool(ms) and all((not np.isfinite(m)) or m < floor for m in ms))


def combine(clauses):
    vs = [c['verdict'] for c in clauses if c['verdict'] != 'not defined']
    if not vs:
        return 'not testable'
    return 'confirmed' if all(v == 'confirmed' for v in vs) else 'failed'


def verdict_M1(recs, tag, rules, floors):
    pool = {'rooms_translation': ('M7', 'h500_report_w0'), 'l4_cue_lag_refractory_L8': ('M3', 'aux_w0'),
            'l4_cue_lag_refractory_L32': ('M3', 'aux_w0')}[tag]
    m1 = by(recs, experiment='M1', tag=tag)
    full200 = [dict(r, arm='path200_windowfull') for r in by(recs, experiment=pool[0], tag=tag, arm=pool[1]) if r['hidden'] == 500]
    allr = m1 + full200
    order = ['path200_window50', 'path200_window100', 'path200_windowfull', 'path400_windowfull', 'path800_windowfull']
    sets = rules['sets'][tag]
    cols = [f'rho4__{s}' for s in sets] + [f'hl__{s}' for s in sets]
    fl = floor_clause(allr, order, [f'rho4__{s}' for s in sets], floors[tag]) if tag in floors else None
    if fl and fl['at_floor']:
        return dict(verdict='not testable (instrument floor)', floor=fl)
    cl = [trend_clause(allr, order, c, rules) for c in cols]
    return dict(verdict=combine(cl), clauses=cl, floor=fl, arms_in_order=order)


def verdict_M3(recs, tag, rules, floors):
    order = ['aux_w0', 'aux_w0.01', 'aux_w0.1', 'aux_w1']
    sets = rules['sets'][tag]
    sub = by(recs, experiment='M3', tag=tag)
    fl = floor_clause(sub, order, [f'rho4__{s}' for s in sets], floors[tag]) if tag in floors else None
    if fl and fl['at_floor']:
        return dict(verdict='not testable (instrument floor)', floor=fl)
    cl = [trend_clause(sub, order, c, rules) for c in [f'rho4__{s}' for s in sets] + [f'hl__{s}' for s in sets]]
    return dict(verdict=combine(cl), clauses=cl, floor=fl, arms_in_order=order)


def verdict_M7(recs, tag, rules):
    out = {}
    for h in (250, 500, 1000):
        sub = by(recs, experiment='M7', tag=tag, hidden=h)
        col, s0 = 'rho4__derived_m4', 's0_rho4__derived_m4'
        w1 = {r['seed']: r[col] for r in sub if r['arm'].endswith('report_w1') and np.isfinite(_num(r.get(col)))}
        w0 = {r['seed']: r[col] for r in sub if r['arm'].endswith('report_w0') and np.isfinite(_num(r.get(col)))}
        z0 = {r['seed']: r[s0] for r in sub if r['arm'].endswith('report_w0') and np.isfinite(_num(r.get(s0)))}
        gap = S.paired_difference(w1, w0)
        fold = S.paired_difference(w0, z0)
        keeps = gap['n'] >= 2 and gap['lo'] > 0 and gap['mean'] >= rules['min_effect_rho4']
        folds = fold['n'] >= 2 and fold['mean'] < rules['min_effect_rho4']
        out[h] = dict(gap_report_minus_prediction_only=gap, prediction_only_minus_step0=fold, report_keeps=bool(keeps),
                      prediction_only_folds=bool(folds), defined=gap['n'] >= 2 and fold['n'] >= 2)
    defined = [v for v in out.values() if v['defined']]
    if not defined:
        return dict(verdict='not testable', sizes=out)
    holds = [v['report_keeps'] and v['prediction_only_folds'] for v in defined]
    if not all(holds):
        verdict = 'failed'                                   # a defined size breaks the claim for every size
    else:
        verdict = 'confirmed' if len(defined) == 3 else 'incomplete (sizes defined: %d of 3)' % len(defined)
    return dict(verdict=verdict, sizes=out)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--inventory', required=True)
    ap.add_argument('--frozen', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--tag', default='final', help='suffix of the output file names (never overwritten)')
    a = ap.parse_args(argv)
    out = Path(a.out)
    frozen = json.loads(Path(a.frozen).read_text())
    rules, floors = frozen['rules'], frozen['floors_rho4']
    rows = json.loads(Path(a.inventory).read_text())['rows']
    recs = collect(rows, out)
    res = out / 'results'
    res.mkdir(exist_ok=True)
    write_csv(res / f'per_network_{a.tag}.csv', recs)
    metric_cols = sorted({k for r in recs for k in r if k.startswith(('rho4__', 'hl__', 'ts_rho_', 'ts_Lhalf'))})
    for exp in ('M1', 'M3', 'M7', 'N2', 'N2b', 'N2c'):
        tab = arm_table(by(recs, experiment=exp), metric_cols)
        if tab:
            write_csv(res / f'arm_table_{exp}_{a.tag}.csv', tab)
    v = dict(frozen_sha256=frozen['_self_sha256_of_rules'], n_networks=len(recs), verdicts={})
    for tag in ('rooms_translation', 'l4_cue_lag_refractory_L8', 'l4_cue_lag_refractory_L32'):
        if by(recs, experiment='M1', tag=tag):
            v['verdicts'][f'M1:{tag}'] = verdict_M1(recs, tag, rules, floors)
    for tag in ('l4_cue_lag_refractory_L8', 'l4_cue_lag_refractory_L32'):
        v['verdicts'][f'M3:{tag}'] = verdict_M3(recs, tag, rules, floors)
    for tag in ('rooms_translation', 'contrast_corrected_c5', 'contrast_corrected_c40', 'contrast_corrected_c144'):
        v['verdicts'][f'M7:{tag}'] = verdict_M7(recs, tag, rules)
    with open(res / f'verdicts_{a.tag}.json', 'x') as f:
        json.dump(v, f, indent=1, default=lambda o: None if o is None else str(o))
    print(json.dumps({k: x['verdict'] for k, x in v['verdicts'].items()}, indent=1))


if __name__ == '__main__':
    main()
