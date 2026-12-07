#!/usr/bin/env python3
"""Aggregates of P2 (p2), P3 (p3) and the clock references (clocks): per-cell tables with Student-t intervals over networks.
usage: aggregate23.py p2|p3|clocks   Outputs are written once."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from project7_retention.analysis.symmetry_followup import common as C  # noqa: E402

import json  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

MS = (1, 2, 3, 5, 10, 20)


def eff_m(acc, curve):
    """Memory length (inputs) at which the windowed observer's accuracy equals `acc`, linear in log2 m; 0 below m = 1 ('<1'),
    inf above m = 20."""
    c = np.maximum.accumulate(np.asarray(curve, float))
    if acc < c[0]:
        return 0.0
    if acc > c[-1]:
        return np.inf
    x = np.log2(MS)
    i = int(np.searchsorted(c, acc, side='left'))
    if i == 0 or c[i] == c[i - 1]:
        return float(2 ** x[i])
    return float(2 ** (x[i - 1] + (acc - c[i - 1]) / (c[i] - c[i - 1]) * (x[i] - x[i - 1])))


def p2():
    d = C.P / 'p2'
    df = pd.concat([pd.read_csv(f) for f in sorted(d.glob('nets_*.csv'))])
    f_old = C.P / 'inputs/phase_block_fresh.csv'          # copy of project5_symmetry/Report/data/phase_block_fresh.csv
    old = pd.read_csv(f_old) if f_old.exists() else None
    per, cells = [], []
    for (c, h), g in df.groupby(['cond', 'hd'], sort=False):
        inp = g[g.kind == 'input_decoder'].iloc[0]
        curve = [inp[f'obs_w{m}'] for m in MS]
        for kind in ('trained', 'step0'):
            q = g[g.kind == kind]
            gap = inp.obs_hist - inp.obs_inp
            fr = (q.phase_acc - inp.obs_inp) / gap if gap > 0.02 else q.phase_acc * np.nan
            em = [eff_m(a, curve) for a in q.phase_acc]
            amb = (q.acc_on_ambiguous - q.inp_on_ambiguous) / (q.hist_on_ambiguous - q.inp_on_ambiguous)
            for s, a, f, e, am, ac in zip(q.seed, q.phase_acc, fr, em, amb, q.acc_on_ambiguous):
                per.append(dict(cond=c, hd=h, kind=kind, seed=s, acc=a, frac=f, eff_m=e, frac_ambiguous=am, acc_ambiguous=ac))
            ci, fc = C.tci(q.phase_acc), C.tci(fr)
            cells.append(dict(cond=c, hd=h, kind=kind, n=len(q), acc=ci[0], acc_lo=ci[1], acc_hi=ci[2], acc_min=q.phase_acc.min(), acc_max=q.phase_acc.max(),
                              input_limit=inp.obs_inp, input_limit_expected=inp.exp_inp, input_linear_decoder=inp.phase_acc, history=inp.obs_hist,
                              n_above_limit=int((q.phase_acc > inp.obs_inp).sum()), frac=fc[0], frac_lo=fc[1], frac_hi=fc[2],
                              frac_min=fr.min(), frac_max=fr.max(), eff_m_median=float(np.median(em)), eff_m_min=float(np.min(em)), eff_m_max=float(np.max(em)),
                              n_test=int(q.n_test.iloc[0]), frac_input_ambiguous=q.frac_input_ambiguous.iloc[0], acc_ambiguous=q.acc_on_ambiguous.mean(),
                              inp_ambiguous=q.inp_on_ambiguous.iloc[0], hist_ambiguous=q.hist_on_ambiguous.iloc[0], acc_resolved=q.acc_on_resolved.mean(),
                              init_corr_min=q.init_corr.min(), init_corr_wrong_max=q.init_corr_wrong_max.max()) | {f'w{m}': v for m, v in zip(MS, curve)})
    per = pd.DataFrame(per); cells = pd.DataFrame(cells)
    if old is not None:
        m = per[per.kind == 'trained'].merge(old, left_on=['cond', 'hd', 'seed'], right_on=['condition', 'hd_mode', 'seed'], suffixes=('', '_old'))
        print('match with phase_block_fresh: n', len(m), 'max |diff|', float((m.acc - m.phase_acc).abs().max()), 'mean diff', float((m.acc - m.phase_acc).mean()))
        (d / 'p2_match.json').write_text(json.dumps(dict(n=len(m), max_abs=float((m.acc - m.phase_acc).abs().max()), mean=float((m.acc - m.phase_acc).mean()))))
    per.to_csv(d / 'p2_per_network.csv', index=False, mode='x'); cells.to_csv(d / 'p2_cells.csv', index=False, mode='x')
    pd.set_option('display.width', 250, 'display.max_columns', 40)
    print(cells[['cond', 'hd', 'kind', 'n', 'acc', 'acc_lo', 'acc_hi', 'input_limit', 'input_linear_decoder', 'history', 'n_above_limit', 'frac', 'frac_lo', 'frac_hi', 'eff_m_median', 'eff_m_min', 'eff_m_max']].round(3).to_string())
    print(cells[['cond', 'hd', 'kind', 'frac_input_ambiguous', 'acc_ambiguous', 'inp_ambiguous', 'hist_ambiguous', 'acc_resolved', 'init_corr_min', 'init_corr_wrong_max'] + [f'w{m}' for m in MS]].round(3).to_string())


def p2amb():
    """Windowed observers restricted to the test steps on which the current input leaves the twin ambiguous, and each network's
    decoded accuracy on the same steps placed on that curve (exploratory; frozen.json did not name it)."""
    from project7_retention.analysis.symmetry_followup import p2 as P2
    d = C.P / 'p2'
    per = pd.read_csv(d / 'p2_per_network.csv')
    rows = []
    for c in P2.CONDS:
        z = np.load(d / f'observers_{c}.npz')
        y = z['phase'][z['te']]
        for h in P2.MODES:
            amb = z[f'inp_{h}'].max(1) < 1 - 1e-6
            curve = [float(P2.realised(z[f'w{m}_{h}'], y)[amb].mean()) for m in MS]
            hist = float(P2.realised(z[f'hist_{h}'], y)[amb].mean())
            for kind in ('trained', 'step0'):
                q = per[(per.cond == c) & (per.hd == h) & (per.kind == kind)].acc_ambiguous
                m_, lo, hi, n = C.tci(q)
                em = [eff_m(a, curve) for a in q]
                rows.append(dict(cond=c, hd=h, kind=kind, n=n, n_steps=int(amb.sum()), n_test=len(amb), acc=m_, lo=lo, hi=hi, acc_min=q.min(), acc_max=q.max(), hist=hist,
                                 eff_m_median=float(np.median(em)), eff_m_min=float(np.min(em)), eff_m_max=float(np.max(em))) | {f'w{k}': v for k, v in zip(MS, curve)})
    t = pd.DataFrame(rows); t.to_csv(d / 'p2_ambiguous.csv', index=False, mode='x')
    pd.set_option('display.width', 250, 'display.max_columns', 40)
    print(t[t['hist'] > 0.6].round(3).to_string())


def ci_table(df, by, cols):
    out = []
    for key, g in df.groupby(by, sort=False):
        r = dict(zip(by, key if isinstance(key, tuple) else (key,))); r['n'] = len(g)
        for c in cols:
            m, lo, hi, _ = C.tci(g[c])
            r |= {c: m, c + '_lo': lo, c + '_hi': hi}
        out.append(r)
    return pd.DataFrame(out)


def p3():
    d = C.P / 'p3'
    pd.set_option('display.width', 250, 'display.max_columns', 60)
    s0 = pd.concat([pd.read_csv(d / f'step0_{s}.csv') for s in ('translation', 'rotation')])
    cols = ['repetition', 'room_gen', 'room_seen', 'within_r2', 'disamb_path', 'disamb_block', 'spatial_info', 'fields', 'fields_all', 'frac_place', 'mvl_median', 'frac_directional']
    t = ci_table(s0, ['set', 'step'], cols)
    t.to_csv(d / 'p3_step0_table.csv', index=False, mode='x'); print(t[['set', 'step', 'n'] + cols].round(3).to_string())
    print(t[['set', 'step'] + [c + x for c in cols[:6] for x in ('_lo', '_hi')]].round(3).to_string())
    c4 = pd.read_csv(d / 'step0_c4.csv')
    import ast
    c4['room_gen'], c4['room_seen'], c4['within_r2'] = zip(*c4.decode.map(ast.literal_eval)); c4['rep'] = c4.repetition.map(lambda x: ast.literal_eval(x)[0])
    t4 = ci_table(c4, ['step'], ['rep', 'room_gen', 'room_seen', 'within_r2', 'disamb_path'])
    t4.to_csv(d / 'p3_step0_c4_table.csv', index=False, mode='x'); print(t4.round(3).to_string())
    sil = pd.concat([pd.read_csv(f) for f in sorted((d / 'silence').glob('*.csv'))])
    cols = ['repetition', 'disamb_block', 'spatial_info', 'spatial_info_all', 'fields', 'fields_all', 'frac_place', 'mvl_median', 'mvl_shuffle_median', 'frac_directional']
    sil['disamb_path'] = sil.get('disamb_path')
    ts = ci_table(sil, ['set', 'mode', 'frac'], cols + ['disamb_path', 'within_r2'])
    ts.to_csv(d / 'p3_silence_table.csv', index=False, mode='x')
    print(ts[['set', 'mode', 'frac', 'n'] + cols[:1] + ['disamb_block', 'disamb_path', 'spatial_info_all', 'fields_all', 'frac_place', 'mvl_median', 'mvl_shuffle_median', 'frac_directional']].round(3).to_string())
    # paired changes 0 -> 1 per network
    ch = []
    for (s, m), g in sil.groupby(['set', 'mode']):
        base = sil[(sil.set == s) & (sil['mode'] == 'silence') & (sil.frac == 0)].set_index('seed')
        end = g[g.frac == 1.0].set_index('seed')
        for c in cols + ['disamb_path']:
            dif = (end[c] - base[c]).dropna()
            m_, lo, hi, n = C.tci(dif)
            ch.append(dict(set=s, mode=m, measure=c, n=n, base=base[c].mean(), end=end[c].mean(), diff=m_, lo=lo, hi=hi, n_up=int((dif > 0).sum())))
    ch = pd.DataFrame(ch); ch.to_csv(d / 'p3_change_table.csv', index=False, mode='x')
    print(ch.round(3).to_string())


def clocks():
    from project7_retention.analysis import side_retention as sr
    d = C.P / 'p1_clocks'
    rows, tabs = [], []
    for f in sorted(d.glob('*_s2?.json')):
        x = json.loads(f.read_text())
        rows.append({k: v for k, v in x.items() if not isinstance(v, list)})
        t = pd.DataFrame([r for r in x['twoclock'] if r['kind'] == 'table']); t['seed'] = x['seed']; t['code'] = x['code']
        tabs.append(t)
    # trained: the record of the same estimator (r2; the P reproduction matched it exactly on all 8 networks); the trained_s*.json
    # files of this stage are the check that this collector equals it
    rec = pd.read_csv(C.R2 / 'side_retention_per_network.csv').set_index('seed')
    chk = {x['seed']: max(abs(x['half_discriminating'] - rec.loc[x['seed'], 'half_side_discriminating_all']), abs(x['half_moved'] - rec.loc[x['seed'], 'half_side_moved_all']))
           for x in rows if x['code'] == 'trained'}
    print('trained check against the record (seed: max abs diff)', chk)
    rows = [x for x in rows if x['code'] != 'trained']; tabs = [t for t in tabs if (t['code'] != 'trained').all()]
    for s_ in rec.index:
        v = rec.loc[s_]
        rows.append(dict(code='trained', seed=int(s_), lam=None, half_discriminating=v.half_side_discriminating_all, half_room_room=v.half_celltype_room_room,
                         half_moved=v.half_side_moved_all, half_no_later_view=v.half_twoclock_no_later_view, half_later_view=v.half_twoclock_later_view))
    t = pd.read_csv(C.R2 / 'side_retention_twoclock_split.csv'); t = t[t.kind == 'table'].copy(); t['code'] = 'trained'
    tabs.append(t)
    df = pd.DataFrame(rows); tb = pd.concat(tabs)
    df['lam'] = df.lam.astype(float)
    df['ratio'] = df.half_moved / df.half_discriminating
    df['nlv_minus_disc'] = df.half_no_later_view - df.half_discriminating
    df.to_csv(d / 'clocks_per_code.csv', index=False, mode='x')
    out = {}
    for code, g in df.groupby('code'):
        n = len(g)
        v = sr.clock_verdict(tb[tb.code == code], min_networks=max(1, int(np.ceil(0.75 * n))))
        out[code] = dict(n=n, verdict=v['verdict'], row_effect=v['median_row_effect'], column_effect=v['median_column_effect'],
                         **{q: dict(median=float(g[q].median()), min=float(g[q].min()), max=float(g[q].max())) for q in
                            ('half_discriminating', 'half_room_room', 'half_moved', 'half_no_later_view', 'half_later_view', 'ratio', 'nlv_minus_disc')},
                         lam=float(g.lam.iloc[0]) if g.lam.notna().any() else None)
    (d / 'clocks_summary.json').write_text(json.dumps(out, indent=1))
    for k, v in out.items():
        print(k, v['n'], v['verdict'], round(v['row_effect'], 3), round(v['column_effect'], 3), {q: [round(v[q][s], 2) for s in ('median', 'min', 'max')] for q in ('half_discriminating', 'half_moved', 'half_no_later_view', 'half_later_view', 'ratio')})


if __name__ == '__main__':
    dict(p2=p2, p2amb=p2amb, p3=p3, clocks=clocks)[sys.argv[1]]()
