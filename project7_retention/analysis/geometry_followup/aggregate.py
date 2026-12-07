#!/usr/bin/env python3
"""Aggregate the per-network files of the geometry follow-up into tables and one summary.json (frozen rules in
G/frozen.json). Reads DIR/{parts,old230,rows,pv,models}; writes DIR/OUT/ once ('x').
Written after the scoring run started; it applies the formulas of frozen.json and chooses nothing new."""
from __future__ import annotations

import argparse
import csv
import glob
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))

from project7_retention.analysis.geometry_followup import measures as ms          # noqa: E402

A = 'r2_alpha100'
Y2_KIND = {('Y2_mirror_const', 'mirror'): 'equivariant', ('Y2_rectangle_const', 'mirror'): 'equivariant',
           ('Y2_arena_s2_const', 'half_turn'): 'invariant', ('Y2_rectangle_const', 'half_turn'): 'invariant'}


def load(dirpath):
    return [json.loads(Path(p).read_text()) for p in sorted(glob.glob(str(dirpath / '*.json')))]


def write_csv(path: Path, rows: list):
    keys = sorted({k for r in rows for k in r})
    with path.open('x', newline='') as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def by(rows, key):
    d = defaultdict(list)
    for r in rows:
        d[r[key] if isinstance(key, str) else key(r)].append(r)
    return d


def paired(rows, field_fn):
    """{(exp, tag, seed): (trained value, step-0 value)} for networks with both and a finite value of each."""
    t = {(r['exp'], r['tag'], r['seed']): field_fn(r) for r in rows if r['step'] == 'final' and 'error' not in r}
    z = {(r['exp'], r['tag'], r['seed']): field_fn(r) for r in rows if r['step'] == '0' and 'error' not in r}
    return {k: (t[k], z[k]) for k in t if k in z and np.isfinite(t[k]) and np.isfinite(z[k])}


def dedupe(rows):
    """Networks trained twice under two prediction files (same world hash, training length, seed, policy) and equal
    to 1e-9 in their G7 values are kept once (first by experiment name)."""
    seen, out, dropped = {}, [], []
    for r in sorted(rows, key=lambda r: (r['exp'], r['tag'], r['seed'])):
        k = (r['spec_hash'], r.get('n_steps') if r['step'] != '0' else None, r['seed'], r.get('policy'), r['step'])   # step 0 = initial weights, whatever the training length
        sig = (round(r['g7'][A], 9), round(r['partial']['pred_agg5|controls'], 9))
        if k in seen and seen[k] == sig:
            dropped.append(r['id'])
            continue
        seen[k] = sig
        out.append(r)
    return out, dropped


# ------------------------------------------------------------------ G7
def g7_summary(parts, old, out: Path):
    ok = [r for r in parts if 'error' not in r and 'g7' in r]
    err = [dict(id=r['id'], error=r['error']) for r in parts if 'error' in r]
    tr, dropped = dedupe([r for r in ok if r['step'] == 'final'])
    z0, dropped0 = dedupe([r for r in ok if r['step'] == '0'])

    def rec(r, src):
        return dict(id=r['id'], src=src, exp=r.get('exp', r.get('source')), cluster=r.get('tag', r.get('condition')),
                    family=r['family'], seed=r['seed'], r2=r['g7'][A], r2_shuffled=r['g7']['r2_shuffled_alpha100'],
                    r2_a10=r['g7']['r2_alpha10'], r2_a1000=r['g7']['r2_alpha1000'],
                    partial=r['partial']['pred_agg5|controls'], partial_visual=r['partial'].get('visual|pred_k5,others'),
                    n_states=r['g7']['n_states'])
    T = [rec(r, 'project7') for r in tr] + [rec(r, 'old230') for r in old]
    Z = [rec(r, 'project7_step0') for r in z0]
    write_csv(out / 'g7_networks_trained.csv', T)
    write_csv(out / 'g7_networks_step0.csv', Z)

    def corr(rows, y='r2'):
        x = [r['partial'] for r in rows]
        v = [r[y] for r in rows]
        return ms.cluster_bootstrap_spearman(v, x, [r['cluster'] for r in rows], 2000, 0)

    res = dict(n_trained=len(T), n_trained_project7=len(tr), n_old230=len(old), n_step0=len(Z), n_errors=len(err),
               errors=err[:20], deduplicated_trained=dropped, deduplicated_step0=dropped0)
    res['registered_trained'] = corr(T)
    res['registered_trained_project7_only'] = corr([r for r in T if r['src'] == 'project7'])
    res['step0'] = corr(Z)
    res['shuffled_readout_trained'] = corr(T, 'r2_shuffled')
    res['sensitivity_alpha10'] = corr(T, 'r2_a10')
    res['sensitivity_alpha1000'] = corr(T, 'r2_a1000')
    fam = {}
    for f, rs in sorted(by(T, 'family').items()):
        row = dict(n=len(rs), n_clusters=len({r['cluster'] for r in rs}), rho=ms.spearman([r['r2'] for r in rs], [r['partial'] for r in rs]),
                   rho_shuffled=ms.spearman([r['r2_shuffled'] for r in rs], [r['partial'] for r in rs]),
                   mean_r2=float(np.mean([r['r2'] for r in rs])), mean_partial=float(np.mean([r['partial'] for r in rs])))
        zs = [r for r in Z if r['family'] == f]
        if len(zs) >= 3:
            row['rho_step0'] = ms.spearman([r['r2'] for r in zs], [r['partial'] for r in zs])
            row['n_step0'] = len(zs)
        fam[f] = row
    res['within_family'] = fam
    big = {f: v for f, v in fam.items() if v['n'] >= 15}
    res['families_n_ge_15'] = len(big)
    res['families_positive'] = sum(1 for v in big.values() if v['rho'] > 0)
    rt = res['registered_trained']
    A_ = rt['rho'] > 0 and rt['lo'] > 0
    B_ = len(big) > 0 and res['families_positive'] >= 2 / 3 * len(big)
    sh = res['shuffled_readout_trained']
    C_ = (sh['lo'] <= 0 <= sh['hi']) or sh['hi'] < rt['lo']
    D_ = res['step0']['rho'] < rt['rho']
    res['bars'] = dict(A_trained_rho_positive_interval_excludes_0=bool(A_), B_two_thirds_of_families_positive=bool(B_),
                       C_shuffled_interval_includes_0_or_below=bool(C_), D_step0_rho_below_trained=bool(D_),
                       survives=bool(A_ and B_ and C_ and D_))
    pr = paired([r for r in ok], lambda r: r['g7'][A])
    pp = paired([r for r in ok], lambda r: r['partial']['pred_agg5|controls'])
    res['trained_minus_step0_r2'] = ms.t_ci([a - b for a, b in pr.values()])
    d_r2 = np.array([a - b for a, b in pr.values()])
    res['trained_minus_step0_r2_median'] = float(np.median(d_r2))
    res['frac_networks_r2_higher_trained'] = float(np.mean(d_r2 > 0))
    res['n_step0_r2_below_minus1'] = int(sum(1 for _, b in pr.values() if b < -1))
    res['median_r2_trained'] = float(np.median([a for a, _ in pr.values()]))
    res['median_r2_step0'] = float(np.median([b for _, b in pr.values()]))
    res['n_trained_r2_below_0'] = int(sum(1 for r in T if r['r2'] < 0))
    res['trained_minus_step0_partial'] = ms.t_ci([a - b for a, b in pp.values()])
    res['mean_r2_trained'] = ms.t_ci([a for a, _ in pr.values()])
    res['mean_r2_step0'] = ms.t_ci([b for _, b in pr.values()])
    res['mean_partial_trained'] = ms.t_ci([a for a, _ in pp.values()])
    res['mean_partial_step0'] = ms.t_ci([b for _, b in pp.values()])
    # paired change per world condition
    cond = []
    for (e, t), ks in sorted(by(list(pr), lambda k: (k[0], k[1])).items()):
        cond.append(dict(exp=e, tag=t, n=len(ks), r2_trained=float(np.mean([pr[k][0] for k in ks])), r2_step0=float(np.mean([pr[k][1] for k in ks])),
                         partial_trained=float(np.mean([pp[k][0] for k in ks if k in pp])), partial_step0=float(np.mean([pp[k][1] for k in ks if k in pp]))))
    write_csv(out / 'g7_conditions.csv', cond)
    return res


# ------------------------------------------------------------------ G4
def g4_summary(parts, models: Path, out: Path):
    auto = {r['tag']: r for r in json.loads((models / 'g4_autocorr.json').read_text())}
    ok = [r for r in parts if r.get('exp') == 'G4' and 'error' not in r]
    rows = []
    for r in ok:
        a = auto[r['tag']]
        sh = a['same_heading']
        length = sh['length_cells'] if sh['crossed'] else float(sh['max_bin_with_pairs'])
        rows.append(dict(id=r['id'], tag=r['tag'], seed=r['seed'], step=r['step'], family=r['family'], N=r['N'], side=a['side'],
                         timescaled=r['tag'].endswith('timescaled'), area=r['fields']['median_field_area'], n_tuned=r['fields']['n_tuned'],
                         length_cells=length, crossed=sh['crossed'], length_steps=a['any_heading']['length_steps']))
    write_csv(out / 'g4_networks.csv', rows)
    res = dict(n_networks=len(rows), worlds={t: dict(length_cells=a['same_heading']['length_cells'], crossed=a['same_heading']['crossed'],
                                                     max_bin=a['same_heading']['max_bin_with_pairs'], length_steps_any_heading=a['any_heading']['length_steps'],
                                                     side=a['side'], N=a['N']) for t, a in sorted(auto.items())})
    for step in ('final', '0'):
        fixed = [r for r in rows if r['step'] == step and not r['timescaled']]
        sc = [r for r in rows if r['step'] == step and r['timescaled']]
        key = 'trained' if step == 'final' else 'step0'
        d = {}
        d['n_fixed'] = len(fixed)
        d['rho_networks_fixed'] = ms.spearman([r['area'] for r in fixed], [r['length_cells'] for r in fixed])
        wm = {t: (float(np.mean([r['area'] for r in rs])), rs[0]['length_cells'], rs[0]['side'], rs[0]['N'], rs[0]['family']) for t, rs in by(fixed, 'tag').items()}
        tags = sorted(wm)
        d['world_means'] = {t: dict(area=wm[t][0], length=wm[t][1], side=wm[t][2], N=wm[t][3], family=wm[t][4]) for t in tags}
        if len(tags) >= 3:
            d['world_level_length'] = ms.exact_permutation_p([wm[t][0] for t in tags], [wm[t][1] for t in tags]) if len(tags) <= 8 else None
            d['world_level_side'] = ms.exact_permutation_p([wm[t][0] for t in tags], [wm[t][2] for t in tags]) if len(tags) <= 8 else None
            d['world_level_cells'] = ms.exact_permutation_p([wm[t][0] for t in tags], [wm[t][3] for t in tags]) if len(tags) <= 8 else None
            d['rho_length_vs_side_worlds'] = ms.spearman([wm[t][1] for t in tags], [wm[t][2] for t in tags])
            d['cannot_distinguish_length_and_side'] = bool(d['rho_length_vs_side_worlds'] >= 0.9)
            d['within_family'] = {f: ms.spearman([wm[t][0] for t in tags if wm[t][4] == f], [wm[t][1] for t in tags if wm[t][4] == f])
                                  for f in sorted({wm[t][4] for t in tags})}
        scw = {t: (float(np.mean([r['area'] for r in rs])), rs[0]['length_cells']) for t, rs in by(sc, 'tag').items()}
        d['timescaled_world_means'] = {t: dict(area=v[0], length=v[1]) for t, v in sorted(scw.items())}
        d['timescaled_n'] = len(sc)
        res[key] = d
    pr = paired(parts, lambda r: r['fields']['median_field_area'] if 'fields' in r else float('nan'))
    res['trained_minus_step0_area'] = {t: ms.t_ci([a - b for k, (a, b) in pr.items() if k[1] == t and k[0] == 'G4']) for t in sorted(auto)}
    wl, w0 = res['trained'].get('world_level_length'), res['step0'].get('world_level_length')
    if wl and w0:
        fam = res['trained']['within_family']
        res['bar'] = dict(world_level_rho_ge_0p8=bool(wl['rho'] >= 0.8), within_family_positive=bool(all(v > 0 for v in fam.values())),
                          trained_above_step0=bool(wl['rho'] > w0['rho']))
        res['bar']['supported'] = bool(all(res['bar'].values()))
    return res


# ------------------------------------------------------------------ G1
def g1_summary(parts, models: Path, out: Path):
    ok = [r for r in parts if 'fields' in r and 'error' not in r and (r['exp'] == 'G1' or r['tag'].startswith('n3_g1'))]
    rows = [dict(id=r['id'], tag=r['tag'], seed=r['seed'], step=r['step'], src='N3a' if r['tag'].startswith('n3_') else 'G1',
                 log2_elongation=r['fields']['median_log2_elongation'], second_field=r['fields']['frac_second_field_across_barrier'],
                 n_tuned=r['fields']['n_tuned'], n_units=r['fields']['n_units'], area=r['fields']['median_field_area']) for r in ok]
    write_csv(out / 'g1_networks.csv', rows)
    codes = json.loads((models / 'g1_codes.json').read_text())
    write_csv(out / 'g1_codes.csv', codes)
    contrasts = [('a2_minus_a1', 'box_a2', 'box_a1', 'median_log2_elongation'), ('a4_minus_a1', 'box_a4', 'box_a1', 'median_log2_elongation'),
                 ('b2_minus_a1', 'box_b2', 'box_a1', 'median_log2_elongation'), ('barrier_minus_open', 'barrier_18', 'box_18', 'frac_second_field_across_barrier')]
    key = {'median_log2_elongation': 'log2_elongation', 'frac_second_field_across_barrier': 'second_field'}
    res = {}
    for src, prefix in (('G1', 'g1_'), ('N3a', 'n3_g1_')):
        for step in ('final', '0'):
            for name, t1, t0, f in contrasts:
                d = [r1[key[f]] - r0[key[f]] for r1 in rows for r0 in rows
                     if r1['tag'] == prefix + t1 and r0['tag'] == prefix + t0 and r1['seed'] == r0['seed'] and r1['step'] == r0['step'] == step
                     and np.isfinite(r1[key[f]]) and np.isfinite(r0[key[f]])]
                ci = ms.t_ci(d)
                ci['excludes_0_positive'] = bool(ci['n'] > 1 and ci['lo'] > 0)
                res[f'{src}|{"trained" if step == "final" else "step0"}|{name}'] = ci
    for code in sorted({c['code'] for c in codes}):
        for name, t1, t0, f in contrasts:
            d = [c1[f] - c0[f] for c1 in codes for c0 in codes if c1['code'] == c0['code'] == code and c1['tag'] == 'g1_' + t1
                 and c0['tag'] == 'g1_' + t0 and c1['draw'] == c0['draw'] and np.isfinite(c1[f]) and np.isfinite(c0[f])]
            ci = ms.t_ci(d)
            ci['excludes_0_positive'] = bool(ci['n'] > 1 and ci['lo'] > 0)
            ci['values'] = d if len(d) <= 5 else None
            res[f'code:{code}|{name}'] = ci
    res['n_network_rows'] = len(rows)
    return res


# ------------------------------------------------------------------ G2
def g2_summary(parts_dir: Path, models: Path, out: Path):
    z = np.load(models / 'g2_models.npz')
    sb = z['shape_of_block']
    bvc = [z[f'bvc_{j}'] for j in range(5)]
    rows = []
    for f in sorted((parts_dir / 'pv').glob('G2__*.npy')):
        R = np.load(f)
        step = f.stem.split('__')[-1]
        seed = int(f.stem.split('seed')[1].split('__')[0])
        row = dict(id=f.stem, seed=seed, step=step)
        for cross in (False, True):
            sfx = '_cross' if cross else ''
            p = ms.matrix_spearman(R, z['predictive_d5'], sb, cross)
            b = float(np.mean([ms.matrix_spearman(R, B, sb, cross) for B in bvc]))
            s = ms.matrix_spearman(R, z['sr'], sb, cross)
            row.update({f'rho_pred{sfx}': p, f'rho_bvc{sfx}': b, f'rho_sr{sfx}': s, f'diff{sfx}': p - max(b, s)})
        rows.append(row)
    write_csv(out / 'g2_networks.csv', rows)
    res = {}
    for step in ('final', '0'):
        rs = [r for r in rows if r['step'] == step]
        for k in ('rho_pred', 'rho_bvc', 'rho_sr', 'diff', 'rho_pred_cross', 'rho_bvc_cross', 'rho_sr_cross', 'diff_cross'):
            res[f'{"trained" if step == "final" else "step0"}|{k}'] = ms.t_ci([r[k] for r in rs])
    t = {r['seed']: r for r in rows if r['step'] == 'final'}
    s0 = {r['seed']: r for r in rows if r['step'] == '0'}
    res['trained_minus_step0|diff'] = ms.t_ci([t[k]['diff'] - s0[k]['diff'] for k in t if k in s0])
    res['model_matrix_spearman'] = dict(pred_vs_bvc=float(np.mean([ms.matrix_spearman(z['predictive_d5'], B, sb) for B in bvc])),
                                        pred_vs_sr=ms.matrix_spearman(z['predictive_d5'], z['sr'], sb),
                                        bvc_vs_sr=float(np.mean([ms.matrix_spearman(B, z['sr'], sb) for B in bvc])))
    res['n_networks'] = len([r for r in rows if r['step'] == 'final'])
    return res


# ------------------------------------------------------------------ N3a (Y1, Y2) and N1, N1b
def y1_pass(m):
    q = len(m['groups']['quotient'])
    return bool(m['off_quotient'] <= 0.1 and (m['F_q'] >= 0.5 if q > 1 else True)), q


def y2_pass(kind, pm):
    below = pm['r2_random'] < pm['r2'] and pm['r2_random'] < pm['r2_identity']
    if kind == 'equivariant':
        return bool(pm['r2'] - pm['r2_identity'] >= 0.2 and pm['n_near_minus1'] >= 1 and below)
    return bool(pm['r2'] - pm['r2_identity'] <= 0.1 and below)


def rows_summary(rows, out: Path):
    errs = [dict(id=r['id'], error=r['error']) for r in rows if 'error' in r]
    ok = [r for r in rows if 'error' not in r]
    res = dict(n_rows=len(rows), n_errors=len(errs), errors=errs[:30])
    # --- Y1 / N3a Y1
    y1 = []
    for r in ok:
        t = r['tag']
        if (r['exp'] == 'Y1') or (r['exp'] == 'N3a' and '_Y1_' in t) or r['exp'] == 'N1Y1':
            m = r['measure']
            if 'F_q' not in m:
                continue
            p, q = y1_pass(m)
            src = 'source' if r['exp'] == 'Y1' else 'N3a'
            row_tag = t[len('Y1_'):] if r['exp'] == 'Y1' else (t[len('n3_Y1_'):] if t.startswith('n3_Y1_') else 's4_full')
            y1.append(dict(row=row_tag, src=src, tag=t, seed=r['seed'], step=r['step'], F_q=m['F_q'], off_quotient=m['off_quotient'], quotient_order=q, passed=p))
    write_csv(out / 'y1_rows.csv', y1)
    agg = {}
    for (row, src, step), rs in sorted(by(y1, lambda x: (x['row'], x['src'], x['step'])).items()):
        agg[f'{row}|{src}|{"trained" if step == "final" else "step0"}'] = dict(
            n=len(rs), n_pass=int(sum(x['passed'] for x in rs)), quotient_order=rs[0]['quotient_order'],
            F_q=ms.t_ci([x['F_q'] for x in rs]), off_quotient=ms.t_ci([x['off_quotient'] for x in rs]))
    res['y1'] = agg
    # --- Y2
    y2 = []
    for r in ok:
        t = r['tag']
        base = t.replace('n3_Y2_', 'Y2_') if t.startswith('n3_Y2_') else t
        if not base.startswith('Y2_'):
            continue
        for lat in ('mirror', 'half_turn'):
            kind = Y2_KIND.get((base, lat))
            if kind is None or lat not in r['measure']:
                continue
            pm = r['measure'][lat]
            y2.append(dict(row=base, latent=lat, kind=kind, src='source' if r['exp'] == 'Y2' else 'N3a', tag=t, seed=r['seed'], step=r['step'],
                           gap=pm['r2'] - pm['r2_identity'], r2=pm['r2'], r2_identity=pm['r2_identity'], r2_random=pm['r2_random'],
                           n_near_minus1=pm['n_near_minus1'], passed=y2_pass(kind, pm)))
    write_csv(out / 'y2_rows.csv', y2)
    agg = {}
    for (row, lat, src, step), rs in sorted(by(y2, lambda x: (x['row'], x['latent'], x['src'], x['step'])).items()):
        agg[f'{row}|{lat}|{rs[0]["kind"]}|{src}|{"trained" if step == "final" else "step0"}'] = dict(
            n=len(rs), n_pass=int(sum(x['passed'] for x in rs)), gap=ms.t_ci([x['gap'] for x in rs]), r2=ms.t_ci([x['r2'] for x in rs]),
            r2_identity=ms.t_ci([x['r2_identity'] for x in rs]))
    res['y2'] = agg
    # --- N1, N1b
    n1 = []
    for r in ok:
        t = r['tag']
        if r['exp'] not in ('N1', 'N1b'):
            continue
        rod = t.endswith('_rodent')
        core = t[:-len('_rodent')] if rod else t
        arm = next(a for a in ('random_cells', 'natural', 'white', 'plain') if core.endswith(a))
        world = 'rooms' if '_rooms_' in t else ('arena_s4_const' if r['exp'] == 'N1b' else 'arena_s4_full')
        m = r['measure']
        n1.append(dict(exp=r['exp'], world=world, arm=arm, policy='rodent' if rod else 'random_walk', tag=t, seed=r['seed'], step=r['step'],
                       position_acc=m['position_acc'], twin_confusion=m.get('twin_confusion', float('nan')), orbit_acc=m.get('orbit_acc', float('nan'))))
    write_csv(out / 'n1_rows.csv', n1)
    agg = {}
    for (world, policy, arm, step), rs in sorted(by(n1, lambda x: (x['world'], x['policy'], x['arm'], x['step'])).items()):
        agg[f'{world}|{policy}|{arm}|{"trained" if step == "final" else "step0"}'] = dict(
            n=len(rs), position_acc=ms.t_ci([x['position_acc'] for x in rs]), twin_confusion=ms.t_ci([x['twin_confusion'] for x in rs]),
            orbit_acc=ms.t_ci([x['orbit_acc'] for x in rs]))
    res['n1'] = agg
    order = {}
    for world in sorted({x['world'] for x in n1}):
        for policy in ('random_walk', 'rodent'):
            for step in ('final', '0'):
                v = {a: {x['seed']: x for x in n1 if x['world'] == world and x['policy'] == policy and x['arm'] == a and x['step'] == step} for a in ('natural', 'white', 'random_cells', 'plain')}
                for (a, b) in (('natural', 'white'), ('white', 'random_cells'), ('natural', 'random_cells'), ('plain', 'natural')):
                    for meas in ('position_acc', 'twin_confusion'):
                        d = [v[a][s][meas] - v[b][s][meas] for s in v[a] if s in v[b] and np.isfinite(v[a][s][meas]) and np.isfinite(v[b][s][meas])]
                        if d:
                            ci = ms.t_ci(d)
                            order[f'{world}|{policy}|{"trained" if step == "final" else "step0"}|{a}-{b}|{meas}'] = ci
    res['n1_order_differences'] = order
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dir', required=True)
    ap.add_argument('--out', required=True, help='subfolder of --dir, created once')
    a = ap.parse_args()
    d = Path(a.dir).expanduser()
    out = d / a.out
    out.mkdir(parents=True, exist_ok=False)
    parts = load(d / 'parts')
    old = [r for r in load(d / 'old230') if 'g7' in r]
    summary = dict(n_parts=len(parts), n_old230=len(old))
    summary['G7'] = g7_summary(parts, old, out)
    if (d / 'models' / 'g4_autocorr.json').exists():
        summary['G4'] = g4_summary(parts, d / 'models', out)
    if (d / 'models' / 'g1_codes.json').exists():
        summary['G1'] = g1_summary(parts, d / 'models', out)
    if (d / 'models' / 'g2_models.npz').exists():
        summary['G2'] = g2_summary(d, d / 'models', out)
    rows = load(d / 'rows')
    if rows:
        summary['rows'] = rows_summary(rows, out)
    (out / 'summary.json').open('x').write(json.dumps(summary, indent=1, default=lambda x: float(x) if isinstance(x, (np.floating, np.integer)) else str(x)))
    print(json.dumps({k: (v if k.startswith('n_') else '...') for k, v in summary.items()}))


if __name__ == '__main__':
    main()
