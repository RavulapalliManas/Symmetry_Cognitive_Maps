#!/usr/bin/env python3
"""Tables of workstream F (EXPERIMENT_LEDGER.md section 40) from the per-network JSON files; thresholds and contrasts are
the ones of F/frozen.json. Every table is written once. Primary seeds: >= SEED0; 'all' is the secondary set.

  weights   sense-column loss weights per arm and world (L: the training code's loss_norm_weights; E: gain^2 of the config,
            orig 1, input 0)                                             -> arm_weights.csv
  f2        per network and channel: trained, step 0 and paired change    -> f2_networks.csv, f2_summary.csv
  f3        per network and condition readouts; summary per world         -> f3_networks.csv, f3_summary.csv, f3_similarity.csv
  f4        paired contrasts (frozen family, Holm) and the graded arms    -> f4_contrasts.csv, f4_graded.csv, f4_networks.csv
  f1        unit counts per network, paired change, summary               -> f1_networks.csv, f1_summary.csv"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from project7_retention.analysis.features import common as C  # noqa: E402

SEED0 = 22
DRIVE = ('drive_all', 'drive_mem', 'exact_all', 'frac_driven', 'median_units')


def load_dir(d):
    out = {}
    for f in sorted(Path(d).glob('*.json')):
        k = C.key_of(f.stem)
        out[(k['exp'], k['arm'], k['tag'], k['seed'], k['step'])] = json.loads(f.read_text())
    return out


def write(path, rows):
    path = Path(path)
    if not rows:
        print('no rows', path)
        return
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, 'x', newline='') as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    print(path, len(rows))


def seeds_of(d, exp, arm, tag, primary):
    s = sorted({k[3] for k in d if k[0] == exp and k[1] == arm and k[2] == tag and k[4] == 'final'})
    s = [x for x in s if (exp, arm, tag, x, '0') in d]
    return [x for x in s if x >= SEED0] if primary else s


# ---------------------------------------------------------------- weights
def stage_weights(a):
    from project7_retention.analysis.weights import effective_value as ev
    rows, done = [], set()
    for r in json.loads((C.OUT / 'rows_f2.json').read_text()):
        if r['exp'] != 'Y3' or (r['arm'], r['tag']) in done:
            continue
        done.add((r['arm'], r['tag']))
        cfg = json.loads((Path(r['dir']) / 'config.json').read_text())
        w = C.world_of(cfg)
        from project7_retention.training import bridge
        lay = bridge.layout(w)
        sense = np.concatenate([np.full(c.width, c.kind != 'u8') for c in lay.obs])
        gain = np.concatenate([np.full(c['width'], float(c.get('gain') or 1.0)) for c in cfg['layout']['obs']])
        if r['arm'] == 'L':
            wt = ev.v3y_weights(w, lay, int(cfg['path_len']))
        elif r['arm'] == 'E':
            wt = gain ** 2
        elif r['arm'] == 'input':
            wt = np.where(np.concatenate([np.full(c.width, c.predicted) for c in lay.obs]), 1.0, 0.0)
        else:
            wt = np.ones(len(sense))
        if not sense.any():
            continue
        rows.append(dict(arm=r['arm'], tag=r['tag'], sense_weight_mean=float(wt[sense].mean()), sense_weight_min=float(wt[sense].min()), sense_weight_max=float(wt[sense].max()),
                         input_gain=float(gain[sense].mean()), n_sense_columns=int(sense.sum()), loss_norm=json.dumps(cfg.get('loss_norm'))))
    write(C.OUT / 'arm_weights.csv', rows)


# ---------------------------------------------------------------- F2
def stage_f2(a):
    d = load_dir(C.OUT / 'drive')
    nets, summ = [], []
    for (exp, arm, tag, seed, step), r in d.items():
        if step != 'final' or (exp, arm, tag, seed, '0') not in d:
            continue
        r0 = d[(exp, arm, tag, seed, '0')]
        for ch, info in r['channels'].items():
            row = dict(exp=exp, arm=arm, tag=tag, seed=seed, channel=ch, identifiable=info['identifiable'], noise_share=info['noise_share'], predicted=info['predicted'],
                       reason=info['reason'], state_hash_step0=r0['state_hash'], dir=r['dir'])
            if info['identifiable'] and ch in r['drive']:
                for m in DRIVE:
                    row |= {m: r['drive'][ch][m], f'{m}_step0': r0['drive'][ch][m], f'{m}_change': r['drive'][ch][m] - r0['drive'][ch][m]}
                row |= dict(frac_state=r['drive'][ch].get('frac_state'), frac_both=r['drive'][ch].get('frac_both'), n_active=r['n_active'], n_active_step0=r0['n_active'],
                            state_r2=r['state_r2'], total_var=r['total_var'], total_var_step0=r0['total_var'], w_in=r['w_in_rms'].get(ch), w_in_step0=r0['w_in_rms'].get(ch),
                            drive_lag=json.dumps([round(x, 6) for x in r['drive'][ch]['drive_lag']]), exact_lag=json.dumps([round(x, 6) for x in r['drive'][ch]['exact_lag']]))
            nets.append(row)
    write(C.OUT / 'f2_networks.csv', nets)
    keys = sorted({(r['exp'], r['arm'], r['tag'], r['channel']) for r in nets})
    for exp, arm, tag, ch in keys:
        g0 = [r for r in nets if (r['exp'], r['arm'], r['tag'], r['channel']) == (exp, arm, tag, ch)]
        for lab, primary in (('primary_seeds_ge22', True), ('all_seeds', False)):
            g = [r for r in g0 if not primary or r['seed'] >= SEED0]
            if not g:
                continue
            row = dict(exp=exp, arm=arm, tag=tag, channel=ch, seeds=lab, n=len(g), identifiable=g[0]['identifiable'], predicted=g[0]['predicted'], noise_share=g[0]['noise_share'], reason=g[0]['reason'])
            if g[0]['identifiable']:
                for m in DRIVE[:3]:
                    t = C.t_interval([x[m] for x in g])
                    p = C.paired_test([x[f'{m}_change'] for x in g])
                    row |= {f'{m}_mean': t['mean'], f'{m}_lo': t['lo'], f'{m}_hi': t['hi'], f'{m}_step0_mean': float(np.mean([x[f'{m}_step0'] for x in g])),
                            f'{m}_change': p['mean'], f'{m}_change_lo': p['lo'], f'{m}_change_hi': p['hi'], f'{m}_n_pos': p['n_pos']}
                row |= dict(frac_driven_mean=float(np.mean([x['frac_driven'] for x in g])), frac_driven_step0=float(np.mean([x['frac_driven_step0'] for x in g])),
                            frac_state_mean=float(np.mean([x['frac_state'] for x in g if x['frac_state'] is not None])) if g[0]['frac_state'] is not None else None,
                            frac_both_mean=float(np.mean([x['frac_both'] for x in g if x['frac_both'] is not None])) if g[0]['frac_both'] is not None else None)
            summ.append(row)
    write(C.OUT / 'f2_summary.csv', summ)


# ---------------------------------------------------------------- F3 helpers and tables
def contribution(r, sense, mode='other', metric='acc'):
    c = r['conditions']
    return c['full'][metric] - c[f'drop_{sense}__{mode}'][metric]


def keep_gain(r, sense, mode='other', metric='acc'):
    c = r['conditions']
    return c[f'keep_{sense}__{mode}'][metric] - c[f'all__{mode}'][metric]


def stage_f3(a):
    d = load_dir(C.OUT / 'unimodal')
    nets, sims = [], []
    for (exp, arm, tag, seed, step), r in d.items():
        for ch in r['channels']:
            row = dict(exp=exp, arm=arm, tag=tag, seed=seed, step=step, channel=ch, acc_full=r['conditions']['full']['acc'], xy_r2_full=r['conditions']['full']['xy_r2'],
                       rel_full=r['conditions']['full']['rel_median'])
            for mode in ('other', 'time', 'state'):
                k, dr, al = (r['conditions'][f'{n}__{mode}'] for n in (f'keep_{ch}', f'drop_{ch}', 'all'))
                row |= {f'acc_keep_{mode}': k['acc'], f'acc_drop_{mode}': dr['acc'], f'acc_all_{mode}': al['acc'], f'xy_keep_{mode}': k['xy_r2'], f'xy_drop_{mode}': dr['xy_r2'],
                        f'rel_keep_{mode}': k['rel_median'], f'xfer_drop_{mode}': dr['acc_xfer']}
            row |= dict(loss_full_vision=r['conditions']['full']['loss'].get('vision', {}).get('h1_5'), loss_drop_vision=r['conditions'][f'drop_{ch}__other']['loss'].get('vision', {}).get('h1_5'),
                        loss_keep_vision=r['conditions'][f'keep_{ch}__other']['loss'].get('vision', {}).get('h1_5'),
                        loss_state_vision=r['conditions'][f'drop_{ch}__state']['loss'].get('vision', {}).get('h1_5'))
            if ch in r['conditions']['full']['loss']:
                row |= {'loss_full_own': r['conditions']['full']['loss'][ch]['h1_5'], 'loss_drop_own': r['conditions'][f'drop_{ch}__other']['loss'][ch]['h1_5']}
            nets.append(row)
        for k, v in r['map_similarity'].items():
            sims.append(dict(exp=exp, arm=arm, tag=tag, seed=seed, step=step, pair=k.replace('__other', ''), **v))
    write(C.OUT / 'f3_networks.csv', nets)
    write(C.OUT / 'f3_similarity.csv', sims)
    summ = []
    for key in sorted({(r['exp'], r['arm'], r['tag'], r['channel'], r['step']) for r in nets}):
        for lab, primary in (('primary_seeds_ge22', True), ('all_seeds', False)):
            g = [r for r in nets if (r['exp'], r['arm'], r['tag'], r['channel'], r['step']) == key and (not primary or r['seed'] >= SEED0)]
            if not g:
                continue
            row = dict(zip(('exp', 'arm', 'tag', 'channel', 'step'), key)) | dict(seeds=lab, n=len(g))
            for m in ('acc_full', 'xy_r2_full', 'rel_full', 'acc_keep_other', 'acc_drop_other', 'acc_all_other', 'acc_drop_state', 'acc_drop_time', 'rel_keep_other'):
                t = C.t_interval([x[m] for x in g])
                row |= {f'{m}_mean': t['mean'], f'{m}_lo': t['lo'], f'{m}_hi': t['hi']}
            for nm, f in (('contribution', lambda x: x['acc_full'] - x['acc_drop_other']), ('contribution_state', lambda x: x['acc_full'] - x['acc_drop_state']),
                          ('contribution_time', lambda x: x['acc_full'] - x['acc_drop_time']), ('keep_minus_all', lambda x: x['acc_keep_other'] - x['acc_all_other']),
                          ('xy_contribution', lambda x: x['xy_r2_full'] - x['xy_drop_other']), ('loss_drop_ratio', lambda x: x['loss_drop_vision'] / x['loss_full_vision'])):
                t = C.t_interval([f(x) for x in g])
                row |= {f'{nm}_mean': t['mean'], f'{nm}_lo': t['lo'], f'{nm}_hi': t['hi']}
            summ.append(row)
    write(C.OUT / 'f3_summary.csv', summ)


# ---------------------------------------------------------------- F4
CONTRASTS = {'Y3 odour': ('Y3', 'orig', 'y3_odour_n1_r1', 'input', 'y3_odour_n1_r1_input', 'odour'),
             'Y3 floor': ('Y3', 'orig', 'y3_floor_n1_r1', 'input', 'y3_floor_n1_r1_input', 'floor'),
             'M6 odour': ('M6', 'orig', 'matched_odour_predict_cues', 'orig', 'matched_odour', 'odour'),
             'N3b odour': ('N3b', 'orig', 'n3_y3_odour_n1_r1', 'input', 'n3_y3_odour_n1_r1_input', 'odour'),
             'N3b floor': ('N3b', 'orig', 'n3_y3_floor_n1_r1', 'input', 'n3_y3_floor_n1_r1_input', 'floor')}
METRICS_DRIVE = ('drive_all', 'drive_mem', 'exact_all', 'frac_driven')


def stage_f4(a):
    dv = load_dir(C.OUT / 'drive')
    un = load_dir(C.OUT / 'unimodal')
    perrow, out = [], []

    def val(kind, key, sense, step):
        k = key + (step,)
        if kind == 'contribution':
            return contribution(un[k], sense) if k in un else np.nan
        if kind == 'xy_contribution':
            return contribution(un[k], sense, metric='xy_r2') if k in un else np.nan
        if kind == 'keep_minus_all':
            return keep_gain(un[k], sense) if k in un else np.nan
        return dv[k]['drive'][sense][kind] if k in dv and sense in dv[k]['drive'] else np.nan
    kinds = METRICS_DRIVE + ('contribution', 'xy_contribution', 'keep_minus_all')
    for name, (exp, ap, tp, ai, ti, sense) in CONTRASTS.items():
        sp = seeds_of(dv, exp, ap, tp, False)
        si = seeds_of(dv, exp, ai, ti, False)
        for s in sorted(set(sp) & set(si)):
            kp, ki = (exp, ap, tp, s), (exp, ai, ti, s)
            hp, hi = dv[kp + ('0',)]['state_hash'], dv[ki + ('0',)]['state_hash']
            for arm, key in (('predicted', kp), ('input', ki)):
                r = dict(contrast=name, arm=arm, seed=s, sense=sense, step0_same_init=hp == hi, weights_differ=dv[kp + ('final',)]['state_hash'] != dv[ki + ('final',)]['state_hash'])
                for k in kinds:
                    r |= {f'{k}': val(k, key, sense, 'final'), f'{k}_step0': val(k, key, sense, '0')}
                r['w_in'], r['w_in_step0'] = dv[key + ('final',)]['w_in_rms'][sense], dv[key + ('0',)]['w_in_rms'][sense]
                perrow.append(r)
    write(C.OUT / 'f4_networks.csv', perrow)
    for name in CONTRASTS:
        for lab, primary in (('primary_seeds_ge22', True), ('all_seeds', False)):
            g = [r for r in perrow if r['contrast'] == name and (not primary or r['seed'] >= SEED0)]
            P = {r['seed']: r for r in g if r['arm'] == 'predicted'}
            Q = {r['seed']: r for r in g if r['arm'] == 'input'}
            ss = sorted(set(P) & set(Q))
            if not ss:
                continue
            for k in kinds:
                p = np.array([P[s][k] for s in ss]); q = np.array([Q[s][k] for s in ss])
                p0 = np.array([P[s][f'{k}_step0'] for s in ss])
                t = C.paired_test(p - q)
                tc = C.paired_test(p - p0); qc = C.paired_test(q - p0)
                row = dict(contrast=name, seeds=lab, metric=k, n=len(ss), seed_list=','.join(map(str, ss)), predicted_mean=float(np.mean(p)), input_mean=float(np.mean(q)), step0_mean=float(np.mean(p0)),
                           diff=t['mean'], diff_lo=t['lo'], diff_hi=t['hi'], p_t=t['p_t'], p_flip=t['p_flip'], n_pos=t['n_pos'], mde_80=t['mde'],
                           predicted_minus_step0=tc['mean'], predicted_minus_step0_lo=tc['lo'], predicted_minus_step0_hi=tc['hi'],
                           input_minus_step0=qc['mean'], input_minus_step0_lo=qc['lo'], input_minus_step0_hi=qc['hi'], step0_same_init=all(P[s]['step0_same_init'] for s in ss))
                out.append(row)
    fam = [i for i, r in enumerate(out) if r['seeds'] == 'primary_seeds_ge22' and r['metric'] in ('drive_all', 'contribution') and np.isfinite(r['p_t'])]
    adj = C.holm([out[i]['p_t'] for i in fam])
    for i, r in enumerate(out):
        r['holm_p'] = ''
    for i, p in zip(fam, adj):
        out[i]['holm_p'] = float(p)
    write(C.OUT / 'f4_contrasts.csv', out)
    # graded arms
    wt = {}
    with open(C.OUT / 'arm_weights.csv') as f:
        for r in csv.DictReader(f):
            wt[(r['arm'], r['tag'])] = float(r['sense_weight_mean'])
    rows = []
    for tag in sorted({k[2] for k in dv if k[1] in ('L', 'E')}):
        sense = 'wall' if 'wall' in tag else 'odour'
        for a1, a0 in (('L', 'orig'), ('orig', 'E'), ('L', 'E'), ('orig', 'input')):
            t0 = tag + '_input' if a0 == 'input' else tag
            s1 = seeds_of(dv, 'Y3', a1, tag, True)
            s0 = seeds_of(dv, 'Y3', a0, t0, True)
            ss = sorted(set(s1) & set(s0))
            if not ss:
                continue
            for k in ('drive_all', 'drive_mem', 'exact_all', 'frac_driven'):
                h = [dv[('Y3', a1, tag, s, 'final')]['drive'][sense][k] for s in ss]
                g = [dv[('Y3', a0, t0, s, 'final')]['drive'][sense][k] for s in ss]
                t = C.paired_test(np.array(h) - np.array(g))
                z0 = [dv[('Y3', a1, tag, s, '0')]['drive'][sense][k] for s in ss]
                rows.append(dict(tag=tag, sense=sense, high=a1, low=a0, weight_high=wt.get((a1, tag)), weight_low=wt.get((a0, t0)), metric=k, n=len(ss), high_mean=float(np.mean(h)), low_mean=float(np.mean(g)),
                                 step0_mean=float(np.mean(z0)), diff=t['mean'], lo=t['lo'], hi=t['hi'], p_t=t['p_t'], n_pos=t['n_pos'], mde_80=t['mde']))
                if k == 'exact_all' and a1 == 'L' and a0 == 'orig':
                    pass
    write(C.OUT / 'f4_graded.csv', rows)


# ---------------------------------------------------------------- F1
def stage_f1(a):
    d = load_dir(C.OUT / 'census')
    nets = []
    for (exp, arm, tag, seed, step), r in d.items():
        if step != 'final' or (exp, arm, tag, seed, '0') not in d:
            continue
        r0 = d[(exp, arm, tag, seed, '0')]
        row = dict(exp=exp, arm=arm, tag=tag, seed=seed, n_states=r['n_states'], n_units=r['n_units'])
        for k in ('place', 'hd', 'border', 'grid'):
            c, c0 = r[f'{k}_count'], r0[f'{k}_count']
            row |= {f'{k}': c, f'{k}_step0': c0, f'{k}_change': (c - c0) if c is not None and c0 is not None else None}
        nets.append(row)
    write(C.OUT / 'f1_networks.csv', nets)
    summ = []
    groups = [((r['exp'], r['arm'], r['tag'])) for r in nets]
    for key in sorted(set(groups)) + [(e, '*', '*') for e in sorted({r['exp'] for r in nets})]:
        for k in ('place', 'hd', 'border', 'grid'):
            g = [r for r in nets if (r['exp'], r['arm'], r['tag']) == key or (key[1] == '*' and r['exp'] == key[0])]
            v = [r[f'{k}_change'] for r in g if r[f'{k}_change'] is not None]
            if not v:
                continue
            p = C.paired_test(v)
            summ.append(dict(exp=key[0], arm=key[1], tag=key[2], type=k, n=len(v), trained_mean=float(np.mean([r[k] for r in g if r[k] is not None])),
                             step0_mean=float(np.mean([r[f'{k}_step0'] for r in g if r[f'{k}_step0'] is not None])), change=p['mean'], lo=p['lo'], hi=p['hi'], n_pos=p['n_pos'], p_t=p['p_t'],
                             learned=bool(p['lo'] > 0) if np.isfinite(p['lo']) else None))
    write(C.OUT / 'f1_summary.csv', summ)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('stage', choices=('weights', 'f2', 'f3', 'f4', 'f1'))
    a = ap.parse_args(argv)
    dict(weights=stage_weights, f2=stage_f2, f3=stage_f3, f4=stage_f4, f1=stage_f1)[a.stage](a)


if __name__ == '__main__':
    main()
