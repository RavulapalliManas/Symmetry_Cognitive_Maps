#!/usr/bin/env python3
"""Numbers for the worlds and oracle section of the paper (paper/sections/03_worlds_oracle.tex).

Two modes.

  extract  (run on cpu-angad, where the information sheets of record live; reads only JSON)
      python project7_retention/analysis/worlds_paper_numbers.py extract \\
          --predictions project7_retention/predictions/L4.json \\
          --out project7_retention/reports/data/worlds_inputs/L4_sheet_extract.json
      For every L4 entry, the sheet named in L4.json (information_sheet) is read and a compact
      record is kept: the sheet's sha256, its path count n, path length T, seed, policy, settings,
      and per distinction (position, heading, side, last_room, room, derived_m1, derived_m4 and any
      other latent of the sheet) the bound, within-twin bound and chance, value per k and the delays.
      Memory: one sheet (about 250 KB) at a time.

  numbers  (default; local, from the repository root)
      python project7_retention/analysis/worlds_paper_numbers.py
      Reads the extract, the registration files L4.json and L4x.json, and constants from the code
      by regex; writes project7_retention/reports/data/worlds_paper_numbers.csv (quantity, value,
      description), which paper/numbers/gen_macros.py reads.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
P7 = ROOT / 'project7_retention'
EXTRACT = P7 / 'reports' / 'data' / 'worlds_inputs' / 'L4_sheet_extract.json'
OUT = P7 / 'reports' / 'data' / 'worlds_paper_numbers.csv'
KEEP = ('kind', 'K', 'dynamics', 'bound', 'within_bound', 'within_chance', 'n_twin_steps', 'value',
        'delay', 'delay_retrospective')


# ------------------------------------------------------------------ extract (cpu-angad)
def policy_summary(policy: dict) -> dict:
    """The sheet stores the action probabilities per state; keep the distinct rows only."""
    probs = policy['probs']
    rows = probs if probs and isinstance(probs[0], list) else [probs]
    return dict(name=policy['name'], distinct_rows=sorted({tuple(r) for r in rows}), n_states=len(rows))


def extract(predictions: Path, out: Path):
    reg = json.loads(predictions.read_text())
    rows = {}
    for tag, e in sorted(reg['entries'].items()):
        path = Path(e['information_sheet']).expanduser()
        raw = path.read_bytes()
        sheet = json.loads(raw)
        if sheet['spec_hash'] != e['document']['spec_hash']:
            raise ValueError(f'{tag}: sheet spec_hash differs from the registration')
        rows[tag] = dict(
            sheet=str(e['information_sheet']), sheet_sha256=hashlib.sha256(raw).hexdigest(),
            spec_hash=sheet['spec_hash'], params=sheet['params'], N=sheet['N'], n=sheet['n'], T=sheet['T'],
            seed=sheet['seed'], ks=sheet['ks'], policy=policy_summary(sheet['policy']), settings=sheet['settings'],
            thresholds=sheet['flags'].get('thresholds'),
            quantities={lat: {k: q[k] for k in KEEP if k in q} for lat, q in sheet['quantities'].items()})
    doc = dict(source=str(predictions), source_sha256=hashlib.sha256(predictions.read_bytes()).hexdigest(),
               n_entries=len(rows), entries=rows)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(doc, sort_keys=True, separators=(',', ':')))
    print(f'{len(rows)} sheets -> {out}')


# ------------------------------------------------------------------ numbers (local)
def code(rel: str, pattern: str, group: int = 1) -> str:
    """One match of `pattern` in a repository file; anything else is an error."""
    m = re.findall(pattern, (ROOT / rel).read_text(), re.M)
    if len(m) != 1:
        raise ValueError(f'{pattern!r} matches {len(m)} times in {rel}')
    return m[0] if isinstance(m[0], str) else m[0][group - 1]


def settings() -> dict:
    sizes = r'^F, K, T, OBS, ACT = (\d+), (\d+), (\d+), (\d+), (\d+)$'
    sweep = 'project5_symmetry/experiments/run_ensemble_sweep.py'
    view, obs = int(code(sweep, sizes, 1)), int(code(sweep, sizes, 4))
    kl = [float(x) for x in code('project7_retention/pomdp/oracle.py',
                                 r'^KL_EPS = \(([0-9e.\-]+, [0-9e.\-]+, [0-9e.\-]+)\)').split(', ')]
    par = code('tests/project7_retention/test_pomdp_model.py', r"^@pytest\.mark\.parametrize\('args', \[(\('100'.*)\]\)$")
    modes = re.findall(r"\('(\d+)'", par)
    brute = (sum(int(x) for x in modes), len(modes))
    derived = 'project7_retention/pomdp/derived.py'
    oracle = 'project7_retention/pomdp/oracle.py'
    windows = sorted({int(x) for x in re.findall(r"'derived_m(\d)'", (P7 / 'analysis' / 'retention_l4.py').read_text())})
    if windows != [1, 4]:
        raise ValueError(f'retention_l4.CANDIDATES windows {windows}')
    return {
        'set_view_values': (obs, 'view values per step (run_ensemble_sweep OBS = 7 x 7 x 3)'),
        'set_view_side': (view, 'view side in cells (run_ensemble_sweep F)'),
        'set_view_colours': (obs // (view * view) if obs % (view * view) == 0 else float('nan'),
                             'values per view cell: OBS / F^2 (run_ensemble_sweep)'),
        'set_kl_primary': (kl[0], 'primary-lag event threshold, nats (oracle.KL_EPS[0])'),
        'set_kl_low': (min(kl[1:]), 'primary-lag sensitivity threshold, low (oracle.KL_EPS)'),
        'set_kl_high': (max(kl[1:]), 'primary-lag sensitivity threshold, high (oracle.KL_EPS)'),
        'set_tv_tol': (float(code(oracle, r'^def run\(.*tol=([0-9e.\-]+),')), 'secondary-lag total-variation tolerance (oracle.run tol)'),
        'set_payoff_eps': (float(code(oracle, r'^def delays\(.*eps=([0-9e.\-]+),')), 'payoff onset: one-step value above this (oracle.delays eps)'),
        'set_h_max': (int(code(derived, r'^H_MAX = (\d+)')), 'look-ahead of h and bisimulation round cap (derived.H_MAX)'),
        'set_d_max': (int(code(derived, r'^D_MAX = (\d+)')), 'look-back of the retrospective lags, steps (derived.D_MAX)'),
        'set_window_short': (windows[0], 'derived distinction window m, short (retention_l4.CANDIDATES)'),
        'set_window_long': (windows[1], 'derived distinction window m, long (retention_l4.CANDIDATES)'),
        'set_info_min': (float(code('project7_retention/analysis/info_sheet.py', r'^INFO_MIN = ([0-9e.\-]+)')),
                         'information-present threshold, bound minus chance (info_sheet.INFO_MIN)'),
        'set_horizon': (int(code('project5_symmetry/experiments/run_round3_train.py', r'^K = (\d+)')), 'training rollout horizon k (run_round3_train.K)'),
        'set_test_tol': (float(code('tests/project7_retention/test_pomdp_oracle.py',
                                    r"assert np\.abs\(res\['post'\] - ref\['room_post'\]\)\.max\(\) < ([0-9e.\-]+)")),
                         'oracle against ceiling_exact.run_filter, test tolerance (test_pomdp_oracle.py)'),
        'set_brute_worlds': (brute[0], 'random worlds in the independent enumeration, all modes (test_pomdp_model.py parametrize)'),
        'set_brute_modes': (brute[1], 'modes of the independent enumeration (test_pomdp_model.py parametrize)'),
        'set_brute_tol': (float(code('tests/project7_retention/test_pomdp_model.py', r"'mismatches above ([0-9e.\-]+): 0'")),
                          'independent enumeration tolerance (test_pomdp_model.py assertion)'),
    }


def levels() -> dict:
    l4 = json.loads((P7 / 'predictions' / 'L4.json').read_text())
    l4x = json.loads((P7 / 'predictions' / 'L4x.json').read_text())
    sw, ent = l4['sweeps'], l4['entries']
    contrast = sorted(ent[t]['document']['params']['contrast'] for t in sw['contrast']['conditions'])
    c0 = 'contrast_corrected_c0'
    views = sorted(ent[t]['document']['params']['lagged'].get('payoff_views', 1) for t in sw['payoff_views']['conditions'])
    lags = sorted(ent[t]['document']['params']['lagged']['L'] for t in sw['cue_lag']['conditions'])
    payoff_L = {ent[t]['document']['params']['lagged']['L'] for t in sw['payoff_views']['conditions']}
    if len(payoff_L) != 1:
        raise ValueError('payoff sweep at more than one lag')
    zero = [t for t in ent if t.startswith('l4_value_zero_')]
    amp = {ent[t]['document']['params']['lagged']['a'] for t in zero}
    if len(amp) != 1:
        raise ValueError('value-zero worlds with different amplitudes')
    xl = l4x['prediction']['lags']
    seeds = {tuple(e['training']['seeds']) for e in ent.values()}
    if len(seeds) != 1:
        raise ValueError('L4 entries with different seeds')
    seeds = seeds.pop()
    side = {ent[t]['document']['params'].get('side') for t in sw['contrast']['conditions'] + sw['rooms']['conditions']}
    return {
        'l4_worlds': (len(ent), 'worlds registered in L4.json'),
        'arena_conditions': (len(sw['arena_heading']['conditions']), 'fourfold-arena head-direction conditions (L4 sweep arena_heading)'),
        'contrast_levels': (len(contrast) + 1, 'contrast levels including contrast 0 (L4 contrast sweep + c0)'),
        'contrast_min': (min(contrast), 'lowest nonzero contrast'),
        'contrast_max': (max(contrast), 'highest contrast'),
        'contrast_zero': (ent[c0]['document']['params']['contrast'], 'contrast of the c0 world'),
        'payoff_views_min': (min(views), 'payoff sweep: fewest payoff views'),
        'payoff_views_max': (max(views), 'payoff sweep: most payoff views'),
        'payoff_views_n': (len(views), 'payoff sweep: levels'),
        'payoff_lag': (payoff_L.pop(), 'payoff sweep: cue lag L'),
        'cue_lag_min': (min(lags), 'cue-lag sweep (L4): shortest lag'),
        'cue_lag_max': (max(lags), 'cue-lag sweep (L4): longest lag'),
        'cue_lag_n': (len(lags), 'cue-lag sweep (L4): levels'),
        'value_zero_n': (len(zero), 'value-zero worlds (payoff amplitude 0), one per L4 cue lag'),
        'l4x_lags_n': (len(xl), 'extended cue-lag sweep (L4x): lags, pooled with three of L4'),
        'l4x_new_n': (len(set(xl) - set(lags)), 'L4x: lags not in the L4 cue-lag sweep'),
        'value_zero_a': (amp.pop(), 'payoff amplitude of the value-zero worlds (L4.json)'),
        'l4x_lag_min': (min(xl), 'L4x: shortest lag'),
        'l4x_lag_max': (max(xl), 'L4x: longest lag'),
        'room_side': (side.pop() if len(side) == 1 else float('nan'), 'room side in cells, translated rooms and contrast sweep'),
        'seed_first': (min(seeds), 'L4 original seeds: first'),
        'seed_last': (max(seeds), 'L4 original seeds: last'),
        'seed_n': (len(seeds), 'L4 original seeds: count'),
    }


def sheets() -> dict:
    ex = json.loads(EXTRACT.read_text())
    E = ex['entries']
    l4 = json.loads((P7 / 'predictions' / 'L4.json').read_text())
    if hashlib.sha256((P7 / 'predictions' / 'L4.json').read_bytes()).hexdigest() != ex['source_sha256']:
        raise ValueError('L4.json differs from the file the extract was made from')
    sw = l4['sweeps']
    q = {}

    def lat(tag, name):
        return E[tag]['quantities'][name]

    def v5(tag, name):
        return lat(tag, name)['value']['5']['mean']

    def delay(tag, name, which, key='delay'):
        return lat(tag, name)[key]['payoff_k1'][which]['median']

    # Sheet size: one layout world and one timed world.
    lay, timed = 'rooms_translation', 'l4_cue_lag_refractory_L8'
    q['sheet_paths_layout'] = (E[lay]['n'], 'sheet paths, layout worlds (rooms_translation)')
    q['sheet_T_layout'] = (E[lay]['T'], 'sheet path length, layout worlds')
    q['sheet_paths_timed'] = (E[timed]['n'], 'sheet paths, timed worlds (cue lag L8)')
    q['sheet_T_timed'] = (E[timed]['T'], 'sheet path length, timed worlds')
    rows = E[lay]['policy']['distinct_rows']
    if len(rows) != 1:
        raise ValueError('the random walk has state-dependent probabilities')
    walk = rows[0]
    q['walk_turn'] = (walk[0], 'random walk: probability of a left turn, equal to a right turn (sheet policy)')
    if abs(walk[0] - walk[1]) > 1e-12:
        raise ValueError('left and right turn probabilities differ')
    q['walk_forward'] = (max(walk), 'random walk: probability of forward (sheet policy)')
    q['walk_stop'] = (min(walk), 'random walk: probability of stop (sheet policy)')

    # Payoff sweep: last_room value rises at a fixed cue and lag.
    pv = sw['payoff_views']['conditions']
    vals = [v5(t, 'last_room') for t in pv]
    q['payoff_v5_min'] = (min(vals), 'payoff sweep: last_room V5, fewest views (sheet mean over steps)')
    q['payoff_v5_max'] = (max(vals), 'payoff sweep: last_room V5, most views')
    q['payoff_v5_fold'] = (max(vals) / min(vals), 'payoff sweep: last_room V5 fold')
    b = [lat(t, 'last_room')['within_bound']['mean'] for t in pv]
    q['payoff_bound_spread'] = (max(b) - min(b), 'payoff sweep: largest minus smallest last_room bound within twin classes')
    d = sorted({delay(t, 'last_room', 'discriminating') for t in pv})
    q['payoff_delay'] = (d[0] if len(d) == 1 else float('nan'), 'payoff sweep: last_room secondary delay, median (one value)')

    # Cue-lag sweep: delay rises with L.
    cl = sw['cue_lag']['conditions']
    ds = [delay(t, 'last_room', 'discriminating') for t in cl]
    dp = [delay(t, 'last_room', 'moved') for t in cl]
    q['cue_delay_min'] = (min(ds), 'cue-lag sweep: last_room secondary delay median, shortest L')
    q['cue_delay_max'] = (max(ds), 'cue-lag sweep: last_room secondary delay median, longest L')
    q['cue_delay_primary_equal'] = (float(ds == dp), '1 if primary and secondary delay medians agree at every L')
    vb = [lat(t, 'last_room')['within_bound']['mean'] for t in cl]
    q['cue_bound_min'] = (min(vb), 'cue-lag sweep: last_room bound within twin classes, minimum over L')
    q['cue_bound_max'] = (max(vb), 'cue-lag sweep: last_room bound within twin classes, maximum over L')
    q['payoff_within_bound'] = (b[0], 'payoff sweep: last_room bound within twin classes (equal at every level)')

    # Value-zero worlds: no value.
    zero = sorted(t for t in E if t.startswith('l4_value_zero_'))
    q['zero_v5_max'] = (max(v5(t, 'last_room') for t in zero), 'value-zero worlds: largest last_room V5')

    # Contrast sweep: derived_m4 value and the side bound.
    cs = sw['contrast']['conditions']
    cv = [v5(t, 'derived_m4') for t in cs]
    q['contrast_v5_fold'] = (max(cv) / min(cv), 'contrast sweep: derived_m4 V5 fold, c5 to c144')
    sb = [lat(t, 'side')['bound']['mean'] for t in cs]
    q['contrast_side_bound_min'] = (min(sb), 'contrast sweep: side bound, minimum over c5-c144')
    q['contrast_side_bound_max'] = (max(sb), 'contrast sweep: side bound, maximum over c5-c144')
    q['contrast0_side_bound'] = (lat('contrast_corrected_c0', 'side')['bound']['mean'], 'contrast 0: side bound')
    q['contrast0_v5_m4'] = (v5('contrast_corrected_c0', 'derived_m4'), 'contrast 0: derived_m4 V5')

    # Translated rooms.
    q['rooms_side_bound'] = (lat(lay, 'side')['bound']['mean'], 'rooms_translation: side bound')
    q['rooms_side_delay_secondary'] = (delay(lay, 'side', 'discriminating'), 'rooms_translation: side secondary delay, median')
    q['rooms_side_delay_primary'] = (delay(lay, 'side', 'moved'), 'rooms_translation: side primary delay, median')
    q['rooms_side_onsets'] = (lat(lay, 'side')['delay']['payoff_k1']['discriminating']['n_onsets'], 'rooms_translation: side payoff onsets')

    # Fourfold arena: largest value of any non-pose latent across the heading conditions.
    ar = sw['arena_heading']['conditions']
    names = sorted({n for t in ar for n in E[t]['quantities']} - {'position', 'heading', 'derived_m1', 'derived_m4'})
    q['arena_latent_v5_max'] = (max(v5(t, n) for t in ar for n in names if n in E[t]['quantities']),
                                f'arena conditions: largest V5 of the latents {names}')
    return q


SCI = ('set_tv_tol', 'set_payoff_eps', 'set_test_tol', 'set_brute_tol', 'payoff_v5_min', 'payoff_v5_max',
       'zero_v5_max', 'contrast0_v5_m4', 'arena_latent_v5_max')


def scientific(rows: dict) -> dict:
    """Mantissa and power of ten of the small quantities, for m x 10^e in the text (mantissa to 2 decimals)."""
    out = {}
    for k in SCI:
        v, d = rows[k]
        e = math.floor(math.log10(v))
        m = round(v / 10 ** e, 2)
        if m >= 10:
            m, e = round(m / 10, 2), e + 1
        out[f'{k}_mant'] = (m, f'{d}: mantissa')
        out[f'{k}_exp'] = (e, f'{d}: power of ten')
    return out


def numbers():
    rows = {**settings(), **levels(), **sheets()}
    rows.update(scientific(rows))
    with open(OUT, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['quantity', 'value', 'description'])
        for k, (v, d) in rows.items():
            w.writerow([k, repr(float(v)) if not isinstance(v, int) else v, d])
    for k, (v, d) in rows.items():
        print(f'{k:28s} {v!r:>26}  {d}')
    print(f'{len(rows)} rows -> {OUT.relative_to(ROOT)}')


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', nargs='?', default='numbers', choices=['numbers', 'extract'])
    ap.add_argument('--predictions', default=str(P7 / 'predictions' / 'L4.json'))
    ap.add_argument('--out', default=str(EXTRACT))
    a = ap.parse_args(argv)
    if a.mode == 'extract':
        extract(Path(a.predictions), Path(a.out))
    else:
        numbers()
    return 0


if __name__ == '__main__':
    sys.exit(main())
