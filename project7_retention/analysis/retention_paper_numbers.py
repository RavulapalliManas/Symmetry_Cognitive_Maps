#!/usr/bin/env python3
"""Numbers for the retention results of the paper (paper/sections/03, 04, 05, 07, 08), from stored result files.

    python project7_retention/analysis/retention_paper_numbers.py [--write-sources]     # from the repository root

Inputs: copies of result files from cpu-angad in reports/data/retention_inputs/, listed in MANIFEST.json with the
source path and sha256. Every input is hashed when it is read, and a hash that differs from the manifest stops the run.
The registration files of the interventions are read from project7_retention/predictions/.
No network is loaded. Peak memory: JSON files only (under 0.1 GB).
Outputs:
  reports/data/retention_paper_numbers.csv   quantity (= the LaTeX macro name), value, n, label, source, sha256,
                                             selector, description
  reports/data/retention_paper_text.json     {quantity: {"text": ..., "description": ...}} for verdict words and hashes
  paper/numbers/sources.json                 with --write-sources: the entries of these two files, replacing earlier ones
Each row names its label: registered (the test or the measurement was registered before it ran), exploratory, or post hoc.
Every sample size n is counted from the file, never typed. Every selector names the key path or the computation.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
P7 = ROOT / 'project7_retention'
DATA = P7 / 'reports' / 'data'
INP = DATA / 'retention_inputs'
PRED = P7 / 'predictions'
OUT_CSV = DATA / 'retention_paper_numbers.csv'
OUT_TXT = DATA / 'retention_paper_text.json'
SOURCES = ROOT / 'paper' / 'numbers' / 'sources.json'
REL = lambda p: str(Path(p).resolve().relative_to(ROOT))  # noqa: E731

REG, EXP, POST = 'registered', 'exploratory', 'post hoc'


# ---------------------------------------------------------------- input files, hashed on every read
def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class Inputs:
    """Reads files of one input folder and checks each against MANIFEST.json."""

    def __init__(self, folder: Path):
        self.folder = Path(folder)
        self.manifest = json.loads((self.folder / 'MANIFEST.json').read_text())['files']
        self.used: dict[str, str] = {}

    def path(self, name: str) -> Path:
        if name not in self.manifest:
            raise ValueError(f'{name} is not in MANIFEST.json')
        h = sha256(self.folder / name)
        if h != self.manifest[name]['sha256']:
            raise ValueError(f'{name}: sha256 {h[:12]} differs from the manifest {self.manifest[name]["sha256"][:12]}')
        self.used[name] = h
        return self.folder / name

    def json(self, name: str):
        return json.loads(self.path(name).read_text())

    def csv(self, name: str):
        return list(csv.DictReader(open(self.path(name))))


class Table:
    """Rows of the numbers file. quantity is the LaTeX macro name: letters only, unique."""

    def __init__(self):
        self.rows: list[dict] = []
        self.text: dict[str, dict] = {}
        self.fmt: dict[str, str] = {}

    def add(self, q, value, n, label, source, selector, desc, fmt='{:.3f}'):
        if not re.fullmatch(r'[A-Za-z]+', q) or q in self.fmt:
            raise ValueError(f'macro name {q!r} is not letters only or is repeated')
        v = float(value)
        if not np.isfinite(v):
            raise ValueError(f'{q}: value {value} is not finite')
        self.fmt[q] = fmt
        self.rows.append(dict(quantity=q, value=repr(v), n=int(n), label=label, source=source, selector=selector, description=desc))

    def sci(self, q, value, n, label, source, selector, desc):
        """A positive number as mantissa and exponent macros (q + Mant, q + Exp)."""
        e = int(np.floor(np.log10(abs(value))))
        self.add(q + 'Mant', value / 10 ** e, n, label, source, selector, desc + ' (mantissa)', '{:.2f}')
        self.add(q + 'Exp', e, n, label, source, selector, desc + ' (exponent)', '{:.0f}')

    def txt(self, q, text, desc):
        if not re.fullmatch(r'[A-Za-z]+', q) or q in self.fmt or q in self.text:
            raise ValueError(f'macro name {q!r} is not letters only or is repeated')
        self.text[q] = dict(text=str(text), description=desc)


def interval(T: Table, q, d: dict, n, label, src, sel, desc, lo='lo', hi='hi', mean='mean', fmt='{:.3f}'):
    T.add(q, d[mean], n, label, src, f'{sel}.{mean}', desc, fmt)
    T.add(q + 'Lo', d[lo], n, label, src, f'{sel}.{lo}', desc + ', interval lower end', fmt)
    T.add(q + 'Hi', d[hi], n, label, src, f'{sel}.{hi}', desc + ', interval upper end', fmt)


# ---------------------------------------------------------------- worlds: macro tags
TEN = {'rooms_translation': 'Rooms', 'compartments_full': 'ATwo', 'cue_delay_10': 'CueTen', 'cue_delay_20': 'CueTwenty',
       'y3_floor_n1_r2': 'Floor', 'y3_wall_n1_r1': 'Wall', 'y3b2_wall': 'BWall', 'y3_odour_n1_r1': 'Odour',
       'y3b2_odour': 'BOdour', 'y3_vision_patch': 'Vision'}
M6 = ('matched_texture', 'matched_odour', 'matched_path_integration', 'matched_doorway_cue', 'matched_none')


def by_world(table: list[dict]) -> dict:
    out = {r['world']: r for r in table}
    if len(out) != len(table):
        raise ValueError('a world is repeated in an ideal table')
    return out


# ---------------------------------------------------------------- 1. the ideal-referenced ratio, all worlds
def ideal_ratio(T: Table, I: Inputs):
    ten, m6 = I.json('ideal_table_10world.json'), I.json('ideal_table_m6.json')
    w10, w6 = by_world(ten['table']), by_world(m6['table'])
    if set(w10) != set(TEN) or set(w6) != set(M6):
        raise ValueError('the world lists of the ideal tables changed')
    ns = {r['n'] for r in ten['table']}
    n6 = {r['n'] for r in m6['table']}
    if len(ns) != 1 or len(n6) != 1:
        raise ValueError('networks per world differ')
    src = 'ideal_table_10world.json'
    T.add('RtNNets', ns.pop(), 1, REG, src, 'table[*].n (equal in all worlds)', 'networks per world, 10-world table', '{:.0f}')
    T.add('RtNWorldsTen', len(w10), 1, REG, src, 'len(table)', 'worlds in the 10-world table', '{:.0f}')
    T.add('RtNNetsMsix', n6.pop(), 1, REG, 'ideal_table_m6.json', 'table[*].n (equal in all worlds)', 'networks per M6 world', '{:.0f}')
    T.add('RtNWorldsMsix', len(w6), 1, REG, 'ideal_table_m6.json', 'len(table)', 'worlds in the M6 table', '{:.0f}')
    for w, tag in TEN.items():
        r = w10[w]
        T.add(f'RtRho{tag}', r['rho_at_median'], r['n'], REG, src, f'table[{w}].rho_at_median', f'ideal-referenced ratio at the required median lag, {w}, median of networks')
        T.add(f'RtRho{tag}Min', r['rho_at_median_min'], r['n'], REG, src, f'table[{w}].rho_at_median_min', f'same, minimum over networks, {w}')
        T.add(f'RtRho{tag}Max', r['rho_at_median_max'], r['n'], REG, src, f'table[{w}].rho_at_median_max', f'same, maximum over networks, {w}')
        T.add(f'RtLag{tag}', r['required_median'], r['n'], REG, src, f'table[{w}].required_median', f'required median lag (steps), {w}', '{:.0f}')
        T.add(f'RtLagNinety{tag}', r['required_p90'], r['n'], REG, src, f'table[{w}].required_p90', f'required 90th-percentile lag (steps), {w}', '{:.0f}')
    for w in ('y3_wall_n1_r1', 'y3_odour_n1_r1'):
        T.add(f'RtLhalf{TEN[w]}', w10[w]['L_half'], w10[w]['n'], REG, src, f'table[{w}].L_half', f'lag at which the ratio first falls below 0.5, {w}', '{:.1f}')
    pn = ten['per_network']
    step0 = {w: [r['rho_at_median'] for r in pn if r['world'] == w and r['step'] == '0'] for w in w10}
    step8 = {w: [r['rho_at_median'] for r in pn if r['world'] == w and r['step'] == '80000'] for w in w10}
    if any(len(step0[w]) != len(step8[w]) or not step0[w] for w in w10):
        raise ValueError('untrained and trained networks differ in number in a world')
    unt = [x for w in w10 for x in step0[w]]
    T.add('RtUntrainedMin', min(unt), len(unt), REG, src, "min over per_network[step '0'].rho_at_median", 'untrained ratio, smallest of the single untrained networks (all 10 worlds)', '{:.3f}')
    T.add('RtUntrainedMax', max(unt), len(unt), REG, src, "max over per_network[step '0'].rho_at_median", 'untrained ratio, largest of the single untrained networks (all 10 worlds)', '{:.3f}')
    T.add('RtUntrainedPerWorld', len(step0[next(iter(w10))]), len(w10), REG, src, "count of per_network[step '0'] rows in one world", 'untrained networks per world', '{:.0f}')
    sep = [w for w in w10 if min(step8[w]) > max(step0[w])]
    T.add('RtUntSeparated', len(sep), len(w10), REG, src, 'worlds where the smallest trained network exceeds the largest untrained network', 'worlds in which the trained and untrained ranges do not overlap', '{:.0f}')
    for w, tag in (('y3_odour_n1_r1', 'Odour'), ('y3b2_odour', 'BOdour'), ('y3_vision_patch', 'Vision')):
        assert w not in sep
        for k, v in (('UntLo', min(step0[w])), ('UntHi', max(step0[w])), ('TrLo', min(step8[w])), ('TrHi', max(step8[w]))):
            T.add(f'RtUnt{tag}{k}', v, len(step0[w]), REG, src, f"per_network[{w}] min or max by step", f'{w}: {k} (untrained or trained single-network ratio range)', '{:.3f}')
    med6 = [r['rho_at_median'] for r in m6['table']]
    T.add('RtRhoMsixMin', min(med6), len(med6), REG, 'ideal_table_m6.json', 'min over table[*].rho_at_median', 'M6 ratio, smallest world median', '{:.3f}')
    T.add('RtRhoMsixMax', max(med6), len(med6), REG, 'ideal_table_m6.json', 'max over table[*].rho_at_median', 'M6 ratio, largest world median', '{:.3f}')
    reg6 = I.json('m6_registration.json')['not_scored']
    assert 'matched_junction' in reg6 and 'matched_junction' not in w6
    T.txt('RtMsixNotScored', 'matched_junction', 'm6_registration.json not_scored names matched_junction; the M6 ideal table and value_all.csv have no row for it')
    pn6 = m6['per_network']
    if any(r['rho_curve'][0][0] != 1.0 for r in pn6):
        raise ValueError('the first ratio bin of an M6 network is not lag 1')
    T.add('RtRhoMsixNetMax', max(r['rho_at_median'] for r in pn6), len(pn6), REG, 'ideal_table_m6.json', 'max over per_network[*].rho_at_median', 'M6 ratio at the required median lag, largest network', '{:.3f}')
    T.add('RtRhoMsixLagOne', max(r['rho_curve'][0][1] for r in pn6), len(pn6), REG, 'ideal_table_m6.json', 'max over per_network[*].rho_curve[0][1] (lag 1)', 'M6 ratio at lag 1, largest network', '{:.3f}')
    fi = [r['F_ideal_at_median'] for r in m6['table']]
    T.add('RtFidealMsixMin', min(fi), len(fi), REG, 'ideal_table_m6.json', 'min over table[*].F_ideal_at_median', 'M6 ideal switch at the required median lag, smallest', '{:.3f}')
    T.add('RtFidealMsixMax', max(fi), len(fi), REG, 'ideal_table_m6.json', 'max over table[*].F_ideal_at_median', 'M6 ideal switch at the required median lag, largest', '{:.3f}')
    T.add('RtBarHold', 0.8, 1, REG, 'ideal_registration.json', 'bars["holds like the ideal"]', 'registered upper class bar (uncalibrated)', '{:.1f}')
    T.add('RtBarPartial', 0.3, 1, REG, 'ideal_registration.json', 'bars["partial"]', 'registered lower class bar (uncalibrated)', '{:.1f}')
    reg = I.json('ideal_registration.json')['bars']
    if '>= 0.8' not in reg['holds like the ideal'] or '0.3 <=' not in reg['partial']:
        raise ValueError('the registered bars changed; update RtBarHold and RtBarPartial')
    return w10


# ---------------------------------------------------------------- 2. the registered calibration of the switch, and the planted reading
def calibration(T: Table, I: Inputs, w10: dict):
    cal = I.json('calibration_bars.json')
    src = 'calibration_bars.json'
    rows = {r['condition']: r for r in cal['rows']}
    if cal['tag'] != 'y3_wall_n1_r1' or set(rows) != {'Tinf', 'T3', 'T10', 'T30', 'T0'}:
        raise ValueError('the calibration file changed')
    passed = [c for c, r in rows.items() if r['passed']]
    T.add('RtCalConds', len(rows), 1, REG, src, 'len(rows)', 'planted conditions in the registered calibration', '{:.0f}')
    T.add('RtCalPassed', len(passed), len(rows), REG, src, 'count(rows[*].passed)', 'conditions that passed their bar', '{:.0f}')
    T.add('RtCalFailed', len(rows) - len(passed), len(rows), REG, src, 'count(not rows[*].passed)', 'conditions that failed their bar', '{:.0f}')
    T.add('RtCalPerfectMedian', rows['Tinf']['median_F'], 1, REG, src, 'rows[Tinf].median_F', 'switch of the planted perfect hold, median over lags', '{:.2f}')
    T.add('RtCalPerfectBarLo', 0.8, 1, REG, src, 'rows[Tinf].bar', 'bar for the perfect hold, lower end', '{:.1f}')
    T.add('RtCalPerfectBarHi', 1.25, 1, REG, src, 'rows[Tinf].bar', 'bar for the perfect hold, upper end', '{:.2f}')
    if 'median F in [0.8, 1.25]' not in rows['Tinf']['bar']:
        raise ValueError('the perfect-hold bar changed')
    tol = {re.search(r'within (\d+)%', rows[c]['bar']).group(1) for c in ('T3', 'T10', 'T30')}
    if len(tol) != 1:
        raise ValueError('the half-life bars of the finite conditions differ')
    T.add('RtCalTol', tol.pop(), 1, REG, src, 'rows[T3, T10, T30].bar', 'registered tolerance of the read half-life (percent)', '{:.0f}')
    for c, tag in (('T3', 'Three'), ('T10', 'Ten'), ('T30', 'Thirty')):
        T.add(f'RtCalT{tag}', rows[c]['T'], 1, REG, src, f'rows[{c}].T', 'planted half-life T of the condition', '{:.0f}')
        T.add(f'RtCalMeasured{tag}', rows[c]['F_T_rel'], 1, REG, src, f'rows[{c}].F_T_rel', f'half-life read from the switch, planted T = {rows[c]["T"]:.0f}', '{:.1f}')
        T.add(f'RtCalKnown{tag}', rows[c]['known_T_rel'], 1, REG, src, f'rows[{c}].known_T_rel', f'half-life the bar expects, planted T = {rows[c]["T"]:.0f}', '{:.0f}')
    # post hoc: ratio of the planted switch to the planted perfect switch, at the required median lag of y3_wall (as ideal_ratio does)
    lag = w10['y3_wall_n1_r1']['required_median']
    for c, tag in (('T3', 'Three'), ('T10', 'Ten'), ('T30', 'Thirty')):
        T.add(f'RtPlantedRho{tag}', planted_ratio(rows, c, lag), 1, POST, src,
              f'np.interp({lag}, lags, F_curve[{c}] / F_curve[Tinf])', f'ratio of planted switch to planted perfect switch at lag {lag}, y3_wall, one network per condition')


def planted_ratio(rows: dict, cond: str, lag: float) -> float:
    """Ratio of the switch of a planted condition to the switch of the planted perfect hold, per lag bin, read at lag
    by linear interpolation between bins (ideal_ratio.py reads a network's ratio curve with latch.f_at, the same rule)."""
    inf = np.array(rows['Tinf']['F_curve'], float)
    f = np.array(rows[cond]['F_curve'], float)
    if not np.allclose(f[:, 0], inf[:, 0]):
        raise ValueError('lag bins differ between planted conditions')
    return float(np.interp(lag, f[:, 0], f[:, 1] / inf[:, 1]))


# ---------------------------------------------------------------- 3. test 3 (registered)
def test_three(T: Table, I: Inputs):
    d = I.json('test3_summary_both.json')
    src = 'test3_summary_both.json'
    j, nn = d['matched_junction'], d['matched_none']
    for k in ('paired_drop_difference', 'step0_difference'):
        if len(j[k]) != j['n']:
            raise ValueError(f'{k} length differs from n')
    T.add('RtThreeN', j['n'], j['n'], REG, src, 'matched_junction.n', 'paired networks per world (integrator and yoked), test 3', '{:.0f}')
    T.add('RtThreePos', j['n_positive'], j['n'], REG, src, 'matched_junction.n_positive', 'pairs with a positive paired drop difference', '{:.0f}')
    T.add('RtThreeP', j['sign_test_p'], j['n'], REG, src, 'matched_junction.sign_test_p', 'one-sided sign test p, registered primary', '{:.4f}')
    T.add('RtThreeMed', j['median_difference'], j['n'], REG, src, 'matched_junction.median_difference', 'median paired drop difference', '{:.3f}')
    T.add('RtThreeMedLo', j['bootstrap_95'][0], j['n'], REG, src, 'matched_junction.bootstrap_95[0]', 'median paired drop difference, bootstrap 95% lower', '{:.4f}')
    T.add('RtThreeMedHi', j['bootstrap_95'][1], j['n'], REG, src, 'matched_junction.bootstrap_95[1]', 'median paired drop difference, bootstrap 95% upper', '{:.4f}')
    T.add('RtThreeCi', 95 if len(j['bootstrap_95']) == 2 else 0, 1, REG, src, 'key bootstrap_95', 'confidence level of the bootstrap intervals (percent)', '{:.0f}')
    T.add('RtThreeStart', j['step0_difference_median'], j['n'], REG, src, 'matched_junction.step0_difference_median', 'median step-0 difference in r, integrator minus yoked', '{:.4f}')
    T.add('RtThreeStartLo', j['step0_difference_bootstrap_95'][0], j['n'], REG, src, 'matched_junction.step0_difference_bootstrap_95[0]', 'step-0 difference, bootstrap 95% lower', '{:.4f}')
    T.add('RtThreeStartHi', j['step0_difference_bootstrap_95'][1], j['n'], REG, src, 'matched_junction.step0_difference_bootstrap_95[1]', 'step-0 difference, bootstrap 95% upper', '{:.4f}')
    r = np.corrcoef(j['paired_drop_difference'], j['step0_difference'])[0, 1]
    T.add('RtThreeTrack', r, j['n'], POST, src, 'pearson(paired_drop_difference, step0_difference)', 'correlation of the paired drop difference with the step-0 difference over pairs, matched_junction', '{:.2f}')
    T.add('RtThreeFinalInt', j['final_r']['integrator']['median'], j['n'], REG, src, 'matched_junction.final_r.integrator.median', 'final r, integrator arm, median', '{:.3f}')
    T.add('RtThreeFinalYok', j['final_r']['yoked']['median'], j['n'], REG, src, 'matched_junction.final_r.yoked.median', 'final r, yoked arm, median', '{:.3f}')
    T.add('RtThreeRoomStartInt', j['room_decode']['integrator']['0'], j['n'], REG, src, 'matched_junction.room_decode.integrator["0"]', 'room decoding accuracy at step 0, integrator arm', '{:.3f}')
    T.add('RtThreeRoomEndInt', j['room_decode']['integrator']['final'], j['n'], REG, src, 'matched_junction.room_decode.integrator.final', 'room decoding accuracy at the end, integrator arm', '{:.3f}')
    T.add('RtThreeRoomEndYok', j['room_decode']['yoked']['final'], j['n'], REG, src, 'matched_junction.room_decode.yoked.final', 'room decoding accuracy at the end, yoked arm', '{:.3f}')
    for a, tag in (('integrator', 'Int'), ('yoked', 'Yok')):
        T.add(f'RtThreeStepZero{tag}', j['step0_r'][a]['median'], j['n'], REG, src, f'matched_junction.step0_r.{a}.median', f'median between-room r at step 0, {a} arm (registered descriptive)', '{:.3f}')
    T.add('RtThreeRoomStartYok', j['room_decode']['yoked']['0'], j['n'], REG, src, 'matched_junction.room_decode.yoked["0"]', 'room decoding accuracy at step 0, yoked arm (registered descriptive)', '{:.3f}')
    T.add('RtThreeFinalDiff', j['final_r']['integrator']['median'] - j['final_r']['yoked']['median'], j['n'], REG, src, 'final_r.integrator.median - final_r.yoked.median', 'final r, integrator minus yoked (medians)', '{:.4f}')
    T.add('RtThreeNonePos', nn['n_positive'], nn['n'], REG, src, 'matched_none.n_positive', 'pairs with a positive difference, matched_none', '{:.0f}')
    T.add('RtThreeNoneP', nn['sign_test_p'], nn['n'], REG, src, 'matched_none.sign_test_p', 'sign test p, matched_none', '{:.3f}')
    T.add('RtThreeNoneRoomEnd', nn['room_decode']['integrator']['final'], nn['n'], REG, src, 'matched_none.room_decode.integrator.final', 'room decoding accuracy at the end, integrator arm, matched_none', '{:.3f}')
    gate = I.json('gate_v2.json')
    for w, tag in (('matched_junction', 'Junction'), ('matched_none', 'None')):
        a = gate[w]['memoryless_room_information']['absolute']['integrator']
        T.add(f'RtGate{tag}', a['accuracy'], a['n_test_steps'], REG, 'gate_v2.json', f'{w}.memoryless_room_information.absolute.integrator.accuracy', f'room decoding from the absolute-position integrator alone, {w}', '{:.3f}')
        rel = gate[w]['memoryless_room_information']['relative']['integrator']
        T.add(f'RtGateRel{tag}', rel['accuracy'], rel['n_test_steps'], REG, 'gate_v2.json', f'{w}.memoryless_room_information.relative.integrator.accuracy', f'room decoding from the displacement-from-start reading alone (the reading not used), {w}', '{:.3f}')
        T.add(f'RtGateRel{tag}Chance', rel['chance'], rel['n_test_steps'], REG, 'gate_v2.json', f'{w}.memoryless_room_information.relative.integrator.chance', f'chance level of that decoding, {w}', '{:.3f}')
        T.add(f'RtGate{tag}Chance', a['chance'], a['n_test_steps'], REG, 'gate_v2.json', f'{w}.memoryless_room_information.absolute.integrator.chance', f'chance level of that decoding, {w}', '{:.3f}')
    T.txt('RtThreeVerdict', 'passes' if j['primary_pass'] else 'fails', 'registered primary by its letter, matched_junction')


# ---------------------------------------------------------------- 4. GRU: registered S* primary, and the ratio
def gru(T: Table, I: Inputs, orig: dict):
    g = I.json('gru_primary.json')
    p = g['primary']
    src = 'gru_primary.json'
    pw = p['per_world']
    T.add('RtGruNWorlds', len(pw), 1, REG, src, 'len(primary.per_world)', 'worlds in the GRU control', '{:.0f}')
    T.add('RtGruNUsed', p['n_worlds'], 1, REG, src, 'primary.n_worlds', 'worlds with at least two above-limit networks per cell', '{:.0f}')
    T.add('RtGruSeeds', g['n_gru'] / len(pw), g['n_gru'], REG, src, 'n_gru / len(primary.per_world)', 'GRU networks per world in the registered primary', '{:.0f}')
    T.add('RtGruNNets', g['n_gru'], g['n_gru'], REG, src, 'n_gru', 'GRU networks', '{:.0f}')
    T.add('RtGruNTanh', g['n_tanh'], g['n_tanh'], REG, src, 'n_tanh', 'tanh networks', '{:.0f}')
    T.add('RtGruAboveGru', sum(v['n_above_gru'] for v in pw.values()), g['n_gru'], REG, src, 'sum(per_world[*].n_above_gru)', 'GRU networks above the detection limit', '{:.0f}')
    T.add('RtGruAboveTanh', sum(v['n_above_tanh'] for v in pw.values()), g['n_tanh'], REG, src, 'sum(per_world[*].n_above_tanh)', 'tanh networks above the detection limit', '{:.0f}')
    T.add('RtGruSlope', p['slope'], p['n_worlds'], REG, src, 'primary.slope', 'cell by delay slope on above-limit log10 S*', '{:+.3f}')
    T.add('RtGruSlopeLo', p['ci95'][0], p['n_worlds'], REG, src, 'primary.ci95[0]', 'slope interval lower end', '{:.3f}')
    T.add('RtGruSlopeHi', p['ci95'][1], p['n_worlds'], REG, src, 'primary.ci95[1]', 'slope interval upper end', '{:.3f}')
    T.add('RtGruDf', p['df'], p['n_worlds'], REG, src, 'primary.df', 'degrees of freedom of the slope', '{:.0f}')
    T.txt('RtGruVerdict', p['verdict'], 'registered verdict text of the S* primary')
    t = by_world(I.json('ideal_table_gru.json')['table'])
    srcr = 'ideal_table_gru.json'
    for w in ('y3_wall_n1_r1', 'y3_odour_n1_r1', 'y3_vision_patch'):
        tag = TEN[w]
        r = t[w]
        T.add(f'RtGruRho{tag}', r['rho_at_median'], r['n'], EXP, srcr, f'table[{w}].rho_at_median', f'GRU ratio at the required median lag, {w}')
        T.add(f'RtGruRho{tag}Min', r['rho_at_median_min'], r['n'], EXP, srcr, f'table[{w}].rho_at_median_min', f'GRU ratio minimum, {w}')
        T.add(f'RtGruRho{tag}Max', r['rho_at_median_max'], r['n'], EXP, srcr, f'table[{w}].rho_at_median_max', f'GRU ratio maximum, {w}')
    for w in ('y3_wall_n1_r1', 'y3_odour_n1_r1'):
        T.add(f'RtGruLhalf{TEN[w]}', t[w]['L_half'], t[w]['n'], EXP, srcr, f'table[{w}].L_half', f'GRU lag at which the ratio falls below 0.5, {w}', '{:.1f}')
    T.add('RtGruNCell', t['y3_wall_n1_r1']['n'], t['y3_wall_n1_r1']['n'], EXP, srcr, 'table[y3_wall_n1_r1].n', 'GRU networks per world in the ratio table', '{:.0f}')
    vis = sorted((r for r in I.json('ideal_table_gru.json')['per_network'] if r['world'] == 'y3_vision_patch'), key=lambda r: int(r['seed']))
    if any(r['rho_curve'][0][0] != 1.0 for r in vis):
        raise ValueError('the first GRU vision bin is not lag 1')
    for r, tag in zip(vis, ('A', 'B', 'C')):
        T.add(f'RtGruVisionLagOne{tag}', r['rho_curve'][0][1], 1, EXP, srcr, f'per_network[y3_vision_patch, seed {r["seed"]}].rho_curve[0][1]', f'GRU vision ratio at lag 1, seed {r["seed"]}', '{:.3f}')
    for w, tag in (('y3_wall_n1_r1', 'Wall'), ('y3_odour_n1_r1', 'Odour')):
        T.add(f'RtGruD{tag}', pw[w]['d'], pw[w]['n_above_gru'], REG, src, f'primary.per_world[{w}].d', f'GRU minus tanh mean above-limit log10 S*, {w}', '{:+.3f}')
    T.add('RtGruVisionOrig', orig['y3_vision_patch']['rho_at_median'], orig['y3_vision_patch']['n'], REG, 'ideal_table_arm_orig.json', 'table[y3_vision_patch].rho_at_median', 'tanh ratio, y3_vision_patch')


# ---------------------------------------------------------------- 5. loss arms L and E: ratio and the registered threshold rule
def arms(T: Table, I: Inputs):
    o, l, e = (by_world(I.json(f'ideal_table_arm_{k}.json')['table']) for k in ('orig', 'L', 'E'))
    ev = {(r['arm'], r['world']): r for r in I.csv('effective_value.csv')}
    am = I.json('arms_registration_amendment1.json')['prediction_value_account']
    if '>= 1.6' not in am['arm_L'] or '>= 0.1' not in am['arm_L'] or 'within 0.1' not in am['arm_E']:
        raise ValueError('the registered arm rule changed; update RtArmThreshold and RtArmRise')
    T.add('RtArmThreshold', 1.6, 1, REG, 'arms_registration_amendment1.json', 'prediction_value_account.arm_L', 'registered threshold on the effective value p90', '{:.1f}')
    T.add('RtArmRise', 0.1, 1, REG, 'arms_registration_amendment1.json', 'prediction_value_account.arm_L', 'registered rise in the ratio above the threshold', '{:.1f}')
    n = o['y3_wall_n1_r1']['n']
    T.add('RtArmN', n, n, REG, 'ideal_table_arm_orig.json', 'table[y3_wall_n1_r1].n', 'networks per arm and world', '{:.0f}')
    for w in ('y3_wall_n1_r1', 'y3_odour_n1_r1'):
        tag = TEN[w]
        for arm, tb in (('Orig', o), ('L', l)):
            r = tb[w]
            T.add(f'RtArm{arm}{tag}', r['rho_at_median'], r['n'], REG, f'ideal_table_arm_{"orig" if arm == "Orig" else arm}.json', f'table[{w}].rho_at_median', f'ratio, arm {arm}, {w}')
            T.add(f'RtArm{arm}{tag}Min', r['rho_at_median_min'], r['n'], REG, f'ideal_table_arm_{"orig" if arm == "Orig" else arm}.json', f'table[{w}].rho_at_median_min', f'ratio minimum, arm {arm}, {w}')
            T.add(f'RtArm{arm}{tag}Max', r['rho_at_median_max'], r['n'], REG, f'ideal_table_arm_{"orig" if arm == "Orig" else arm}.json', f'table[{w}].rho_at_median_max', f'ratio maximum, arm {arm}, {w}')
            T.add(f'RtArm{arm}Lhalf{tag}', r['L_half'], r['n'], REG, f'ideal_table_arm_{"orig" if arm == "Orig" else arm}.json', f'table[{w}].L_half', f'lag at which the ratio falls below 0.5, arm {arm}, {w}', '{:.1f}')
        T.add(f'RtArmRise{tag}', l[w]['rho_at_median'] - o[w]['rho_at_median'], n, REG, 'ideal_table_arm_L.json', f'table[{w}].rho_at_median (L) - (orig)', f'rise of the ratio under arm L, {w}')
        T.add(f'RtArmEff{tag}Orig', float(ev[('original', w)]['p90']), n, REG, 'effective_value.csv', f'original,{w}.p90', f'effective value p90, original, {w}')
        T.add(f'RtArmEff{tag}L', float(ev[('L', w)]['p90']), n, REG, 'effective_value.csv', f'L,{w}.p90', f'effective value p90, arm L, {w}')
        T.add(f'RtArmEffFold{tag}', float(ev[('L', w)]['p90']) / float(ev[('original', w)]['p90']), n, REG, 'effective_value.csv', f'L.p90 / original.p90, {w}', f'fold change of the effective value p90 under arm L, {w}', '{:.0f}')
    w = 'y3_wall_n1_r1'
    T.add('RtArmEWall', e[w]['rho_at_median'], e[w]['n'], REG, 'ideal_table_arm_E.json', f'table[{w}].rho_at_median', 'ratio, arm E, y3_wall')
    T.add('RtArmEWallMin', e[w]['rho_at_median_min'], e[w]['n'], REG, 'ideal_table_arm_E.json', f'table[{w}].rho_at_median_min', 'ratio minimum, arm E, y3_wall')
    T.add('RtArmEWallMax', e[w]['rho_at_median_max'], e[w]['n'], REG, 'ideal_table_arm_E.json', f'table[{w}].rho_at_median_max', 'ratio maximum, arm E, y3_wall')
    T.add('RtArmEFall', o[w]['rho_at_median'] - e[w]['rho_at_median'], e[w]['n'], REG, 'ideal_table_arm_E.json', 'table[y3_wall].rho_at_median (orig) - (E)', 'fall of the ratio under arm E, y3_wall')
    T.add('RtArmEEffWall', float(ev[('E', w)]['p90']), e[w]['n'], REG, 'effective_value.csv', 'E,y3_wall.p90', 'effective value p90, arm E, y3_wall')
    wo = 'y3_odour_n1_r1'
    if not o[wo]['rho_at_median_max'] < l[wo]['rho_at_median_min']:
        raise ValueError('network ranges of the original and arm L overlap in y3_odour; the text says they do not')
    if not (e[w]['rho_at_median_max'] < o[w]['rho_at_median_min'] < o[w]['rho_at_median_max'] < l[w]['rho_at_median_min']):
        raise ValueError('network ranges of arms E, original and L overlap in y3_wall; the text says they do not')


# ---------------------------------------------------------------- 6. the registered decoding test of the loss arms
def loss_arms(T: Table, I: Inputs):
    d = I.json('loss_arms_registered_stats.json')
    src = 'loss_arms_registered_stats.json'
    for k, q in (('D_O', 'RtLaDO'), ('D_L', 'RtLaDL'), ('Delta', 'RtLaDelta'), ('D_O_minus_D_E', 'RtLaDOE')):
        s = d[k]
        interval(T, q, s, s['n'], REG, src, k, f'{k}, 90% t-interval', lo='lo90', hi='hi90', fmt='{:.4f}')
    T.add('RtLaCi', 90 if ('lo90' in d['D_O'] and 'hi90' in d['D_O']) else 0, 1, REG, src, 'keys lo90 and hi90 of D_O', 'confidence level of the loss-arm t-intervals (percent)', '{:.0f}')
    T.add('RtLaDf', d['D_O']['df'], d['D_O']['n'], REG, src, 'D_O.df', 'degrees of freedom of the loss-arm t-intervals', '{:.0f}')
    T.add('RtLaSeeds', d['D_O']['n'], d['D_O']['n'], REG, src, 'D_O.n', 'seeds (paired networks) in the loss-arm test', '{:.0f}')
    T.add('RtLaNOrig', d['counts']['orig_trained'], d['counts']['orig_trained'], REG, src, 'counts.orig_trained', 'original networks scored', '{:.0f}')
    T.add('RtLaNL', d['counts']['L_trained'], d['counts']['L_trained'], REG, src, 'counts.L_trained', 'arm L networks scored', '{:.0f}')
    T.add('RtLaNE', d['counts']['E_trained'], d['counts']['E_trained'], REG, src, 'counts.E_trained', 'arm E networks scored', '{:.0f}')
    T.add('RtLaMargin', d['margin'], 1, REG, src, 'margin', 'registered margin', '{:.2f}')
    T.txt('RtLaVerdict', d['decision']['verdict'], 'registered verdict word of the loss-arm test')


# ---------------------------------------------------------------- 7. extended training
def extended(T: Table, I: Inputs):
    d = I.json('extended_score.json')
    src = 'extended_score.json'
    nets = d['networks']
    T.add('RtExtIdentity', max(x['identity_80000_abs_diff'] for x in nets), len(nets), REG, src, 'max(networks[*].identity_80000_abs_diff)', 'largest absolute difference between a continued run and its parent at 80,000 updates', '{:.1f}')
    T.add('RtExtCi', 95 if len(d['delta_6']['ci95']) == 2 else 0, 1, REG, src, 'key ci95 of delta_6', 'confidence level of the extended-training t-intervals (percent)', '{:.0f}')
    mid = sorted(int(k) for k in wm_keys(d))[1]
    T.add('RtExtMid', mid, 1, REG, src, 'keys of world_means[wall] (second checkpoint)', 'intermediate checkpoint (updates)', '{:,.0f}')
    T.add('RtExtN', len(nets), len(nets), REG, src, 'len(networks)', 'continued networks', '{:.0f}')
    wm = d['world_means']
    for w in ('y3_wall_n1_r1', 'y3_odour_n1_r1'):
        tag = TEN[w]
        n = sum(1 for x in nets if x['world'] == w)
        for ck, ct in (('80000', 'A'), ('160000', 'B'), ('320000', 'C')):
            T.add(f'RtExt{tag}{ct}', wm[w][ck], n, REG, src, f'world_means[{w}][{ck}]', f'ratio at {ck} updates, {w}, mean of networks')
        dm = wm[w]['delta_mean_df2']
        T.add(f'RtExt{tag}Delta', dm[0], n, REG, src, f'world_means[{w}].delta_mean_df2[0]', f'rise from 80,000 to 320,000 updates, {w}')
        T.add(f'RtExt{tag}DeltaLo', dm[1], n, REG, src, f'world_means[{w}].delta_mean_df2[1]', f'rise, {w}, 95% t-interval lower', '{:.3f}')
        T.add(f'RtExt{tag}DeltaHi', dm[2], n, REG, src, f'world_means[{w}].delta_mean_df2[2]', f'rise, {w}, 95% t-interval upper', '{:.3f}')
        T.add(f'RtExtNPer{tag}', n, n, REG, src, f'count(networks[world={w}])', f'networks of {w}', '{:.0f}')
    T.add('RtExtAll', d['delta_6']['mean'], len(nets), REG, src, 'delta_6.mean', 'rise from 80,000 to 320,000 updates, all continued networks')
    T.add('RtExtAllLo', d['delta_6']['ci95'][0], len(nets), REG, src, 'delta_6.ci95[0]', 'rise, 95% t-interval lower')
    T.add('RtExtAllHi', d['delta_6']['ci95'][1], len(nets), REG, src, 'delta_6.ci95[1]', 'rise, 95% t-interval upper')
    od = [x for x in nets if x['world'] == 'y3_odour_n1_r1']
    T.add('RtExtOdourFall', sum(x['rho_320000'] < x['rho_160000'] for x in od), len(od), REG, src, 'count(odour networks with rho_320000 < rho_160000)', 'odour networks whose ratio falls from 160,000 to 320,000 updates', '{:.0f}')
    T.add('RtExtWallRise', sum(x['rho_80000'] < x['rho_160000'] < x['rho_320000'] for x in nets if x['world'] == 'y3_wall_n1_r1'),
          sum(x['world'] == 'y3_wall_n1_r1' for x in nets), REG, src, 'count(wall networks with rho_80000 < rho_160000 < rho_320000)', 'wall networks whose ratio rises at both steps', '{:.0f}')
    T.add('RtExtBar', 0.3, 1, REG, src, 'readings: world_mean_320k_above_0_3', 'registered level for the plateau reading', '{:.1f}')
    T.txt('RtExtPlateau', 'true' if d['readings']['finite_training_plateau'] else 'false', 'registered reading: finite-training plateau')
    T.txt('RtExtFloor', 'true' if d['readings']['equilibrium_floor'] else 'false', 'registered reading: equilibrium floor')
    T.txt('RtExtOdourMonotone', 'true' if d['world_means_monotone']['y3_odour_n1_r1'] else 'false', 'registered monotone clause, odour')


def wm_keys(d):
    return [k for k in d['world_means']['y3_wall_n1_r1'] if k.isdigit()]


# ---------------------------------------------------------------- 8. prediction horizon
def horizon(T: Table, I: Inputs):
    d = I.json('horizon_tests.json')
    src = 'horizon_tests.json'
    fr, orig, fx = d['primary|k5'], d['primary|k5orig'], d['fixed_lag|k5']
    T.add('RtHorPFresh', fr['p_one_sided'], 1, REG, src, 'primary|k5.p_one_sided', 'registered stratified Jonckheere-Terpstra p, fresh k = 5 arm', '{:.3f}')
    T.add('RtHorPOrig', orig['p_one_sided'], 1, REG, src, 'primary|k5orig.p_one_sided', 'same, original k = 5 networks', '{:.3f}')
    n = int(sum(sum(v['n']) for v in fx['per_world'].values()))
    T.add('RtHorN', n, n, REG, src, 'sum(fixed_lag|k5.per_world[*].n)', 'networks in the three-horizon comparison', '{:.0f}')
    T.add('RtHorNCell', fx['per_world']['y3_wall_n1_r1']['n'][0], 1, REG, src, 'fixed_lag|k5.per_world[wall].n[0]', 'networks per horizon and world', '{:.0f}')
    T.add('RtHorPFixed', fx['p_one_sided'], n, POST, src, 'fixed_lag|k5.p_one_sided', 'stratified JT p of the fixed-lag secondary', '{:.4f}')
    T.txt('RtHorFixedOutcome', fx['outcome'].split(':')[0], "registered outcome word of the fixed-lag secondary (horizon_tests.json fixed_lag|k5.outcome, text before the colon)")
    T.txt('RtHorFixedOrdering', 'holds' if fx['ordering_in_every_world'] else 'fails', 'ordering k=1 < k=5 < k=20 in every world mean, fixed-lag secondary')
    T.add('RtHorPFixedWall', fx['per_world']['y3_wall_n1_r1']['p_one_sided'], 1, POST, src, 'fixed_lag|k5.per_world[wall].p_one_sided', 'fixed-lag JT p, wall alone', '{:.3f}')
    T.add('RtHorPFixedOdour', fx['per_world']['y3_odour_n1_r1']['p_one_sided'], 1, POST, src, 'fixed_lag|k5.per_world[odour].p_one_sided', 'fixed-lag JT p, odour alone', '{:.3f}')
    for w, tag in (('y3_wall_n1_r1', 'Wall'), ('y3_odour_n1_r1', 'Odour')):
        for k, kt in (('1', 'One'), ('5', 'Five'), ('20', 'Twenty')):
            T.add(f'RtHorFix{tag}{kt}', fx['per_world'][w]['means'][k], 3, POST, src, f'fixed_lag|k5.per_world[{w}].means[{k}]', f'ratio at the fixed lag, k = {k}, {w}, mean of networks')
        T.add(f'RtHorFirst{tag}', fr['per_world'][w]['means']['1'], 3, REG, src, f'primary|k5.per_world[{w}].means[1]', f'ratio at the own required lag, k = 1, {w}')
    a3 = json.loads((PRED / 'T_horizon_amendment3.json').read_text())['amendment']
    q = a3['secondary_fixed_lag']['quantity']
    lw, lo_ = re.search(r'wall lag (\d+)', q), re.search(r'odour lag (\d+)', q)
    if not (lw and lo_):
        raise ValueError('T_horizon_amendment3.json does not name the fixed lags')
    lk1 = re.search(r'wall: (\d+) at k = 1', a3['reason'])
    if not lk1:
        raise ValueError('T_horizon_amendment3.json does not state the wall lag at k = 1')
    T.add('RtHorLagOne', lk1.group(1), 1, POST, 'horizon_tests.json', 'T_horizon_amendment3.json: amendment.reason', 'required median lag of the wall world at k = 1 (steps)', '{:.0f}')
    T.add('RtHorFixedLagWall', lw.group(1), 1, POST, 'horizon_tests.json', 'T_horizon_amendment3.json: amendment.secondary_fixed_lag.quantity', 'fixed lag, wall (steps)', '{:.0f}')
    T.add('RtHorFixedLagOdour', lo_.group(1), 1, POST, 'horizon_tests.json', 'T_horizon_amendment3.json: amendment.secondary_fixed_lag.quantity', 'fixed lag, odour (steps)', '{:.0f}')
    T.txt('RtHorOrdering', 'true' if fx['ordering_in_every_world'] else 'false', 'ordering k1 < k5 < k20 holds in every world mean, fixed lag')


# ---------------------------------------------------------------- 9. the cross-world value association (post hoc)
def value(T: Table, I: Inputs):
    rows = I.csv('value_all.csv')
    src = 'value_all.csv'
    n = len(rows)
    mv = np.array([float(r['mean_V']) for r in rows])
    rho = np.array([float(r['rho_at_median']) for r in rows])
    sp = stats.spearmanr(mv, rho)
    T.add('RtValN', n, n, POST, src, 'len(rows)', 'worlds in the value association', '{:.0f}')
    T.add('RtValSpearman', sp.statistic, n, POST, src, 'spearmanr(mean_V, rho_at_median).statistic', 'Spearman rank correlation of mean V with the ratio, worlds not independent; no p-value used', '{:.2f}')
    order = np.argsort(rho)[::-1]
    gaps = rho[order][:-1] - rho[order][1:]
    k = int(np.argmax(gaps)) + 1                      # split the ranked ratios at their largest gap; no class bar is used
    top, rest = order[:k], order[k:]
    T.add('RtValNTop', len(top), n, POST, src, 'ranks above the largest gap in the sorted rho_at_median', 'worlds above the largest gap in the ratio', '{:.0f}')
    T.add('RtValNRest', len(rest), n, POST, src, 'ranks below the largest gap', 'worlds below the largest gap in the ratio', '{:.0f}')
    T.add('RtValTopRhoMin', rho[top].min(), len(top), POST, src, 'min(rho_at_median | above the gap)', 'smallest ratio above the gap', '{:.3f}')
    T.add('RtValRestRhoMax', rho[rest].max(), len(rest), POST, src, 'max(rho_at_median | below the gap)', 'largest ratio below the gap', '{:.3f}')
    T.sci('RtValLowestTop', mv[top].min(), len(top), POST, src, 'min(mean_V | above the gap)', 'smallest mean V above the gap in the ratio')
    T.sci('RtValHighestRest', mv[rest].max(), len(rest), POST, src, 'max(mean_V | below the gap)', 'largest mean V below the gap in the ratio')
    T.add('RtValGap', mv[top].min() / mv[rest].max(), n, POST, src, 'min(mean_V | above) / max(mean_V | below)', 'ratio between the two groups of mean V', '{:.2f}')
    msix = [float(r['mean_V']) for r in rows if r['world'].startswith('matched')]
    T.sci('RtValMsixLow', min(msix), len(msix), POST, src, 'min(mean_V | M6 worlds)', 'smallest mean V among the M6 worlds')
    T.sci('RtValMsixHigh', max(msix), len(msix), POST, src, 'max(mean_V | M6 worlds)', 'largest mean V among the M6 worlds')
    T.add('RtValNY', sum(r['world'].startswith('y3') for r in rows), n, POST, src, "count(world startswith 'y3')", 'Y3-family worlds among the 15', '{:.0f}')
    T.add('RtValNMsix', sum(r['world'].startswith('matched') for r in rows), n, POST, src, "count(world startswith 'matched')", 'M6 worlds among the 15', '{:.0f}')


# ---------------------------------------------------------------- 10. continual learning (registered)
def clcore(T: Table, I: Inputs):
    d = I.json('clcore_readings.json')
    src = 'clcore_readings.json'
    h = lambda k: d[k]  # noqa: E731
    interval(T, 'RtClOne', h('H1'), h('H1')['n'], REG, src, 'H1', 'H1, erosion of A by B beyond drift')
    T.add('RtClOneN', h('H1')['n'], h('H1')['n'], REG, src, 'H1.n', 'networks in H1', '{:.0f}')
    T.add('RtClOneHolm', h('H1')['p_holm'], h('H1')['n'], REG, src, 'H1.p_holm', 'H1 Holm-adjusted p', '{:.3f}')
    pw = d['per_world_D']
    T.add('RtClVision', pw['y3_vision_C1']['mean'], pw['y3_vision_C1']['n'], REG, src, 'per_world_D[y3_vision_C1].mean', 'H1 erosion, vision_C1 alone')
    rest = [v['mean'] for k, v in pw.items() if k != 'y3_vision_C1']
    T.add('RtClRestMin', min(rest), len(rest), REG, src, 'min(per_world_D[not vision_C1].mean)', 'H1 erosion, smallest of the other worlds', '{:.3f}')
    T.add('RtClRestMax', max(rest), len(rest), REG, src, 'max(per_world_D[not vision_C1].mean)', 'H1 erosion, largest of the other worlds', '{:.3f}')
    interval(T, 'RtClTwo', h('H2'), h('H2')['n'], REG, src, 'H2', 'H2, effect of interleaving on the registered measure')
    T.add('RtClTwoN', h('H2')['n'], h('H2')['n'], REG, src, 'H2.n', 'sources in H2', '{:.0f}')
    interval(T, 'RtClTwoRefit', h('H2_refit_secondary'), h('H2_refit_secondary')['n'], REG, src, 'H2_refit_secondary', 'H2 refit-decoder secondary')
    for k, mac in (('H3', 'Three'), ('H4', 'Four')):
        n = h(k)['n_a'] + h(k)['n_b']
        T.add(f'RtCl{mac}', h(k)['diff'], n, REG, src, f'{k}.diff', f'{k}, difference of means')
        T.add(f'RtCl{mac}Lo', h(k)['lo'], n, REG, src, f'{k}.lo', f'{k}, Welch interval lower end')
        T.add(f'RtCl{mac}Hi', h(k)['hi'], n, REG, src, f'{k}.hi', f'{k}, Welch interval upper end')
        T.add(f'RtCl{mac}NA', h(k)['n_a'], n, REG, src, f'{k}.n_a', f'{k}, networks in the first group', '{:.0f}')
        T.add(f'RtCl{mac}NB', h(k)['n_b'], n, REG, src, f'{k}.n_b', f'{k}, networks in the second group', '{:.0f}')
    interval(T, 'RtClSix', h('H6')['savings'], h('H6')['savings']['n'], REG, src, 'H6.savings', 'H6, savings on return')
    interval(T, 'RtClSeven', h('H7')['ln_auc_ratio'], h('H7')['ln_auc_ratio']['n'], REG, src, 'H7.ln_auc_ratio', 'H7, ln AUC ratio')
    T.add('RtClSevenN', h('H7')['ln_auc_ratio']['n'], h('H7')['ln_auc_ratio']['n'], REG, src, 'H7.ln_auc_ratio.n', 'networks in H7', '{:.0f}')
    interval(T, 'RtClHold', h('H_hold')['Q'], h('H_hold')['Q']['n'], REG, src, 'H_hold.Q', 'H_hold contrast Q')
    T.add('RtClHoldN', h('H_hold')['Q']['n'], h('H_hold')['Q']['n'], REG, src, 'H_hold.Q.n', 'networks in H_hold', '{:.0f}')
    hh = h('H_hold')
    interval(T, 'RtClEhold', hh['E_hold'], hh['E_hold']['n'], REG, src, 'H_hold.E_hold', 'H_hold, E_hold')
    interval(T, 'RtClEwrite', hh['E_write'], hh['E_write']['n'], REG, src, 'H_hold.E_write', 'H_hold, E_write')
    fs = d['H_hold_secondary']
    interval(T, 'RtClFrzHold', fs['FRZ_W_B']['E_hold'], fs['FRZ_W_B']['E_hold']['n'], EXP, src, 'H_hold_secondary.FRZ_W_B.E_hold', 'secondary, frozen recurrent weights, E_hold')
    interval(T, 'RtClFrzIn', fs['FRZ_Win_B']['E_write'], fs['FRZ_Win_B']['E_write']['n'], EXP, src, 'H_hold_secondary.FRZ_Win_B.E_write', 'secondary, frozen input weights, E_write')
    interval(T, 'RtClSone', h('S1_vs_SEQ_B'), h('S1_vs_SEQ_B')['n'], EXP, src, 'S1_vs_SEQ_B', 'survival under the natural second world minus survival under s1')
    T.add('RtClSoneN', h('S1_vs_SEQ_B')['n'], h('S1_vs_SEQ_B')['n'], EXP, src, 'S1_vs_SEQ_B.n', 'networks in the s1 comparison', '{:.0f}')
    for k, q in (('H1', 'RtClVerdOne'), ('H2', 'RtClVerdTwo'), ('H3', 'RtClVerdThree'), ('H4', 'RtClVerdFour'), ('H6', 'RtClVerdSix'), ('H7', 'RtClVerdSeven'), ('H_hold', 'RtClVerdHold')):
        T.txt(q, d[k]['verdict'], f'registered verdict of {k}')


# ---------------------------------------------------------------- 11. Colgin twin, setting B (registered)
def colgin(T: Table, I: Inputs):
    d = I.json('colgin_score.json')['B_door3_T800']
    src = 'colgin_score.json'
    p, a = d['primary'], d['acquired']
    T.add('RtColN', p['n_defined_pairs'], p['n_defined_pairs'], REG, src, 'B_door3_T800.primary.n_defined_pairs', 'network pairs, setting B', '{:.0f}')
    T.add('RtColPos', p['n_positive'], p['n_defined_pairs'], REG, src, 'B_door3_T800.primary.n_positive', 'pairs with the double-location network more abrupt', '{:.0f}')
    T.add('RtColP', p['wilcoxon_p_one_sided'], p['n_defined_pairs'], REG, src, 'B_door3_T800.primary.wilcoxon_p_one_sided', 'one-sided Wilcoxon p', '{:.3f}')
    T.add('RtColHL', p['hodges_lehmann'], p['n_defined_pairs'], REG, src, 'B_door3_T800.primary.hodges_lehmann', 'Hodges-Lehmann shift', '{:.4f}')
    T.add('RtColHLLo', p['hl_ci'][0], p['n_defined_pairs'], REG, src, 'B_door3_T800.primary.hl_ci[0]', 'Hodges-Lehmann interval lower', '{:.4f}')
    T.add('RtColHLHi', p['hl_ci'][1], p['n_defined_pairs'], REG, src, 'B_door3_T800.primary.hl_ci[1]', 'Hodges-Lehmann interval upper', '{:.4f}')
    T.add('RtColBar', 0.025, 1, REG, src, 'B_door3_T800.primary["pass_at_0.025"]', 'smaller of the two registered shift bars', '{:.3f}')
    if p['pass_at_0.025'] or p['pass_at_0.05']:
        raise ValueError('the Colgin primary passes; the text says it failed')
    T.add('RtColAcq', a['n_exceeds'], a['n'], REG, src, 'B_door3_T800.acquired.n_exceeds', 'double-location networks whose abruptness exceeds step 0', '{:.0f}')


# ---------------------------------------------------------------- 11b. fresh-seed confirmation of the loss arms (registered)
def confirmation(T: Table, I: Inputs):
    d = I.json('confirm_score.json')
    src = 'confirm_score.json'
    names = {'L>orig wall': 'LWall', 'L>orig odour': 'LOdour', 'E<orig wall': 'EWall'}
    prim = {names[t['test']]: t for t in d['primary']}
    if set(prim) != set(names.values()):
        raise ValueError('the confirmation tests changed')
    for tag, t in prim.items():
        T.add(f'RtConf{tag}Pos', t['n_positive'], t['n'], REG, src, f'primary[{tag}].n_positive', f'pairs in the predicted direction, {tag}', '{:.0f}')
        T.add(f'RtConf{tag}P', t['p'], t['n'], REG, src, f'primary[{tag}].p', f'exact one-sided sign-flip p, {tag}', '{:.5f}')
        T.add(f'RtConf{tag}Holm', t['p_holm'], t['n'], REG, src, f'primary[{tag}].p_holm', f'Holm-adjusted p, {tag}', '{:.4f}')
        T.add(f'RtConf{tag}Med', t['median_signed_diff'], t['n'], REG, src, f'primary[{tag}].median_signed_diff', f'median paired difference in the predicted direction, {tag}', '{:.3f}')
        T.add(f'RtConf{tag}Lo', t['median_ci95'][0], t['n'], REG, src, f'primary[{tag}].median_ci95[0]', f'bootstrap interval lower, {tag}', '{:.3f}')
        T.add(f'RtConf{tag}Hi', t['median_ci95'][1], t['n'], REG, src, f'primary[{tag}].median_ci95[1]', f'bootstrap interval upper, {tag}', '{:.3f}')
    n = {t['n'] for t in prim.values()}
    if len(n) != 1:
        raise ValueError('confirmation tests differ in n')
    T.add('RtConfN', n.pop(), 1, REG, src, 'primary[*].n', 'paired seeds per test (seeds 23 to 31)', '{:.0f}')
    T.add('RtConfFamily', len(prim), 1, REG, src, 'len(primary)', 'tests in the Holm family', '{:.0f}')
    T.add('RtConfCi', 95 if all(len(t['median_ci95']) == 2 for t in prim.values()) else 0, 1, REG, src, 'key median_ci95', 'confidence level of the bootstrap intervals (percent)', '{:.0f}')
    sens = {t['test']: t for t in d['sensitivity_seeds_25_31']}
    T.add('RtConfSensN', sens['L>orig wall']['n'], sens['L>orig wall']['n'], REG, src, 'sensitivity_seeds_25_31[*].n', 'paired seeds in the sensitivity analysis (no earlier ratio on any network)', '{:.0f}')
    T.add('RtConfSensPos', min(t['n_positive'] for t in sens.values()), sens['L>orig wall']['n'], REG, src, 'min(sensitivity_seeds_25_31[*].n_positive)', 'smallest count of pairs in the predicted direction, sensitivity analysis', '{:.0f}')
    T.add('RtConfSensP', max(t['p'] for t in sens.values()), sens['L>orig wall']['n'], REG, src, 'max(sensitivity_seeds_25_31[*].p)', 'largest sign-flip p, sensitivity analysis', '{:.4f}')
    cells = {(c['arm'], c['world']): c for c in d['cells']}
    for (arm, w), tag in ((('orig', 'y3_wall_n1_r1'), 'OrigWall'), (('L', 'y3_wall_n1_r1'), 'LWall'), (('E', 'y3_wall_n1_r1'), 'EWall'),
                          (('orig', 'y3_odour_n1_r1'), 'OrigOdour'), (('L', 'y3_odour_n1_r1'), 'LOdour')):
        c = cells[(arm, w)]
        T.add(f'RtConfRho{tag}', c['median'], c['n'], REG, src, f'cells[{arm},{w}].median', f'ratio, median over fresh-seed networks, {arm}, {w}')
        T.add(f'RtConfRho{tag}Min', c['min'], c['n'], REG, src, f'cells[{arm},{w}].min', 'smallest network')
        T.add(f'RtConfRho{tag}Max', c['max'], c['n'], REG, src, f'cells[{arm},{w}].max', 'largest network')
    odd = prim['LOdour']['diffs']
    weakest = min(odd, key=odd.get)
    if weakest != '28':
        raise ValueError('the smallest odour difference is no longer seed 28; update the text')
    T.add('RtConfOdourWeakest', odd[weakest], 1, REG, src, 'primary[LOdour].diffs["28"]', 'arm L minus original in the odour world, seed 28', '{:.3f}')
    nets = sorted((x['rho'] for x in d['networks'] if x['arm'] == 'orig' and x['world'] == 'y3_odour_n1_r1'))
    k = int(np.argmax(np.diff(nets))) + 1             # largest gap between sorted original odour ratios
    T.add('RtConfOdourLowN', k, len(nets), REG, src, 'originals below the largest gap, odour', 'original odour networks below the largest gap in their ratios', '{:.0f}')
    T.add('RtConfOdourLowMax', nets[k - 1], k, REG, src, 'largest original odour ratio below the gap', 'largest ratio below the gap', '{:.3f}')
    T.add('RtConfOdourHighN', len(nets) - k, len(nets), REG, src, 'originals above the largest gap, odour', 'original odour networks above the largest gap', '{:.0f}')
    T.add('RtConfOdourHighMin', nets[k], len(nets) - k, REG, src, 'smallest original odour ratio above the gap', 'smallest ratio above the gap', '{:.3f}')


# ---------------------------------------------------------------- 11c. cohort timing: input-visibility measures (registered)
def cohort_timing(T: Table, I: Inputs):
    """T_timing_endstate_cohort and its amendments, run once on all networks. These are input-visibility measures, not retention."""
    a = I.json('timing_cohort_analysis.json')
    inh = I.json('timing_cohort_inherit.json')['result']
    vl = I.json('timing_cohort_value_link.json')['result']
    il = I.json('timing_cohort_input_link.json')['result']
    src = 'timing_cohort_analysis.json'
    n = a['n_networks']
    T.add('RtTcN', n, n, REG, src, 'n_networks', 'networks in the cohort timing analysis', '{:.0f}')
    T.add('RtTcWorlds', a['n_worlds'], n, REG, src, 'n_worlds', 'worlds in the cohort timing analysis', '{:.0f}')
    if set(a['networks_per_world'].values()) != {5}:
        raise ValueError('networks per world are not all equal to five')
    T.add('RtTcPerWorld', 5, n, REG, src, 'networks_per_world (all equal)', 'networks per world', '{:.0f}')
    val = {k: v for k, v in a['validation'].items() if k != 'verdict'}
    T.add('RtTcValStrengths', len(val), n, REG, src, 'len(validation) - verdict', 'planted strengths in the validation', '{:.0f}')
    T.add('RtTcValPass', sum(bool(v['pass']) for v in val.values()), n, REG, src, 'count(validation[*].pass)', 'planted strengths at which the validation passes', '{:.0f}')
    T.txt('RtTcValVerdict', a['validation']['verdict'], 'registered validation verdict')
    e = a['endstate']
    T.add('RtTcD', e['D'], e['n_in_range'], REG, src, 'endstate.D', 'end-state difference D, real slope minus planted bias')
    T.add('RtTcDLo', e['D_ci95'][0], e['n_in_range'], REG, src, 'endstate.D_ci95[0]', 'D interval lower')
    T.add('RtTcDHi', e['D_ci95'][1], e['n_in_range'], REG, src, 'endstate.D_ci95[1]', 'D interval upper')
    T.add('RtTcDN', e['n_in_range'], e['n_in_range'], REG, src, 'endstate.n_in_range', 'in-range networks in D', '{:.0f}')
    T.add('RtTcDWorlds', e['n_worlds_in_range'], e['n_in_range'], REG, src, 'endstate.n_worlds_in_range', 'worlds with an in-range network', '{:.0f}')
    wt = vl['world_table']
    low = sum(round(w['in_range_fraction'] * w['n']) for w in wt.values() if w['delay'] <= 5)
    tot = sum(round(w['in_range_fraction'] * w['n']) for w in wt.values())
    if tot != e['n_in_range']:
        raise ValueError('in-range counts of the world table and of the end-state analysis differ')
    short = [w for k, w in wt.items() if k.startswith('y3') and w['delay'] <= 5]
    if not short or any(w['family'] != 'floor' for w in short) or any(w['family'] == 'floor' for k, w in wt.items() if k.startswith('y3') and w['delay'] > 5):
        raise ValueError('delay at most 5 no longer coincides with the floor cue in the Y3 and Y3b2 worlds; update the text on the confound')
    T.add('RtTcDLowDelay', low, e['n_in_range'], REG, 'timing_cohort_value_link.json', 'sum(in_range_fraction * n | delay <= 5)', 'in-range networks in worlds with delay at most 5', '{:.0f}')
    c = a['below_range_coprimary']
    bd = c['by_delay']
    below_lo = bd['0']['below'] + bd['0-5']['below']
    n_lo = bd['0']['n'] + bd['0-5']['n']
    below_hi = bd['5-16']['below'] + bd['>16']['below']
    n_hi = bd['5-16']['n'] + bd['>16']['n']
    T.add('RtTcCoBelowLo', below_lo, n_lo, REG, src, 'by_delay[0, 0-5].below', 'networks below the calibrated range at delay at most 5', '{:.0f}')
    T.add('RtTcCoNLo', n_lo, n_lo, REG, src, 'by_delay[0, 0-5].n', 'networks at delay at most 5', '{:.0f}')
    T.add('RtTcCoBelowHi', below_hi, n_hi, REG, src, 'by_delay[5-16, >16].below', 'networks below the calibrated range at delay above 5', '{:.0f}')
    T.add('RtTcCoNHi', n_hi, n_hi, REG, src, 'by_delay[5-16, >16].n', 'networks at delay above 5', '{:.0f}')
    T.add('RtTcCoWald', c['slope'], c['n'], REG, src, 'below_range_coprimary.slope', 'co-primary, world-clustered Wald slope on log2(1 + delay)', '{:.2f}')
    T.add('RtTcCoWaldLo', c['ci95'][0], c['n'], REG, src, 'below_range_coprimary.ci95[0]', 'Wald interval lower', '{:.2f}')
    T.add('RtTcCoWaldHi', c['ci95'][1], c['n'], REG, src, 'below_range_coprimary.ci95[1]', 'Wald interval upper', '{:.2f}')
    f = a['amendment2']['coprimary_firth']
    T.add('RtTcCoFirth', f['firth_slope'], f['n'], REG, src, 'amendment2.coprimary_firth.firth_slope', 'co-primary Firth slope', '{:.2f}')
    T.add('RtTcCoFirthLo', f['profile_ci95'][0], f['n'], REG, src, 'amendment2.coprimary_firth.profile_ci95[0]', 'Firth profile interval lower', '{:.2f}')
    T.add('RtTcCoFirthHi', f['profile_ci95'][1], f['n'], REG, src, 'amendment2.coprimary_firth.profile_ci95[1]', 'Firth profile interval upper', '{:.2f}')
    if not (c['ci95'][0] < 0 < c['ci95'][1] and f['excludes_0']):
        raise ValueError('the co-primary no longer has a Wald interval holding 0 and a Firth interval excluding it; update the text')
    g = a['below_range_family_secondary']
    gf = a['amendment2']['family_firth']
    T.add('RtTcFamN', g['n'], g['n'], REG, src, 'below_range_family_secondary.n', 'Y3 and Y3b2 networks in the family secondary', '{:.0f}')
    T.add('RtTcFamWald', g['slope'], g['n'], REG, src, 'below_range_family_secondary.slope', 'family secondary, Wald slope', '{:.2f}')
    T.add('RtTcFamWaldLo', g['ci95'][0], g['n'], REG, src, 'below_range_family_secondary.ci95[0]', 'Wald lower', '{:.2f}')
    T.add('RtTcFamWaldHi', g['ci95'][1], g['n'], REG, src, 'below_range_family_secondary.ci95[1]', 'Wald upper', '{:.2f}')
    T.add('RtTcFamFirth', gf['firth_slope'], gf['n'], REG, src, 'amendment2.family_firth.firth_slope', 'family secondary, Firth slope', '{:.2f}')
    T.add('RtTcFamFirthLo', gf['profile_ci95'][0], gf['n'], REG, src, 'amendment2.family_firth.profile_ci95[0]', 'Firth lower', '{:.2f}')
    T.add('RtTcFamFirthHi', gf['profile_ci95'][1], gf['n'], REG, src, 'amendment2.family_firth.profile_ci95[1]', 'Firth upper', '{:.2f}')
    lh = a['amendment2']['long_hold_equivalence']
    T.add('RtTcLongN', lh['n'], lh['n'], REG, src, 'long_hold_equivalence.n', 'networks at delay above 5', '{:.0f}')
    T.add('RtTcLongWorlds', lh['n_worlds'], lh['n'], REG, src, 'long_hold_equivalence.n_worlds', 'worlds at delay above 5', '{:.0f}')
    T.add('RtTcLongBound', lh['bound'], lh['n'], REG, src, 'long_hold_equivalence.bound', 'registered equivalence bound on the slope', '{:.1f}')
    T.add('RtTcLongFirthLo', lh['firth_profile_ci90'][0], lh['n'], REG, src, 'long_hold_equivalence.firth_profile_ci90[0]', 'Firth 90% interval lower', '{:.2f}')
    T.add('RtTcLongFirthHi', lh['firth_profile_ci90'][1], lh['n'], REG, src, 'long_hold_equivalence.firth_profile_ci90[1]', 'Firth 90% interval upper', '{:.2f}')
    T.txt('RtTcLongOutcome', lh['outcome'], 'registered outcome of the long-hold equivalence test')
    mcmp = a['amendment2']['model_comparison']
    T.add('RtTcAic', mcmp['delta_aic_continuous_minus_indicator'], mcmp['n'], POST, src, 'model_comparison.delta_aic_continuous_minus_indicator', 'AIC of the continuous-delay model minus AIC of the delay-above-5 indicator model; the cut was chosen on the original seeds', '{:.1f}')
    cx = a['cox_secondary']
    T.add('RtTcCox', cx['delay_coef'], cx['n_networks'], REG, src, 'cox_secondary.delay_coef', 'Cox delay coefficient with log strength in the model')
    T.add('RtTcCoxLo', cx['delay_ci95'][0], cx['n_networks'], REG, src, 'cox_secondary.delay_ci95[0]', 'Cox delay interval lower')
    T.add('RtTcCoxHi', cx['delay_ci95'][1], cx['n_networks'], REG, src, 'cox_secondary.delay_ci95[1]', 'Cox delay interval upper')
    T.add('RtTcCoxN', cx['n_networks'], cx['n_networks'], REG, src, 'cox_secondary.n_networks', 'networks in the Cox model', '{:.0f}')
    T.add('RtTcCoxEvents', cx['events'], cx['n_networks'], REG, src, 'cox_secondary.events', 'splits in the Cox model', '{:.0f}')
    T.add('RtTcCoxWorlds', cx['n_worlds'], cx['n_networks'], REG, src, 'cox_secondary.n_worlds', 'worlds in the Cox model', '{:.0f}')
    m3 = inh['models']['M3_s0_family']
    fc = inh['family_counts']
    minority = sum(min(v['below'], v['n'] - v['below']) for v in fc.values())
    guard = int(re.search(r'fewer than (\d+) networks', json.dumps(json.loads((PRED / 'T_timing_endstate_cohort_amendment4.json').read_text()))).group(1))
    T.add('RtTcInh', m3['s0_firth'], inh['n'], REG, 'timing_cohort_inherit.json', 'result.models.M3_s0_family.s0_firth', 'step-0 strength, Firth coefficient given family', '{:.2f}')
    T.add('RtTcInhLo', m3['s0_profile_ci95'][0], inh['n'], REG, 'timing_cohort_inherit.json', 'result.models.M3_s0_family.s0_profile_ci95[0]', 'interval lower', '{:.2f}')
    T.add('RtTcInhHi', m3['s0_profile_ci95'][1], inh['n'], REG, 'timing_cohort_inherit.json', 'result.models.M3_s0_family.s0_profile_ci95[1]', 'interval upper', '{:.2f}')
    T.add('RtTcInhMinority', minority, inh['n'], REG, 'timing_cohort_inherit.json', 'sum over families of the networks with the minority final status', 'networks that differ from their family in final status', '{:.0f}')
    T.add('RtTcInhGuard', guard, 1, REG, 'project7_retention/predictions/T_timing_endstate_cohort_amendment4.json', 'informativeness_guard', 'networks that must differ from their family for the test to be informative', '{:.0f}')
    if minority >= guard:
        raise ValueError('the inheritance test is informative by its guard; update the text')
    T.add('RtTcFiveRho', vl['primary_inrange']['spearman_rho'], vl['n_worlds'], REG, 'timing_cohort_value_link.json', 'result.primary_inrange.spearman_rho', 'A5: Spearman rho of the fraction of steps on which the latent changes the 5-step prediction, with the in-range fraction', '{:.2f}')
    T.add('RtTcFiveP', vl['primary_inrange']['p_one_sided_perm'], vl['n_worlds'], REG, 'timing_cohort_value_link.json', 'result.primary_inrange.p_one_sided_perm', 'A5 permutation p', '{:.5f}')
    mc = vl['matched_check']
    T.add('RtTcFivePairs', mc['n_pairs'], mc['n_pairs'], REG, 'timing_cohort_value_link.json', 'result.matched_check.n_pairs', 'frequency-matched world pairs', '{:.0f}')
    T.add('RtTcFiveDiffer', len(mc['pairs_with_gap_ge_0_5']), mc['n_pairs'], REG, 'timing_cohort_value_link.json', 'len(result.matched_check.pairs_with_gap_ge_0_5)', 'frequency-matched pairs whose in-range fractions differ by at least one half', '{:.0f}')
    T.add('RtTcSixRho', il['spearman']['rho'], il['n_worlds'], REG, 'timing_cohort_input_link.json', 'result.spearman.rho', 'A6: Spearman rho of input-only readout strength with the in-range fraction', '{:.2f}')
    T.add('RtTcSixP', il['spearman']['p_one_sided_perm'], il['n_worlds'], REG, 'timing_cohort_input_link.json', 'result.spearman.p_one_sided_perm', 'A6 permutation p', '{:.5f}')
    T.add('RtTcSixNoRange', len(il['counterexamples']['detected_but_none_in_range']), il['n_worlds'], REG, 'timing_cohort_input_link.json', 'len(result.counterexamples.detected_but_none_in_range)', 'worlds with a detected input-only code and no in-range network', '{:.0f}')
    T.add('RtTcSixGap', il['pair_A2_vs_wall']['gap_log10'], il['n_worlds'], REG, 'timing_cohort_input_link.json', 'result.pair_A2_vs_wall.gap_log10', 'gap in input-only strength between the A2 and wall worlds (log10)', '{:.2f}')


# ---------------------------------------------------------------- 11c2. value pilot and the 'untestable' row of the outcome table
def value_pilot(T: Table, I: Inputs):
    """The value pilot is exploratory and descriptive (amendment 1 of its registration; 2 seeds per level). Its registered worlds could not
    be trained: the trainer refuses a predicted channel whose means span more than 1."""
    d = I.json('pilot_value.json')
    src = 'pilot_value.json'
    am = json.loads((PRED / 'L4pilot_value_amendment1.json').read_text())['amendment']
    lm = d['lag_moved']
    if lm['criterion_met'] or d['lag_discriminating']['criterion_met']:
        raise ValueError('the value pilot criterion is now met; update the text')
    ns = lm['n_split']
    worlds = {int(k.rsplit('_v', 1)[1]): k for k in ns if '_v' in k}
    if sorted(worlds) != [64, 128]:
        raise ValueError('the pilot levels changed')
    for views, tag in ((64, 'Low'), (128, 'High')):
        w = worlds[views]
        n = sum(1 for k in lm['per_network'] if k.startswith(w + '|'))
        T.add(f'RtPv{tag}Views', views, n, EXP, src, f'n_split keys: {w}', f'payoff views of the pilot level {tag}', '{:.0f}')
        T.add(f'RtPv{tag}Split', ns[w], n, EXP, src, f'lag_moved.n_split[{w}]', f'pilot networks that split, {tag} level', '{:.0f}')
        T.add(f'RtPv{tag}N', n, n, EXP, src, f'count(lag_moved.per_network[{w}|seed])', f'pilot networks, {tag} level', '{:.0f}')
        T.sci(f'RtPv{tag}V', am['replaces']['V5_last_room'][f'v{views}'], n, EXP, 'project7_retention/predictions/L4pilot_value_amendment1.json', f"amendment.replaces.V5_last_room.v{views}", f'mean five-step value V5 of the pilot {tag} level')
    ctl = [k for k in ns if k.startswith('l4x_cue_lag')][0]
    T.add('RtPvCtlSplit', ns[ctl], 2, EXP, src, f'lag_moved.n_split[{ctl}]', 'pilot control (the level of the registered amplitude) networks that split', '{:.0f}')
    T.add('RtPvMissing', sum(lm['n_missing'].values()), 2 * len(ns), EXP, src, 'sum(lag_moved.n_missing)', 'pilot networks missing a score', '{:.0f}')
    T.txt('RtPvCriterion', lm['criterion'], 'success criterion of the pilot after its amendment')
    T.txt('RtPvMet', 'met' if lm['criterion_met'] else 'not met', 'success criterion of the pilot')
    T.add('RtPvSeeds', 2, 2, EXP, src, 'two seeds per level (amendment status)', 'seeds per pilot level', '{:.0f}')
    T.add('RtPvSpan', 1, 1, EXP, 'project7_retention/predictions/L4pilot_value_amendment1.json', 'amendment.why: span more than 1', 'largest span of the means of a predicted channel that the trainer accepts', '{:.0f}')
    if 'span more than 1' not in am['why']:
        raise ValueError('the amendment no longer gives the span rule; update RtPvSpan')


def untestable(T: Table, I: Inputs):
    """The outcome-table row 'untestable', added after the original-seed scores: a split-order test is untestable when fewer than 4 of 5
    networks split in the sweep's strongest condition. It does not cover the value claim (A1)."""
    led = (ROOT / 'EXPERIMENT_LEDGER.md').read_text()
    m = re.findall(r'a split-order test \(A5, section 8\) is untestable when fewer than\s+(\d+) of (\d+) networks split', led)
    if len(m) != 1:
        raise ValueError('the untestable row is not stated once in the ledger')
    bar, of = int(m[0][0]), int(m[0][1])
    T.add('RtUtBar', bar, of, POST, 'EXPERIMENT_LEDGER.md', 'row "Untestable" of the section 37 binding (21 Nov 16:47 UTC)', 'networks that must split in the strongest condition for a split-order test to be testable', '{:.0f}')
    T.add('RtUtOf', of, of, POST, 'EXPERIMENT_LEDGER.md', 'row "Untestable"', 'networks in the strongest condition', '{:.0f}')
    c, o = I.json('fig3_cohort_L4.json'), I.json('fig3_orig_L4_full.json')
    for who, d_, src in (('', c, 'fig3_cohort_L4.json'), ('O', o, 'fig3_orig_L4_full.json')):
        for key, sub, world, tag in (('4_cue_lag_A5', 'lag_moved', 'l4_cue_lag_refractory_L8', 'Cue'), ('7_split_order', 'payoff:lag_moved', 'l4_payoff_views_v16', 'Pay')):
            n = sum(v['split_times'][world] is not None for v in d_[key][sub]['per_seed'].values())
            tot = len(d_[key][sub]['per_seed'])
            T.add(f'RtUt{who}{tag}Strong', n, tot, POST, src, f'count(non-null split times of {world}) in {key}', f'networks that split in the strongest condition ({world})', '{:.0f}')
            T.txt(f'RtUt{who}{tag}Verdict', 'untestable' if n < bar else 'testable', f'row applied to {key}, {who or "cohort"}')
    cs = c['7_split_order']['contrast']['per_seed']
    n = sum(v['split_times']['contrast_corrected_c144'] is not None for v in cs.values())
    T.add('RtUtConStrong', n, len(cs), POST, 'fig3_cohort_L4.json', 'count(non-null split times of contrast_corrected_c144)', 'networks that split in the strongest contrast condition', '{:.0f}')
    T.txt('RtUtConVerdict', 'untestable' if n < bar else 'testable', 'row applied to the cohort contrast A5')


# ---------------------------------------------------------------- 11c3. Figure 3 contrast follow-up (post hoc) and the pooled test on both sets
LEVELS = {'contrast_corrected_c5': 'CFive', 'contrast_corrected_c10': 'CTen', 'contrast_corrected_c20': 'CTwenty', 'contrast_corrected_c40': 'CForty',
          'contrast_corrected_c80': 'CEighty', 'contrast_corrected_c144': 'COneFortyFour'}


def postscore(T: Table, I: Inputs):
    d = I.json('fig3_postscore.json')
    o = I.json('fig3_orig_L4_full.json')
    src = 'fig3_postscore.json'
    # contrast rho at lag 4 by level, original seeds (rows of the registered analysis), post hoc summary
    rows = o['1_contrast_A1']['rows']
    for w, tag in LEVELS.items():
        v = [r['rho4'] for r in rows if r['world'] == w]
        T.add(f'RtPsLevel{tag}', float(np.mean(v)), len(v), POST, 'fig3_orig_L4_full.json', f'mean over seeds of 1_contrast_A1.rows[{w}].rho4', f'contrast rho at lag 4, {w}, original seeds, mean of networks', '{:.3f}')
    T.add('RtPsLevelN', len([r for r in rows if r['world'] == 'contrast_corrected_c5']), 1, POST, 'fig3_orig_L4_full.json', 'count(1_contrast_A1.rows[c5])', 'networks per contrast level, original seeds', '{:.0f}')
    T.add('RtPsOthersLevels', 5, 1, POST, src, 'drop_c5, drop_c10, drop_c20, drop_c40, drop_c80', 'lower contrast levels dropped one at a time', '{:.0f}')
    lo = d['3_leave_one_level_out_POST_HOC']
    for who, key in (('O', 'original'), ('', 'cohort')):
        full, d144 = lo[f'{key}/none'], lo[f'{key}/drop_c144']
        a1 = d144['A1']
        T.add(f'RtPs{who}NoTopEffect', a1['effect'], a1.get('n_seeds', 5) if a1.get('n_seeds') else 5, POST, src, f'3_leave_one_level_out_POST_HOC[{key}/drop_c144].A1.effect', f'contrast A1 without c144, {key}, effect', '{:.3f}')
        T.add(f'RtPs{who}NoTopEffectLo', a1['effect_lo'], 5, POST, src, f'{key}/drop_c144.A1.effect_lo', 'interval lower', '{:.3f}')
        T.add(f'RtPs{who}NoTopEffectHi', a1['effect_hi'], 5, POST, src, f'{key}/drop_c144.A1.effect_hi', 'interval upper', '{:.3f}')
        T.txt(f'RtPs{who}NoTopAOneVerdict', a1['verdict'], f'contrast A1 verdict without c144, {key}')
        a5 = d144['A5_contrast']
        T.add(f'RtPs{who}NoTopSplit', a5['n_split'], a5['n_networks'], POST, src, f'{key}/drop_c144.A5_contrast.n_split', f'networks that split without c144, {key}', '{:.0f}')
        T.add(f'RtPs{who}NoTopNets', a5['n_networks'], a5['n_networks'], POST, src, f'{key}/drop_c144.A5_contrast.n_networks', f'networks without c144, {key}', '{:.0f}')
        T.txt(f'RtPs{who}NoTopAFiveVerdict', a5['verdict'], f'A5 contrast verdict without c144, {key}')
        if 'p_contrast' in d144['value_claim']:
            T.add(f'RtPs{who}NoTopP', d144['value_claim']['p_contrast'], 5, POST, src, f'{key}/drop_c144.value_claim.p_contrast', f'contrast A1 one-sided p without c144, {key}', '{:.3f}')
        kept = 0
        for lv in ('c5', 'c10', 'c20', 'c40', 'c80'):
            blk = lo[f'{key}/drop_{lv}']
            kept += blk['A1']['verdict'] == 'rise' and blk['A5_contrast']['verdict'] == 'match'
        T.add(f'RtPs{who}OthersKept', kept, 5, POST, src, f'count({key}/drop_c5..c80 with A1 rise and A5 match)', f'single lower levels whose removal leaves the A1 rise and the A5 match in place, {key}', '{:.0f}')
        # section 8, pooled split order: with every contrast world, and without all of them
        s8 = full['section8']['lag_moved']
        T.add(f'RtPs{who}PoolTau', s8['mean_tau'], s8['n_seeds'], REG, src, f'{key}/none.section8.lag_moved.mean_tau', f'pooled split order, {key}, mean tau', '{:.3f}')
        T.add(f'RtPs{who}PoolP', s8['p'], s8['n_seeds'], REG, src, f'{key}/none.section8.lag_moved.p', f'pooled split order, {key}, permutation p', '{:.4f}')
        T.add(f'RtPs{who}PoolPos', s8['n_positive'], s8['n_seeds'], REG, src, f'{key}/none.section8.lag_moved.n_positive', f'pooled split order, {key}, seeds with tau above 0', '{:.0f}')
        T.add(f'RtPs{who}PoolSeeds', s8['n_seeds'], s8['n_seeds'], REG, src, f'{key}/none.section8.lag_moved.n_seeds', f'seeds in the pooled test, {key}', '{:.0f}')
        T.txt(f'RtPs{who}PoolVerdict', s8['verdict'], f'pooled split order, {key}, registered verdict')
        sx = lo[f'{key}/drop_all_contrast']['section8']['lag_moved']
        T.add(f'RtPs{who}PoolNoConTau', sx['mean_tau'], sx['n_seeds'] if 'n_seeds' in sx else s8['n_seeds'], POST, src, f'{key}/drop_all_contrast.section8.lag_moved.mean_tau', f'pooled split order without all contrast worlds, {key}', '{:.3f}')
        T.add(f'RtPs{who}PoolNoConP', sx['p'], s8['n_seeds'], POST, src, f'{key}/drop_all_contrast.section8.lag_moved.p', 'permutation p', '{:.3f}')
        T.txt(f'RtPs{who}PoolNoConVerdict', sx['verdict'], f'pooled split order without all contrast worlds, {key}, verdict')
        st = d['2_strongest'][key]['lag_moved']
        T.add(f'RtPs{who}Strong', int(st['splits']['l4_payoff_views_v16']), st['n_seeds'], POST, src, f'2_strongest.{key}.lag_moved.splits[l4_payoff_views_v16]', f'networks that split in the strongest condition (payoff v16), {key}', '{:.0f}')
        T.add(f'RtPs{who}StrongOf', st['n_seeds'], st['n_seeds'], POST, src, f'2_strongest.{key}.lag_moved.n_seeds', f'seeds in the strongest condition, {key}', '{:.0f}')
        T.add(f'RtPs{who}Dominated', st['n_dominated_by_top'], st['n_conditions'], POST, src, f'2_strongest.{key}.lag_moved.n_dominated_by_top', f'conditions dominated by the strongest in the determined pairs, {key}', '{:.0f}')
        T.add(f'RtPs{who}Conditions', st['n_conditions'], st['n_conditions'], POST, src, f'2_strongest.{key}.lag_moved.n_conditions', f'conditions in the pooled test, {key}', '{:.0f}')
        if st['by_V'] != 'l4_payoff_views_v16':
            raise ValueError('the strongest condition by V is no longer payoff v16; update the text')
    l5 = json.loads((PRED / 'L5_combination.json').read_text())
    mb = re.search(r'tau > 0 in at least (\d+) of (\d+) seeds', json.dumps(l5))
    if not mb:
        raise ValueError('the registered bar of the pooled test is not stated in L5_combination.json')
    T.add('RtPsBarK', int(mb.group(1)), int(mb.group(2)), REG, 'project7_retention/predictions/L5_combination.json', 'pooled_test: tau > 0 in at least k of n seeds', 'seeds with tau above 0 required by the original registration of the pooled test', '{:.0f}')
    T.add('RtPsBarN', int(mb.group(2)), int(mb.group(2)), REG, 'project7_retention/predictions/L5_combination.json', 'pooled_test: tau > 0 in at least k of n seeds', 'seeds in the original registration of the pooled test', '{:.0f}')


# ---------------------------------------------------------------- 11j. Figure 1 (symmetry): registered outcomes of the cohort and the post hoc sham comparison
Y1_COND = {'Y1_hexC2_harmonic1': 'HexTwoOne', 'Y1_hexC2_harmonic3': 'HexTwoThree', 'Y1_s2_full': 'SquareTwoFull', 'Y1_s2_harmonic1': 'SquareTwoOne'}


def read_jsonl(I: Inputs, name: str) -> dict:
    out: dict = {}
    for line in I.path(name).read_text().splitlines():
        j = json.loads(line.replace('NaN', 'null'))
        out.setdefault(j['world'], {})[j['seed']] = j
    return out


def symmetry(T: Table, I: Inputs):
    """Figure 1 cohort (seeds 25-29), scored once. Registered outcomes by letter; the sham and shuffle comparisons are post hoc."""
    d = I.json('y1_outcomes_cohortA.json')
    src = 'y1_outcomes_cohortA.json'
    for k, tag in (('O1_forbidden_split', 'OOne'), ('O2_within_network_control', 'OTwo'), ('O3_required_kept_trained', 'OThree'), ('O4_full_merge_at_step0', 'OFour'),
                   ('O5_partial_merge_at_step0', 'OFive'), ('O6_transient_rise', 'OSix'), ('O8_registered_Y2', 'OEight')):
        T.txt(f'RtS{tag}', 'pass' if d[k]['passed'] else 'fail', f'registered outcome {k}, Figure 1 cohort')
    T.add('RtSCohortNets', sum(x['n'] for x in d['O7_registered_Y1'] if x['tag'] != 'all'), 175, REG, src, 'sum(O7.n over conditions)', 'Y1 networks in the cohort', '{:.0f}')
    o7 = [x for x in d['O7_registered_Y1'] if x['tag'] != 'all']
    T.add('RtSOSevenPass', sum(x['passing'] for x in o7), sum(x['n'] for x in o7), REG, src, 'sum(O7.passing)', 'cohort Y1 networks that pass the registered off-quotient rule', '{:.0f}')
    # O1, O5, O6 counts
    for k, tag in (('O1_forbidden_split', 'OOne'), ('O5_partial_merge_at_step0', 'OFive'), ('O6_transient_rise', 'OSix')):
        pc = d[k]['per_condition']
        T.add(f'RtS{tag}N', len(pc), len(pc), REG, src, f'len({k}.per_condition)', f'conditions in {k}', '{:.0f}')
        T.add(f'RtS{tag}Pass', sum(bool(v['passed']) for v in pc.values()), len(pc), REG, src, f'count({k}.per_condition[*].passed)', f'conditions that pass {k}', '{:.0f}')
    f5 = d['O5_partial_merge_at_step0']['per_condition']['Y1_hexC2_harmonic1']
    if f5['passed']:
        raise ValueError('the O5 failing condition changed; update the text')
    T.add('RtSFiveExcess', f5['excess'], f5['n'], REG, src, 'O5.per_condition[Y1_hexC2_harmonic1].excess', 'O5, excess over the sham, the failing condition (hexagon, half-turn quotient, first harmonic), step 0', '{:.4f}')
    T.add('RtSFiveExcessLo', f5['lo'], f5['n'], REG, src, 'O5.per_condition[Y1_hexC2_harmonic1].lo', 'interval lower', '{:.4f}')
    T.add('RtSFiveExcessHi', f5['hi'], f5['n'], REG, src, 'O5.per_condition[Y1_hexC2_harmonic1].hi', 'interval upper', '{:.4f}')
    T.add('RtSFiveForbidden', f5['forbidden'], f5['n'], REG, src, 'O5.per_condition[Y1_hexC2_harmonic1].forbidden', 'forbidden index of that condition at step 0', '{:.3f}')
    fails6 = [k for k, v in d['O6_transient_rise']['per_condition'].items() if not v['passed']]
    T.add('RtSSixFail', len(fails6), len(d['O6_transient_rise']['per_condition']), REG, src, 'count(O6 conditions not passed)', 'conditions in which the transient rise is not confirmed', '{:.0f}')
    # O2, O3, O4
    c2 = d['O2_within_network_control']['per_condition']['pooled']
    T.add('RtSTwoContrast', c2['contrast'], c2['n'], REG, src, 'O2.per_condition.pooled.contrast', 'O2 within-network contrast, pooled', '{:.3f}')
    T.add('RtSTwoContrastLo', c2['lo'], c2['n'], REG, src, 'O2.per_condition.pooled.lo', 'interval lower', '{:.3f}')
    T.add('RtSTwoContrastHi', c2['hi'], c2['n'], REG, src, 'O2.per_condition.pooled.hi', 'interval upper', '{:.3f}')
    T.add('RtSTwoN', c2['n'], c2['n'], REG, src, 'O2.per_condition.pooled.n', 'networks in the pooled O2 contrast', '{:.0f}')
    m3 = [v['mean'] for v in d['O3_required_kept_trained']['per_condition'].values()]
    T.add('RtSThreeMin', min(m3), len(m3), REG, src, 'min(O3 condition means)', 'required index, trained, smallest condition mean', '{:.3f}')
    T.add('RtSThreeMax', max(m3), len(m3), REG, src, 'max(O3 condition means)', 'required index, trained, largest condition mean', '{:.3f}')
    T.add('RtSThreeN', len(m3), len(m3), REG, src, 'len(O3.per_condition)', 'conditions in O3', '{:.0f}')
    p4 = d['O4_full_merge_at_step0']['pooled']
    T.add('RtSFour', p4['mean'], p4['n'], REG, src, 'O4.pooled.mean', 'required index at step 0, pooled', '{:.3f}')
    T.add('RtSFourLo', p4['lo'], p4['n'], REG, src, 'O4.pooled.lo', 'interval lower', '{:.3f}')
    T.add('RtSFourHi', p4['hi'], p4['n'], REG, src, 'O4.pooled.hi', 'interval upper', '{:.3f}')
    T.add('RtSFourN', p4['n'], p4['n'], REG, src, 'O4.pooled.n', 'networks in the pooled O4 index', '{:.0f}')
    # Y2 (cohort O8 and the step-0 rows of the original seeds)
    y2 = d['O8_registered_Y2']['per_condition']
    T.add('RtSEightCells', len(y2), len(y2), REG, src, 'len(O8.per_condition)', 'Y2 cells', '{:.0f}')
    T.add('RtSEightAll', sum(x['passing'] == x['n'] for x in y2), len(y2), REG, src, 'count(O8 cells with every network passing)', 'Y2 cells in which every cohort network passes the registered rule', '{:.0f}')
    T.add('RtSEightNets', y2[0]['n'], y2[0]['n'], REG, src, 'O8.per_condition[0].n', 'networks per Y2 cell', '{:.0f}')
    rows = list(csv.DictReader(open(P7 / 'reports' / 'data' / 'part1_fig1_y2.csv')))
    s0 = [r for r in rows if r['step'] == '0']
    T.add('RtSEightStepZero', sum(r['passing'] == r['n'] for r in s0), len(s0), POST, 'project7_retention/reports/data/part1_fig1_y2.csv', 'count(step 0 rows with passing == n)', 'Y2 cells in which every original-seed network passes the rule before training', '{:.0f}')
    T.add('RtSEightStepZeroCells', len(s0), len(s0), POST, 'project7_retention/reports/data/part1_fig1_y2.csv', 'count(step 0 rows)', 'Y2 cells scored before training', '{:.0f}')
    # post hoc: sham and shuffle, from the per-network files (35 conditions x 5 seeds, 15 with a forbidden index)
    a, b = read_jsonl(I, 'y1_shuffle_0.jsonl'), read_jsonl(I, 'y1_shuffle_final.jsonl')
    res = []
    shuf_f0, shuf_f1, shuf_r0, shuf_r1 = [], [], [], []
    for w in sorted(a):
        seeds = sorted(a[w])
        f0 = [a[w][q]['own']['forbidden'] for q in seeds]
        if any(v is None for v in f0):
            continue
        f1 = [b[w][q]['own']['forbidden'] for q in seeds]
        h0 = [a[w][q]['own']['forbidden_sham'] for q in seeds]
        h1 = [b[w][q]['own']['forbidden_sham'] for q in seeds]
        dex = (np.array(f1) - np.array(h1)) - (np.array(f0) - np.array(h0))
        m, lo, hi = t_interval(dex)
        res.append(dict(w=w, m=m, lo=lo, hi=hi, rf=np.mean(f1) / np.mean(f0), rs=np.mean(h1) / np.mean(h0), ex1=float(np.mean(np.array(f1) - np.array(h1)))))
        shuf_f0.append(np.mean([a[w][q]['shuffle']['forbidden'] for q in seeds]))
        shuf_f1.append(np.mean([b[w][q]['shuffle']['forbidden'] for q in seeds]))
    for w in sorted(a):        # the conditions that carry a required index (O3 and O4), not the ones with a forbidden index
        seeds = sorted(a[w])
        if all(a[w][q]['shuffle']['required'] is not None for q in seeds) and all(b[w][q]['shuffle']['required'] is not None for q in seeds):
            shuf_r0.append(np.mean([a[w][q]['shuffle']['required'] for q in seeds]))
            shuf_r1.append(np.mean([b[w][q]['shuffle']['required'] for q in seeds]))
    n = len(res)
    sp = 'y1_shuffle_final.jsonl'
    T.add('RtSPhN', n, n, POST, sp, 'conditions with a forbidden index', 'conditions with a forbidden index and a sham (35 conditions x 5 seeds in the files)', '{:.0f}')
    T.add('RtSPhExFall', sum(r['hi'] < 0 for r in res), n, POST, sp, 'count(upper end of the 95% t-interval of the change in forbidden minus sham < 0)', 'conditions in which forbidden minus sham falls from step 0 to the end', '{:.0f}')
    for r in res:
        if r['w'] in Y1_COND:
            tg = Y1_COND[r['w']]
            T.add(f'RtSPhEx{tg}', r['m'], 5, POST, sp, f'mean change of forbidden minus sham, {r["w"]}', f'{r["w"]}, change in forbidden minus sham', '{:+.3f}')
            T.add(f'RtSPhEx{tg}Lo', r['lo'], 5, POST, sp, '95% t-interval lower', 'interval lower', '{:+.3f}')
            T.add(f'RtSPhEx{tg}Hi', r['hi'], 5, POST, sp, '95% t-interval upper', 'interval upper', '{:+.3f}')
    T.add('RtSPhForbMin', min(r['rf'] for r in res), n, POST, sp, 'min(ratio of seed means, forbidden final / step 0)', 'smallest fraction of the step-0 forbidden index that remains', '{:.3f}')
    T.add('RtSPhForbMax', max(r['rf'] for r in res), n, POST, sp, 'max(ratio of seed means, forbidden final / step 0)', 'largest fraction of the step-0 forbidden index that remains', '{:.2f}')
    T.add('RtSPhShamMin', min(r['rs'] for r in res), n, POST, sp, 'min(ratio of seed means, sham final / step 0)', 'smallest fraction of the step-0 sham index that remains', '{:.3f}')
    T.add('RtSPhShamMax', max(r['rs'] for r in res), n, POST, sp, 'max(ratio of seed means, sham final / step 0)', 'largest fraction of the step-0 sham index that remains', '{:.2f}')
    sham_further = [r['w'] for r in res if r['rs'] < r['rf']]
    forb_further = [r['w'] for r in res if r['rf'] < r['rs']]
    T.add('RtSPhShamFurther', len(sham_further), n, POST, sp, 'count(sham ratio < forbidden ratio), ratios of seed means', 'conditions in which the sham index falls further on the ratio scale', '{:.0f}')
    T.add('RtSPhForbFurther', len(forb_further), n, POST, sp, 'count(forbidden ratio < sham ratio)', 'conditions in which the forbidden index falls further on the ratio scale', '{:.0f}')
    T.add('RtSPhDecisiveInSham', sum(w in sham_further for w in ('Y1_hexC2_harmonic1', 'Y1_hexC2_harmonic3')), 2, POST, sp, 'count(registered decisive conditions among those where the sham falls further)', 'the two registered decisive conditions that fall in the sham-falls-further group', '{:.0f}')
    T.add('RtSPhFinalExPos', sum(r['ex1'] > 0 for r in res), n, POST, sp, 'count(final forbidden minus sham > 0)', 'conditions with a final excess over the sham above zero', '{:.0f}')
    T.add('RtSPhFinalExNeg', sum(r['ex1'] <= 0 for r in res), n, POST, sp, 'count(final forbidden minus sham <= 0)', 'conditions with a final excess over the sham at or below zero', '{:.0f}')
    T.add('RtSShufFStepMin', min(shuf_f0), n, POST, sp, 'min over conditions of the mean shuffled-code forbidden index, step 0', 'shuffled code, forbidden index at step 0, smallest condition', '{:.2f}')
    T.add('RtSShufFStepMax', max(shuf_f0), n, POST, sp, 'max over conditions', 'shuffled code, forbidden index at step 0, largest condition', '{:.2f}')
    T.add('RtSShufFFinalMin', min(shuf_f1), n, POST, sp, 'min over conditions, final', 'shuffled code, forbidden index at the end, smallest condition', '{:.2f}')
    T.add('RtSShufFFinalMax', max(shuf_f1), n, POST, sp, 'max over conditions, final', 'shuffled code, forbidden index at the end, largest condition', '{:.2f}')
    T.add('RtSShufRMin', min(shuf_r0 + shuf_r1), len(shuf_r0), POST, sp, 'min of the shuffled-code required index, step 0 and final', 'shuffled code, required index, smallest condition mean', '{:.2f}')
    T.add('RtSShufRMax', max(shuf_r0 + shuf_r1), len(shuf_r0), POST, sp, 'max of the shuffled-code required index', 'shuffled code, required index, largest condition mean', '{:.2f}')
    T.add('RtSShufRN', len(shuf_r0), len(shuf_r0), POST, sp, 'conditions with a required index', 'conditions with a required index in the files', '{:.0f}')
    T.add('RtSPhSeeds', 5, n, POST, sp, 'seeds per condition (25 to 29)', 'networks per condition', '{:.0f}')


# ---------------------------------------------------------------- 11d. Figure 3 cohort A: the registered L4 verdicts, beside the original seeds
def split_counts(per_seed: dict) -> tuple[int, int]:
    """(networks that split, networks scored) from the per-seed split times of an A5 test."""
    vals = [t for v in per_seed.values() for t in v['split_times'].values()]
    return sum(t is not None for t in vals), len(vals)


def figure3(T: Table, I: Inputs):
    """Registered verdicts of the Figure 3 sweeps on cohort A seeds, with the original-seed verdict where one exists.
    The original-seed contrast stage and the value pilot are not scored yet; they get no row."""
    c, x = I.json('fig3_cohort_L4.json'), I.json('fig3_cohort_L4x.json')
    o, ofix, ox = I.json('fig3_orig_L4_full.json'), I.json('fig3_orig_L4_full.json'), I.json('fig3_orig_L4x.json')
    o_record = I.json('fig3_orig_L4_v2.json')            # the record before the contrast stage and before the code correction of the payoff test
    sc, sx, so, sofix, sox = ('fig3_cohort_L4.json', 'fig3_cohort_L4x.json', 'fig3_orig_L4_full.json', 'fig3_orig_L4_full.json', 'fig3_orig_L4x.json')
    T.add('RtFScoreFiles', c['n_score_files'], c['n_score_files'], REG, sc, 'n_score_files', 'score files of the cohort L4 analysis', '{:,.0f}')
    # A1 contrast and payoff, the Holm value claim
    ct = c['1_contrast_A1']['test']
    nc = len(c['1_contrast_A1']['rows'])
    T.add('RtFConN', nc, nc, REG, sc, 'len(1_contrast_A1.rows)', 'network-level rows of the contrast test', '{:.0f}')
    T.add('RtFConEffect', ct['effect'], nc, REG, sc, '1_contrast_A1.test.effect', 'contrast A1, effect over the value range', '{:.2f}')
    T.add('RtFConEffectLo', ct['effect_lo'], nc, REG, sc, '1_contrast_A1.test.effect_lo', 'contrast A1, interval lower', '{:.2f}')
    T.add('RtFConEffectHi', ct['effect_hi'], nc, REG, sc, '1_contrast_A1.test.effect_hi', 'contrast A1, interval upper', '{:.2f}')
    T.sci('RtFConP', ct['p_one_sided'], ct['n_seeds'], REG, sc, '1_contrast_A1.test.p_one_sided', 'contrast A1, one-sided p')
    T.add('RtFConSeeds', ct['n_seeds'], ct['n_seeds'], REG, sc, '1_contrast_A1.test.n_seeds', 'seeds in the contrast test', '{:.0f}')
    T.add('RtFConPos', ct['n_positive'], ct['n_seeds'], REG, sc, '1_contrast_A1.test.n_positive', 'seeds with a positive slope, contrast', '{:.0f}')
    hess = any('not positive definite' in w for f in ct['fits'].values() for w in f['warnings'])
    if not hess:
        raise ValueError('the contrast mixed model no longer warns about the Hessian; update the text')
    T.txt('RtFConVerdict', ct['verdict'], 'registered verdict of the contrast A1 test')
    pt = c['2_payoff_A1']['lag_moved']['test']
    npay = len(c['2_payoff_A1']['lag_moved']['rows'])
    T.add('RtFPayN', npay, npay, REG, sc, 'len(2_payoff_A1.lag_moved.rows)', 'network-level rows of the payoff test', '{:.0f}')
    T.add('RtFPayEffect', pt['effect'], npay, REG, sc, '2_payoff_A1.lag_moved.test.effect', 'payoff A1, effect over the value range', '{:.3f}')
    T.add('RtFPayEffectLo', pt['effect_lo'], npay, REG, sc, '2_payoff_A1.lag_moved.test.effect_lo', 'payoff A1, interval lower', '{:.3f}')
    T.add('RtFPayEffectHi', pt['effect_hi'], npay, REG, sc, '2_payoff_A1.lag_moved.test.effect_hi', 'payoff A1, interval upper', '{:.3f}')
    T.add('RtFPayP', pt['p_one_sided'], pt['n_seeds'], REG, sc, '2_payoff_A1.lag_moved.test.p_one_sided', 'payoff A1, one-sided p', '{:.3f}')
    T.add('RtFPayPos', pt['n_positive'], pt['n_seeds'], REG, sc, '2_payoff_A1.lag_moved.test.n_positive', 'seeds with a positive slope, payoff', '{:.0f}')
    T.txt('RtFPayVerdict', pt['verdict'], 'registered verdict of the payoff A1 test')
    vc = c['3_value_claim']
    if vc['value_claim'] or vc['holm_pass'] or vc['rise_in_both']:
        raise ValueError('the value claim is no longer unsupported; update the text')
    T.add('RtFHolmP', vc['p_payoff_max_over_lags'], npay, REG, sc, '3_value_claim.p_payoff_max_over_lags', 'payoff p entering the Holm correction', '{:.3f}')
    T.txt('RtFValueClaim', 'supported' if vc['value_claim'] else 'not supported', 'registered value claim (Holm over contrast and payoff)')
    pa = ofix['2_payoff_A1']['lag_moved']['test']
    T.add('RtFOPayEffect', pa['effect'], len(ofix['2_payoff_A1']['lag_moved']['rows']), REG, sofix, '2_payoff_A1.lag_moved.test.effect', 'payoff A1 on the original seeds, code-corrected test', '{:.3f}')
    T.add('RtFOPayEffectLo', pa['effect_lo'], len(ofix['2_payoff_A1']['lag_moved']['rows']), REG, sofix, '2_payoff_A1.lag_moved.test.effect_lo', 'interval lower', '{:.3f}')
    T.add('RtFOPayEffectHi', pa['effect_hi'], len(ofix['2_payoff_A1']['lag_moved']['rows']), REG, sofix, '2_payoff_A1.lag_moved.test.effect_hi', 'interval upper', '{:.3f}')
    T.add('RtFOPayPos', pa['n_positive'], pa['n_seeds'], REG, sofix, '2_payoff_A1.lag_moved.test.n_positive', 'seeds with a positive slope', '{:.0f}')
    T.txt('RtFOPayVerdict', pa['verdict'], 'verdict of the corrected payoff test on the original seeds')
    T.txt('RtFOPayRecorded', o_record['2_payoff_A1']['lag_moved']['test']['status'], 'status of the payoff test in the record of the original seeds (code defect)')
    # A5 split order, cohort beside original
    def a5(tag, cd, od, key, sub, src_c, src_o, label):
        cc, oo = cd[key][sub], od[key][sub]
        for who, d_, src in (('', cc, src_c), ('O', oo, src_o)):
            n = d_['n_seeds']
            T.add(f'RtF{who}{tag}Tau', d_['mean_tau'], n, REG, src, f'{key}.{sub}.mean_tau', f'{label}, mean Kendall tau', '{:.3f}')
            T.add(f'RtF{who}{tag}P', d_['p'], n, REG, src, f'{key}.{sub}.p', f'{label}, permutation p', '{:.3f}')
            T.add(f'RtF{who}{tag}Pos', d_['n_positive'], n, REG, src, f'{key}.{sub}.n_positive', f'{label}, seeds with tau above 0', '{:.0f}')
            T.txt(f'RtF{who}{tag}Verdict', d_['verdict'], f'{label}, registered verdict')
            T.add(f'RtF{who}{tag}Seeds', n, n, REG, src, f'{key}.{sub}.n_seeds', f'{label}, seeds', '{:.0f}')
    a5('CueA', c, o, '4_cue_lag_A5', 'lag_moved', sc, so, 'A5 cue-lag')
    a5('PayA', c, o, '7_split_order', 'payoff:lag_moved', sc, so, 'A5 payoff')
    a5('PoolA', c, o, '8_pooled_split_order', 'lag_moved', sc, so, 'pooled split order')
    for who, d_, src in (('', c, sc), ('O', o, so)):
        n1, t1 = split_counts(d_['4_cue_lag_A5']['lag_moved']['per_seed'])
        n2, t2 = split_counts(d_['7_split_order']['payoff:lag_moved']['per_seed'])
        T.add(f'RtF{who}CueSplit', n1, t1, REG, src, 'count(non-null split times), 4_cue_lag_A5', 'cue-lag networks that split within training', '{:.0f}')
        T.add(f'RtF{who}CueNets', t1, t1, REG, src, 'count(split times), 4_cue_lag_A5', 'cue-lag networks scored', '{:.0f}')
        T.add(f'RtF{who}PaySplit', n2, t2, REG, src, 'count(non-null split times), 7_split_order payoff', 'payoff networks that split within training', '{:.0f}')
        T.add(f'RtF{who}PayNets', t2, t2, REG, src, 'count(split times), 7_split_order payoff', 'payoff networks scored', '{:.0f}')
    T.add('RtFPoolPairs', c['8_pooled_split_order']['lag_moved']['n_determined_pairs'], c['8_pooled_split_order']['lag_moved']['n_seeds'], REG, sc, '8_pooled_split_order.lag_moved.n_determined_pairs', 'determined pairs in the pooled test', '{:.0f}')
    T.add('RtFOPoolPairs', o['8_pooled_split_order']['lag_moved']['n_determined_pairs'], o['8_pooled_split_order']['lag_moved']['n_seeds'], REG, so, '8_pooled_split_order.lag_moved.n_determined_pairs', 'determined pairs in the pooled test, original seeds (no contrast stage)', '{:.0f}')
    # contrast A5
    cs = c['7_split_order']['contrast']
    T.add('RtFConTau', cs['mean_tau'], cs['n_seeds'], REG, sc, '7_split_order.contrast.mean_tau', 'A5 contrast, mean Kendall tau', '{:.3f}')
    T.add('RtFConTauP', cs['p'], cs['n_seeds'], REG, sc, '7_split_order.contrast.p', 'A5 contrast, permutation p', '{:.4f}')
    T.add('RtFConTauPos', cs['n_positive'], cs['n_seeds'], REG, sc, '7_split_order.contrast.n_positive', 'A5 contrast, seeds with tau above 0', '{:.0f}')
    T.txt('RtFConTauVerdict', cs['verdict'], 'A5 contrast, registered verdict')
    cnt = {}
    for v in cs['per_seed'].values():
        for w, t in v['split_times'].items():
            a_, b_ = cnt.get(w, (0, 0))
            cnt[w] = (a_ + (t is not None), b_ + 1)
    top = max(cnt, key=lambda w: cnt[w][0])
    rest = [w for w in cnt if w != top]
    if top != 'contrast_corrected_c144' or cnt[top][0] != cnt[top][1] or any(cnt[w][0] for w in rest):
        raise ValueError('the contrast splits are no longer c144 only; update the text')
    T.add('RtFTopSplit', cnt[top][0], cnt[top][1], REG, sc, 'count(non-null split times of contrast_corrected_c144)', 'c144 networks that split', '{:.0f}')
    T.add('RtFTopN', cnt[top][1], cnt[top][1], REG, sc, 'count(split times of c144)', 'c144 networks scored', '{:.0f}')
    T.add('RtFLowSplit', sum(cnt[w][0] for w in rest), sum(cnt[w][1] for w in rest), REG, sc, 'count(non-null split times of the other contrast levels)', 'networks of the lower contrast levels that split', '{:.0f}')
    T.add('RtFLowN', sum(cnt[w][1] for w in rest), sum(cnt[w][1] for w in rest), REG, sc, 'count(split times of the other levels)', 'networks of the lower contrast levels scored', '{:.0f}')
    T.add('RtFLowLevels', len(rest), len(rest), REG, sc, 'len(other contrast levels)', 'lower contrast levels', '{:.0f}')
    # the original-seed contrast stage (L4_full): A1, the value claim, A5 contrast, the pooled test
    cto = o['1_contrast_A1']['test']
    noc = len(o['1_contrast_A1']['rows'])
    T.add('RtFOConN', noc, noc, REG, so, 'len(1_contrast_A1.rows)', 'network-level rows of the contrast test, original seeds', '{:.0f}')
    T.add('RtFOConEffect', cto['effect'], noc, REG, so, '1_contrast_A1.test.effect', 'contrast A1 on the original seeds, effect over the value range', '{:.2f}')
    T.add('RtFOConEffectLo', cto['effect_lo'], noc, REG, so, '1_contrast_A1.test.effect_lo', 'interval lower', '{:.2f}')
    T.add('RtFOConEffectHi', cto['effect_hi'], noc, REG, so, '1_contrast_A1.test.effect_hi', 'interval upper', '{:.2f}')
    T.sci('RtFOConP', cto['p_one_sided'], cto['n_seeds'], REG, so, '1_contrast_A1.test.p_one_sided', 'contrast A1, original seeds, one-sided p')
    T.add('RtFOConPos', cto['n_positive'], cto['n_seeds'], REG, so, '1_contrast_A1.test.n_positive', 'seeds with a positive slope, contrast, original seeds', '{:.0f}')
    T.add('RtFOConSeeds', cto['n_seeds'], cto['n_seeds'], REG, so, '1_contrast_A1.test.n_seeds', 'seeds, original', '{:.0f}')
    if not any('not positive definite' in w for f in cto['fits'].values() for w in f['warnings']):
        raise ValueError('the original contrast mixed model no longer warns about the Hessian; update the text')
    T.txt('RtFOConVerdict', cto['verdict'], 'registered verdict of the contrast A1 test, original seeds')
    vo = o['3_value_claim']
    if vo['value_claim'] or vo['holm_pass'] or vo['rise_in_both']:
        raise ValueError('the value claim is true on the original seeds; update the text')
    T.txt('RtFOValueClaim', 'supported' if vo['value_claim'] else 'not supported', 'registered value claim on the original seeds')
    T.add('RtFOHolmP', vo['p_payoff_max_over_lags'], noc, REG, so, '3_value_claim.p_payoff_max_over_lags', 'payoff p entering the Holm correction, original seeds', '{:.2f}')
    cso = o['7_split_order']['contrast']
    T.add('RtFOConTau', cso['mean_tau'], cso['n_seeds'], REG, so, '7_split_order.contrast.mean_tau', 'A5 contrast, original seeds, mean Kendall tau', '{:.3f}')
    T.add('RtFOConTauP', cso['p'], cso['n_seeds'], REG, so, '7_split_order.contrast.p', 'A5 contrast, original seeds, permutation p', '{:.4f}')
    T.add('RtFOConTauPos', cso['n_positive'], cso['n_seeds'], REG, so, '7_split_order.contrast.n_positive', 'A5 contrast, original seeds, seeds with tau above 0', '{:.0f}')
    T.txt('RtFOConTauVerdict', cso['verdict'], 'A5 contrast, original seeds, registered verdict')
    cnt_o = {}
    for v_ in cso['per_seed'].values():
        for w_, t_ in v_['split_times'].items():
            a_, b_ = cnt_o.get(w_, (0, 0))
            cnt_o[w_] = (a_ + (t_ is not None), b_ + 1)
    if cnt_o['contrast_corrected_c144'][0] != cnt_o['contrast_corrected_c144'][1] or any(v_[0] for w_, v_ in cnt_o.items() if w_ != 'contrast_corrected_c144'):
        raise ValueError('the original contrast splits are no longer c144 only; update the text')
    T.add('RtFOTopSplit', cnt_o['contrast_corrected_c144'][0], cnt_o['contrast_corrected_c144'][1], REG, so, 'count(non-null split times of c144), original', 'c144 networks that split, original seeds', '{:.0f}')
    T.add('RtFOTopN', cnt_o['contrast_corrected_c144'][1], cnt_o['contrast_corrected_c144'][1], REG, so, 'count(split times of c144), original', 'c144 networks scored, original seeds', '{:.0f}')
    T.add('RtFOLowSplit', sum(v_[0] for w_, v_ in cnt_o.items() if w_ != 'contrast_corrected_c144'), sum(v_[1] for w_, v_ in cnt_o.items() if w_ != 'contrast_corrected_c144'), REG, so, 'count(non-null split times of the other levels), original', 'networks of the lower levels that split, original seeds', '{:.0f}')
    T.add('RtFOLowN', sum(v_[1] for w_, v_ in cnt_o.items() if w_ != 'contrast_corrected_c144'), sum(v_[1] for w_, v_ in cnt_o.items() if w_ != 'contrast_corrected_c144'), REG, so, 'count(split times of the other levels), original', 'networks of the lower levels, original seeds', '{:.0f}')
    # the value comparison against a general account (post hoc)
    V = c['8_pooled_split_order']['lag_moved']['V']
    pcnt = {}
    for v in c['7_split_order']['payoff:lag_moved']['per_seed'].values():
        for w, t in v['split_times'].items():
            a_, b_ = pcnt.get(w, (0, 0))
            pcnt[w] = (a_ + (t is not None), b_ + 1)
    T.sci('RtFVcon', V['contrast_corrected_c144'], cnt[top][1], POST, sc, '8_pooled_split_order.lag_moved.V[contrast_corrected_c144]', 'mean 5-step value V5 of the c144 world')
    T.sci('RtFVpay', V['l4_payoff_views_v16'], pcnt['l4_payoff_views_v16'][1], POST, sc, '8_pooled_split_order.lag_moved.V[l4_payoff_views_v16]', 'mean 5-step value V5 of the payoff v16 world')
    T.add('RtFVsixSplit', pcnt['l4_payoff_views_v16'][0], pcnt['l4_payoff_views_v16'][1], POST, sc, 'count(non-null split times of l4_payoff_views_v16)', 'payoff v16 networks that split', '{:.0f}')
    T.add('RtFVsixN', pcnt['l4_payoff_views_v16'][1], pcnt['l4_payoff_views_v16'][1], POST, sc, 'count(split times of v16)', 'payoff v16 networks scored', '{:.0f}')
    T.add('RtFVfold', V['l4_payoff_views_v16'] / V['contrast_corrected_c144'], 1, POST, sc, 'V[v16] / V[c144]', 'fold by which the payoff v16 world exceeds the c144 world in V5', '{:.0f}')
    if not (V['contrast_corrected_c144'] < V['l4_payoff_views_v16'] and cnt[top][0] > pcnt['l4_payoff_views_v16'][0]):
        raise ValueError('c144 no longer has lower V5 and more splits than v16; update the text')
    T.txt('RtFConTarget', c['1_contrast_A1']['target'], 'target of the contrast scores')
    T.txt('RtFPayTarget', c['2_payoff_A1']['lag_moved']['target'], 'target of the payoff scores')
    # plateau and L4x
    for who, d_, src in (('', c, sc), ('O', o, so)):
        pl = d_['6_plateau']
        T.add(f'RtF{who}PlatN', len(pl), len(pl), REG, src, 'len(6_plateau)', 'plateau tests', '{:.0f}')
        T.add(f'RtF{who}PlatYes', sum(v.get('verdict') == 'plateaued' for v in pl.values()), len(pl), REG, src, 'count(6_plateau[*].verdict == plateaued)', 'tests that read plateaued', '{:.0f}')
        T.add(f'RtF{who}PlatNo', sum(v.get('verdict') == 'inconclusive' for v in pl.values()), len(pl), REG, src, 'count(6_plateau[*].verdict == inconclusive)', 'tests that read inconclusive', '{:.0f}')
    for who, d_, src in (('', x, sx), ('O', ox, sox)):
        sub = d_['10_L4x_six_lag_A5']['lag_moved']
        n3, t3 = split_counts(sub['per_seed'])
        T.add(f'RtF{who}LxTau', sub['mean_tau'], sub['n_seeds'], REG, src, '10_L4x_six_lag_A5.lag_moved.mean_tau', 'six-lag A5, mean Kendall tau', '{:.3f}')
        T.add(f'RtF{who}LxP', sub['p'], sub['n_seeds'], REG, src, '10_L4x_six_lag_A5.lag_moved.p', 'six-lag A5, permutation p', '{:.3f}')
        T.add(f'RtF{who}LxPos', sub['n_positive'], sub['n_seeds'], REG, src, '10_L4x_six_lag_A5.lag_moved.n_positive', 'six-lag A5, seeds with tau above 0', '{:.0f}')
        T.add(f'RtF{who}LxSplit', n3, t3, REG, src, 'count(non-null split times), 10_L4x', 'six-lag networks that split', '{:.0f}')
        T.add(f'RtF{who}LxNets', t3, t3, REG, src, 'count(split times), 10_L4x', 'six-lag networks scored', '{:.0f}')
        T.txt(f'RtF{who}LxVerdict', sub['verdict'], 'six-lag A5, registered verdict')
    # the split instrument: false splits and a lag-dependent floor (real-state planted test)
    dg = I.json('l4_diag_summary_real.json')['levels']
    for L, tag in (('l4_value_zero_L8', 'Eight'), ('l4_value_zero_L32', 'ThirtyTwo')):
        sr = dg[L]['levels']['0.0']['split_rule']
        T.add(f'RtFFalse{tag}', round(sr['rate'] * sr['n']), sr['n'], REG, 'l4_diag_summary_real.json', f'levels[{L}].levels[0.0].split_rule', f'false splits at planted strength 0, {L}', '{:.0f}')
        T.add(f'RtFFalseN{tag}', sr['n'], sr['n'], REG, 'l4_diag_summary_real.json', f'levels[{L}].levels[0.0].split_rule.n', 'draws', '{:.0f}')
        pts = dict((str(a_), b_) for a_, b_ in dg[L]['curve']['points'])
        T.add(f'RtFRec{tag}', pts['0.5'], 5, REG, 'l4_diag_summary_real.json', f'levels[{L}].curve.points[0.5]', f'rho at lag 4 recovered at planted 0.5, {L}', '{:.2f}')
    T.add('RtFRecPlanted', 0.5, 1, REG, 'l4_diag_summary_real.json', "curve.points key '0.5'", 'planted strength read in the recovery comparison', '{:.1f}')


# ---------------------------------------------------------------- 11e. planted finite holds in five worlds (registered), anchor subset
PL_WORLDS = {'rooms_translation': 'Rooms', 'compartments_full': 'ATwo', 'y3_wall_n1_r1': 'Wall', 'y3_odour_n1_r1': 'Odour', 'cue_delay_20': 'CueTwenty'}
PL_T = {'0.0': 'Zero', '3.0': 'Three', '10.0': 'Ten', '30.0': 'Thirty', '100.0': 'Hundred'}


def planted(T: Table, I: Inputs):
    d = I.json('planted_score.json')
    reg = I.json('planted_registration.json')
    src = 'planted_score.json'
    arm = d['at_required_median']
    if set(arm) != set(PL_WORLDS):
        raise ValueError('the planted worlds changed')
    T.add('RtPlWorlds', len(arm), len(arm), REG, src, 'len(at_required_median)', 'worlds with planted finite holds', '{:.0f}')
    for w, tag in PL_WORLDS.items():
        T.add(f'RtPlLag{tag}', arm[w]['lag'], 1, REG, src, f'at_required_median[{w}].lag', f'required median lag used for the planted ratio, {w}', '{:.0f}')
        for t, tt in PL_T.items():
            T.add(f'RtPl{tag}{tt}', arm[w]['rho'][t], 1, REG, src, f'at_required_median[{w}].rho[{t}]', f'planted ratio at the required median lag, T = {t}, {w}, one planted network', '{:.3f}')
    T.add('RtPlMonotone', sum(bool(v) for v in d['Q1_monotone'].values()), len(d['Q1_monotone']), REG, src, 'count(Q1_monotone)', 'worlds in which the planted ratio is monotone in T (registered Q1)', '{:.0f}')
    T.txt('RtPlQOneVerdict', 'pass' if d['Q1_all'] else 'fail', 'registered Q1 verdict')
    T.add('RtPlQTwoBar', float(re.search(r'<= ([0-9.]+) for each T', reg['Q2a']['bar']).group(1)), 1, REG, 'planted_registration.json', 'Q2a.bar', 'registered bound on the spread across worlds at the same T', '{:.1f}')
    for t, tt in (('3.0', 'Three'), ('10.0', 'Ten'), ('30.0', 'Thirty'), ('100.0', 'Hundred')):
        T.add(f'RtPlSpread{tt}', d['Q2a_spread'][t], len(arm), REG, src, f'Q2a_spread[{t}]', f'largest minus smallest planted ratio across worlds at T = {t}', '{:.3f}')
    T.add('RtPlSpreadMax', max(d['Q2a_spread'].values()), len(arm), REG, src, 'max(Q2a_spread)', 'largest spread across worlds at one T', '{:.3f}')
    if d['Q2a_within_0_1']:
        raise ValueError('Q2a no longer fails; update the text')
    T.txt('RtPlQTwoAVerdict', 'fail', 'registered Q2a verdict (spread within the bound at every T)')
    cells = len(d['Q2b'])
    within = sum(c['spread'] <= 0.1 for c in d['Q2b'])
    T.add('RtPlQTwoBWithin', within, cells, REG, src, 'count(Q2b[*].spread <= 0.1)', 'matched-lag cells whose spread across worlds is within the bound', '{:.0f}')
    T.add('RtPlQTwoBCells', cells, cells, REG, src, 'len(Q2b)', 'matched-lag cells (bin and T) with at least three worlds', '{:.0f}')
    cb = d['class_bars']
    low = [v['0.3'] for v in cb.values()]
    hi = [v['0.8'] for v in cb.values() if not str(v['0.8']).startswith('>')]
    T.add('RtPlBarLowMin', min(low), len(low), REG, src, 'min(class_bars[*][0.3])', 'smallest planted T at which the ratio reads the lower class bar', '{:.1f}')
    T.add('RtPlBarLowMax', max(low), len(low), REG, src, 'max(class_bars[*][0.3])', 'largest planted T at which the ratio reads the lower class bar', '{:.0f}')
    T.add('RtPlBarHighMin', min(hi), len(hi), REG, src, 'min(class_bars[*][0.8] numeric)', 'smallest planted T at which the ratio reads the upper class bar', '{:.0f}')
    T.add('RtPlBarHighBeyond', sum(str(v['0.8']).startswith('>') for v in cb.values()), len(cb), REG, src, "count(class_bars[*][0.8] starts with '>')", 'worlds whose ratio does not reach the upper bar by T = 100', '{:.0f}')
    od = [r for r in d['rows'] if r['world'] == 'y3_odour_n1_r1' and r['T'] == 0.0]
    f = {round(r['lag']): r['F_ideal'] for r in od}
    T.add('RtPlOdourFOne', f[1], 1, REG, src, 'rows[odour, T=0, lag 1].F_ideal', 'ideal switch in the odour world at lag 1', '{:.2f}')
    T.add('RtPlOdourFEight', f[8], 1, REG, src, 'rows[odour, T=0, lag 8].F_ideal', 'ideal switch in the odour world at lag 8', '{:.2f}')
    # anchor subset: the six original networks rescored on the anchors the ideal keeps
    a = I.json('planted_anchor_subset.json')['rows']
    srcA = 'planted_anchor_subset.json'
    T.add('RtAnN', len(a), len(a), EXP, srcA, 'len(rows)', 'original networks rescored on the ideal\'s anchors', '{:.0f}')
    T.add('RtAnRise', sum(r['rho_ideal_anchors'] > r['rho_all'] for r in a), len(a), EXP, srcA, 'count(rho_ideal_anchors > rho_all)', 'networks whose ratio rises on the ideal\'s anchors', '{:.0f}')
    odr = max((r for r in a if r['world'] == 'y3_odour_n1_r1'), key=lambda r: r['rho_ideal_anchors'] - r['rho_all'])
    T.add('RtAnOdourAll', odr['rho_all'], 1, EXP, srcA, 'odour row with the largest rise: rho_all', 'ratio on all anchors, odour network with the largest rise', '{:.3f}')
    T.add('RtAnOdourIdeal', odr['rho_ideal_anchors'], 1, EXP, srcA, 'odour row with the largest rise: rho_ideal_anchors', 'ratio on the ideal\'s anchors, same network', '{:.3f}')
    T.add('RtAnFactor', max(r['rho_ideal_anchors'] / r['rho_all'] for r in a), len(a), EXP, srcA, 'max(rho_ideal_anchors / rho_all)', 'largest ratio between the ratio on the ideal\'s anchors and on all anchors', '{:.1f}')
    if any(len(r['curve_all']) != len(r['curve_sub']) for r in a):
        raise ValueError('curve_all and curve_sub differ in their number of bins')
    for w, tag in (('y3_wall_n1_r1', 'Wall'), ('y3_odour_n1_r1', 'Odour')):
        T.add(f'RtAnKeptBin{tag}', min(sb[2] / al[2] for r in a if r['world'] == w for al, sb in zip(r['curve_all'], r['curve_sub'])), sum(r['world'] == w for r in a), EXP, srcA,
              f'min over {w} rows and bins of curve_sub[bin][2] / curve_all[bin][2] (bins paired by index)', f'smallest share of the anchors of one lag bin that the ideal keeps, {w}', '{:.3f}')
    T.add('RtAnKept', min(r['kept_fraction'] for r in a), len(a), EXP, srcA, 'min(rows[*].kept_fraction)', 'smallest fraction of anchors that the ideal keeps', '{:.2f}')


# ---------------------------------------------------------------- 11f. matched-anchor check of the fresh-seed confirmation (registered)
def matched(T: Table, I: Inputs):
    """Robustness on the same networks: the ratio recomputed on the anchors that the planted ideal keeps. Not a replication."""
    d = I.json('matched_score.json')
    src = 'matched_score.json'
    names = {'L>orig wall': 'LWall', 'L>orig odour': 'LOdour', 'E<orig wall': 'EWall'}
    prim = {names[t['test']]: t for t in d['primary']}
    if set(prim) != set(names.values()) or not all(d['robust'].values()):
        raise ValueError('a matched-anchor contrast no longer passes; update the text')
    for tag, t in prim.items():
        T.add(f'RtMa{tag}Pos', t['n_positive'], t['n'], REG, src, f'primary[{tag}].n_positive', f'pairs in the predicted direction on matched anchors, {tag}', '{:.0f}')
        T.add(f'RtMa{tag}P', t['p'], t['n'], REG, src, f'primary[{tag}].p', f'exact one-sided sign-flip p on matched anchors, {tag}', '{:.4f}')
        T.add(f'RtMa{tag}Holm', t['p_holm'], t['n'], REG, src, f'primary[{tag}].p_holm', f'Holm-adjusted p on matched anchors, {tag}', '{:.4f}')
        T.add(f'RtMa{tag}Med', t['median_signed_diff'], t['n'], REG, src, f'primary[{tag}].median_signed_diff', f'median paired difference on matched anchors, {tag}', '{:.3f}')
        T.add(f'RtMa{tag}Lo', t['median_ci95'][0], t['n'], REG, src, f'primary[{tag}].median_ci95[0]', f'bootstrap interval lower, {tag}', '{:.3f}')
        T.add(f'RtMa{tag}Hi', t['median_ci95'][1], t['n'], REG, src, f'primary[{tag}].median_ci95[1]', f'bootstrap interval upper, {tag}', '{:.3f}')
    odd = prim['LOdour']['diffs']
    if min(odd, key=odd.get) != '28' or odd['28'] >= 0:
        raise ValueError('seed 28 no longer reverses in the odour world; update the text')
    T.add('RtMaOdourReverse', odd['28'], 1, REG, src, 'primary[LOdour].diffs["28"]', 'arm L minus original in the odour world on matched anchors, seed 28', '{:+.3f}')
    nets = d['networks']
    if any(x['gate'] != 'pass' for x in nets):
        raise ValueError('a matched-anchor gate failed')
    T.add('RtMaNets', len(nets), len(nets), REG, src, 'len(networks)', 'networks rescored on matched anchors, all gates passed', '{:.0f}')
    for (arm, w), tag in ((('orig', 'y3_wall_n1_r1'), 'OrigWall'), (('L', 'y3_wall_n1_r1'), 'LWall'), (('E', 'y3_wall_n1_r1'), 'EWall'),
                          (('orig', 'y3_odour_n1_r1'), 'OrigOdour'), (('L', 'y3_odour_n1_r1'), 'LOdour')):
        grp = [x for x in nets if x['arm'] == arm and x['world'] == w]
        T.add(f'RtMaPub{tag}', float(np.median([x['rho_published'] for x in grp])), len(grp), REG, src, f'median(networks[{arm},{w}].rho_published)', f'published ratio, median, {arm}, {w}')
        T.add(f'RtMaMat{tag}', float(np.median([x['rho_matched'] for x in grp])), len(grp), REG, src, f'median(networks[{arm},{w}].rho_matched)', f'matched-anchor ratio, median, {arm}, {w}')
        if w == 'y3_odour_n1_r1':
            T.add(f'RtMaRise{tag}', sum(x['rho_matched'] > x['rho_published'] for x in grp), len(grp), REG, src, f'count(rho_matched > rho_published), {arm}, {w}', f'odour networks whose ratio rises on matched anchors, {arm}', '{:.0f}')
    odour = [x for x in nets if x['world'] == 'y3_odour_n1_r1']
    T.add('RtMaRiseOdour', sum(x['rho_matched'] > x['rho_published'] for x in odour), len(odour), REG, src, 'count(rho_matched > rho_published | odour)', 'odour networks whose ratio rises on matched anchors', '{:.0f}')
    T.add('RtMaOdourN', len(odour), len(odour), REG, src, 'count(odour networks)', 'odour networks rescored', '{:.0f}')
    ks = d['kept_shares']
    T.add('RtMaKeptMin', min(k['kept_anchors'] for k in ks), len(ks), REG, src, 'min(kept_shares[*].kept_anchors)', 'smallest share of anchors that the ideal keeps', '{:.2f}')
    T.add('RtMaKeptMax', max(k['kept_anchors'] for k in ks), len(ks), REG, src, 'max(kept_shares[*].kept_anchors)', 'largest share of anchors that the ideal keeps', '{:.2f}')


# ---------------------------------------------------------------- 11g. matched anchors for extended training and the gated cell
def matched_two(T: Table, I: Inputs):
    """Published and matched-anchor values of the extended-training and gated-cell networks. Registered readings are unchanged."""
    d = I.json('matched2_score.json')
    src = 'matched2_score.json'
    if d['gates_failed'] or any(d['readings_changed'].values()) or not d['all_anchor_reproduces_registered']:
        raise ValueError('a matched2 gate failed or a registered reading changed; update the text')
    T.add('RtMbGates', len(d['networks']), len(d['networks']), REG, src, 'len(networks), gates_failed empty', 'networks rescored on matched anchors, no gate failure', '{:.0f}')
    e = d['extended']
    for kind, tag in (('all', 'Pub'), ('matched', 'Mat')):
        k = e[kind]
        T.add(f'RtMbExt{tag}', k['delta_6']['mean'], 6, REG, src, f'extended.{kind}.delta_6.mean', f'rise from 80,000 to 320,000 updates, all six networks, {kind} anchors')
        T.add(f'RtMbExt{tag}Lo', k['delta_6']['ci95'][0], 6, REG, src, f'extended.{kind}.delta_6.ci95[0]', 'interval lower')
        T.add(f'RtMbExt{tag}Hi', k['delta_6']['ci95'][1], 6, REG, src, f'extended.{kind}.delta_6.ci95[1]', 'interval upper')
        for w, wt in (('y3_wall_n1_r1', 'Wall'), ('y3_odour_n1_r1', 'Odour')):
            wm = k['world_means'][w]
            for ck, ct in (('80000', 'A'), ('160000', 'B'), ('320000', 'C')):
                T.add(f'RtMbExt{tag}{wt}{ct}', wm[ck], 3, REG, src, f'extended.{kind}.world_means[{w}][{ck}]', f'ratio at {ck} updates, {w}, {kind} anchors, mean of networks')
        wm = k['world_means']['y3_wall_n1_r1']
        T.add(f'RtMbExt{tag}WallLate', wm['320000'] - wm['160000'], 3, REG, src, f'extended.{kind}.world_means[wall] 320000 - 160000', f'wall ratio change from 160,000 to 320,000 updates, {kind} anchors', '{:+.3f}')
    ext = [n for n in d['networks'] if n['set'] == 'extended']
    for sd, ct in ((20, 'A'), (21, 'B'), (22, 'C')):
        v = {n['step']: n['rho_matched'] for n in ext if n['world'] == 'y3_wall_n1_r1' and n['seed'] == sd}
        T.add(f'RtMbExtMatWallLate{ct}', v['320000'] - v['160000'], 1, REG, src, f'wall network of seed {sd}: rho_matched at 320000 minus at 160000', f'matched-anchor ratio change from 160,000 to 320,000 updates, wall network {ct}', '{:+.3f}')
    for key, tag in (('rho_all', 'Pub'), ('rho_matched', 'Mat')):
        fall = 0
        for sd in (20, 21, 22):
            v = {n['step']: n[key] for n in ext if n['world'] == 'y3_odour_n1_r1' and n['seed'] == sd}
            fall += v['320000'] < v['160000']
        T.add(f'RtMbOdourFall{tag}', fall, 3, REG, src, f'count(odour networks with {key} at 320000 < 160000)', 'odour networks whose ratio falls from 160,000 to 320,000 updates', '{:.0f}')
    for kind in ('all', 'matched'):
        for rd, v in e[kind]['readings'].items():
            T.txt(f'RtMbRead{kind.capitalize()}{"".join(x.capitalize() for x in rd.split("_"))}', 'true' if v else 'false', f'registered reading {rd}, {kind} anchors')
    # gated cell: values only, paired by seed, no significance claim
    g = [n for n in d['networks'] if n['set'] == 'gru']
    pairs = 0
    both = {'rho_all': 0, 'rho_matched': 0}
    for w in ('y3_wall_n1_r1', 'y3_odour_n1_r1', 'y3_vision_patch'):
        o = {n['seed']: n for n in g if n['arm'] == 'orig' and n['world'] == w}
        r = {n['seed']: n for n in g if n['arm'] == 'gru' and n['world'] == w}
        if set(o) != set(r):
            raise ValueError('gated-cell and original seeds differ')
        tag = TEN[w]
        T.add(f'RtMbGru{tag}N', len(o), len(o), REG, src, f'count(gru seeds, {w})', f'seeds in the gated-cell comparison, {w}', '{:.0f}')
        for key, kt in (('rho_all', 'Pub'), ('rho_matched', 'Mat')):
            T.add(f'RtMbGru{tag}{kt}Min', min(r[k][key] for k in r), len(r), REG, src, f'min(gru {key}, {w})', f'smallest gated-cell ratio, {kt}', '{:.3f}')
            T.add(f'RtMbGru{tag}{kt}Max', max(r[k][key] for k in r), len(r), REG, src, f'max(gru {key}, {w})', f'largest gated-cell ratio, {kt}', '{:.3f}')
            T.add(f'RtMbOrig{tag}{kt}Min', min(o[k][key] for k in o), len(o), REG, src, f'min(orig {key}, {w})', f'smallest original ratio, {kt}', '{:.3f}')
            T.add(f'RtMbOrig{tag}{kt}Max', max(o[k][key] for k in o), len(o), REG, src, f'max(orig {key}, {w})', f'largest original ratio, {kt}', '{:.3f}')
            both[key] += sum(r[k][key] > o[k][key] for k in r)
        pairs += len(o)
    T.add('RtMbGruPairs', pairs, pairs, REG, src, 'count(gru and original pairs by seed)', 'gated-cell and original pairs', '{:.0f}')
    T.add('RtMbGruAbovePub', both['rho_all'], pairs, REG, src, 'count(gru rho_all > orig rho_all)', 'pairs with the gated cell above the original, published', '{:.0f}')
    T.add('RtMbGruAboveMat', both['rho_matched'], pairs, REG, src, 'count(gru rho_matched > orig rho_matched)', 'pairs with the gated cell above the original, matched anchors', '{:.0f}')


# ---------------------------------------------------------------- 11h. geometry numbers (no text yet: the paper structure is the owner's decision)
G_SRC = {'C': ('fig5_cohort_summary.json', 'cohort A seeds'), 'O': ('fig5_original_summary.json', 'original seeds 20-24'), 'S': ('fig5_step0_summary.json', 'untrained networks (step 0), original seeds')}
G_ROOMS = {'g4_rooms_x1': 'RoomsOne', 'g4_rooms_x2': 'RoomsTwo', 'g4_rooms_x4': 'RoomsFour'}
G_WORLD = {'g1_barrier_18': 'BarrierEighteen', 'g1_box_18': 'BoxEighteen', 'g1_box_a1': 'BoxAOne', 'g1_box_a2': 'BoxATwo', 'g1_box_a4': 'BoxAFour', 'g1_box_b2': 'BoxBTwo',
           'g4_arena_x1': 'ArenaOne', 'g4_arena_x2': 'ArenaTwo', 'g4_arena_x4': 'ArenaFour', 'g4_arena_x2_timescaled': 'ArenaTwoTs', 'g4_arena_x4_timescaled': 'ArenaFourTs',
           'g4_rooms_x1': 'RoomsOne', 'g4_rooms_x2': 'RoomsTwo', 'g4_rooms_x4': 'RoomsFour', 'g4_rooms_x2_timescaled': 'RoomsTwoTs', 'g4_rooms_x4_timescaled': 'RoomsFourTs'}
G3_WORLD = {'g3_annulus_s1': 'Annulus', 'g3_irregular_n8': 'Irregular', 'g3_loops_l8': 'Maze', 'g3_mirror': 'Mirror', 'g3_rectangle': 'Rectangle', 'g3_tree_c8': 'Tree'}
PARTIAL = 'pred_k5|view,euclid,geodesic,sr'      # the figure 5 partial that carries the SR control (the ledger's per-world differences)
PARTIAL_G3 = 'pred_k5|view,euclid,geodesic'      # the registered G3 primary (no SR control)


def t_interval(x):
    x = np.asarray(x, float)
    m = x.mean()
    h = stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
    return float(m), float(m - h), float(m + h)


def geometry(T: Table, I: Inputs):
    """Registered outcomes O1 to O3 of figure 5 for the cohort, the original seeds and step 0, trained minus step 0 (paired), field
    areas, and G3 trained and at step 0. The untrained baseline is always beside the trained value."""
    for k, (name, what) in G_SRC.items():
        d = I.json(name)
        o = d['outcomes']
        n = d['n_networks']
        T.add(f'RtG{k}Nets', n, n, REG, name, 'n_networks', f'networks in the figure 5 summary, {what}', '{:.0f}')
        T.txt(f'RtG{k}Registration', d['registration'], f'registration file named in the summary, {what}')
        for w, tag in G_ROOMS.items():
            c = o[f'O1_{w}']
            for part, pt in (('primary', 'Part'), ('view_control', 'View')):
                interval(T, f'RtG{k}One{pt}{tag}', c[part], c[part]['n'], REG, name, f'outcomes.O1_{w}.{part}', f'O1 {part}, {w}, {what}')
            T.txt(f'RtG{k}OnePass{tag}', 'pass' if c['pass'] else 'fail', f'O1 rule for {w}, {what}')
        T.txt(f'RtG{k}OneAll', 'pass' if o['O1_all_three_pass'] else 'fail', f'O1, all three room sizes, {what}')
        for key, tag in (('O2_elongation_a4_minus_a1', 'Two'), ('O2b_elongation_a2_minus_a1', 'TwoB'), ('O2c_elongation_b2_minus_a1', 'TwoC'), ('O3_second_field_barrier_minus_open', 'Three')):
            c = o[key]['interval']
            interval(T, f'RtG{k}{tag}', c, c['n'], REG, name, f'outcomes.{key}.interval', f'{key}, {what}')
            if 'pass' in o[key]:
                T.txt(f'RtG{k}{tag}Pass', 'pass' if o[key]['pass'] else 'fail', f'{key} rule, {what}')
        for w, tag in G_WORLD.items():
            key = f'G4_field_area_{w}'
            if key in o:
                interval(T, f'RtG{k}Area{tag}', o[key], o[key]['n'], REG, name, f'outcomes.{key}', f'median field area, {w}, {what}', fmt='{:.1f}')
    # trained minus untrained, paired by seed, original seeds (post hoc)
    t3 = {x['world']: x for x in I.json('untrained_task3_trained_vs_untrained.json') if x['figure'] == 'fig5'}
    names = {'O1_g4_rooms_x1_partial': 'OnePartRoomsOne', 'O1_g4_rooms_x2_partial': 'OnePartRoomsTwo', 'O1_g4_rooms_x4_partial': 'OnePartRoomsFour',
             'O1_g4_rooms_x1_view_control': 'OneViewRoomsOne', 'O1_g4_rooms_x2_view_control': 'OneViewRoomsTwo', 'O1_g4_rooms_x4_view_control': 'OneViewRoomsFour',
             'O2_elongation_a4_minus_a1': 'Two', 'O2b_elongation_a2_minus_a1': 'TwoB', 'O2c_elongation_b2_minus_a1': 'TwoC', 'O3_second_field_barrier_minus_open': 'Three'}
    if set(t3) != set(names):
        raise ValueError('the figure 5 entries of the trained-minus-untrained file changed')
    src = 'untrained_task3_trained_vs_untrained.json'
    for w, tag in names.items():
        x = t3[w]
        T.add(f'RtGD{tag}Trained', x['trained']['mean'], x['trained']['n'], POST, src, f'{w}.trained.mean', f'{w}, trained, original seeds')
        T.add(f'RtGD{tag}Untrained', x['untrained']['mean'], x['untrained']['n'], POST, src, f'{w}.untrained.mean', f'{w}, step 0, original seeds')
        interval(T, f'RtGD{tag}', x['difference'], x['difference']['n'], POST, src, f'{w}.difference', f'{w}, trained minus step 0, paired by seed')
    # per world, trained minus step 0 of the partial, from the parts (the ledger's 16 worlds, 12 distinct)
    def parts(folder):
        out: dict = {}
        for name in sorted(I.manifest):
            if name.startswith(f'geometry_parts/{folder}/'):
                j = I.json(name)
                out.setdefault(j['world'], {})[j['seed']] = j
        return out
    po, ps = parts('f5_original'), parts('f5_step0')
    if set(po) != set(G_WORLD) or set(ps) != set(G_WORLD):
        raise ValueError('the figure 5 worlds in the parts changed')
    fall = unch = rise = 0
    falls = []
    for w, tag in G_WORLD.items():
        seeds = sorted(set(po[w]) & set(ps[w]))
        dif = [po[w][q]['g3']['partial'][PARTIAL] - ps[w][q]['g3']['partial'][PARTIAL] for q in seeds]
        m, lo, hi = t_interval(dif)
        T.add(f'RtGW{tag}', m, len(seeds), POST, f'geometry_parts/f5_original', f'mean over seeds of partial[{PARTIAL}] (original) - (step 0), {w}', f'trained minus step 0, predictive-distance partial, {w}')
        T.add(f'RtGW{tag}Lo', lo, len(seeds), POST, 'geometry_parts/f5_original', 'paired t-interval lower', f'{w}, interval lower')
        T.add(f'RtGW{tag}Hi', hi, len(seeds), POST, 'geometry_parts/f5_original', 'paired t-interval upper', f'{w}, interval upper')
        if 'timescaled' not in w:
            if hi < 0:
                fall += 1
                falls.append(m)
            elif lo > 0:
                rise += 1
            else:
                unch += 1
    T.add('RtGWorlds', fall + unch + rise, 5, POST, 'geometry_parts/f5_original', "count(worlds without 'timescaled')", 'distinct registered worlds (four timescaled twins share step-0 networks and are not registered)', '{:.0f}')
    T.add('RtGWFall', fall, 5, POST, 'geometry_parts/f5_original', 'count(interval below 0)', 'distinct worlds in which the partial falls with training', '{:.0f}')
    T.add('RtGWUnchanged', unch, 5, POST, 'geometry_parts/f5_original', 'count(interval holds 0)', 'distinct worlds in which the partial is unchanged', '{:.0f}')
    T.add('RtGWRise', rise, 5, POST, 'geometry_parts/f5_original', 'count(interval above 0)', 'distinct worlds in which the partial rises with training', '{:.0f}')
    T.add('RtGWFallMin', min(falls), fall, POST, 'geometry_parts/f5_original', 'min(falling differences)', 'most negative falling difference', '{:.3f}')
    T.add('RtGWFallMax', max(falls), fall, POST, 'geometry_parts/f5_original', 'max(falling differences)', 'least negative falling difference', '{:.3f}')
    # G3 originals, trained and at step 0 (the registration gives a direction and no pass rule)
    g_t, g_s = parts('g3_trained'), parts('g3_step0')
    if set(g_t) != set(G3_WORLD) or set(g_s) != set(G3_WORLD):
        raise ValueError('the G3 worlds changed')
    neg = 0
    view_neg = 0
    view_below = 0
    diffs = []
    for w, tag in G3_WORLD.items():
        seeds = sorted(set(g_t[w]) & set(g_s[w]))
        tr = [g_t[w][q]['g3']['partial'][PARTIAL_G3] for q in seeds]
        s0 = [g_s[w][q]['g3']['partial'][PARTIAL_G3] for q in seeds]
        for lab, vals in (('Trained', tr), ('Step', s0)):
            m, lo, hi = t_interval(vals)
            T.add(f'RtGThree{lab}{tag}', m, len(seeds), POST if lab == 'Step' else REG, f'geometry_parts/g3_{"trained" if lab == "Trained" else "step0"}', f'mean over seeds of partial[{PARTIAL_G3}], {w}', f'G3 predictive-distance partial, {lab}, {w}')
            T.add(f'RtGThree{lab}{tag}Lo', lo, len(seeds), REG, 'geometry_parts/g3_trained', 'paired t-interval lower', f'{w} {lab}, interval lower')
            T.add(f'RtGThree{lab}{tag}Hi', hi, len(seeds), REG, 'geometry_parts/g3_trained', 'paired t-interval upper', f'{w} {lab}, interval upper')
        m, lo, hi = t_interval(np.array(tr) - np.array(s0))
        T.add(f'RtGThreeDiff{tag}', m, len(seeds), POST, 'geometry_parts/g3_trained', f'mean over seeds of (trained - step 0), {w}', f'G3 partial, trained minus step 0, {w}')
        T.add(f'RtGThreeDiff{tag}Lo', lo, len(seeds), POST, 'geometry_parts/g3_trained', 'paired t-interval lower', 'interval lower')
        T.add(f'RtGThreeDiff{tag}Hi', hi, len(seeds), POST, 'geometry_parts/g3_trained', 'paired t-interval upper', 'interval upper')
        neg += m < 0
        diffs.append(m)
        # the figure 5 view control: rho(pred_k5) minus rho(predv_k0) per network, as stored; 95% t-interval over the networks
        for q in seeds:
            gq = g_t[w][q]['g3']
            if abs(gq['view_control'] - (gq['rho']['pred_k5'] - gq['rho']['predv_k0'])) > 1e-9:
                raise ValueError(f'the stored view control of {w} seed {q} is not rho(pred_k5) - rho(predv_k0)')
        vm, vlo, vhi = t_interval([g_t[w][q]['g3']['view_control'] for q in seeds])
        T.add(f'RtGThreeViewCtl{tag}', vm, len(seeds), REG, 'geometry_parts/g3_trained', f'mean over seeds of view_control = rho(pred_k5) - rho(predv_k0), {w}', f'G3 view control, trained, {w}')
        T.add(f'RtGThreeViewCtl{tag}Lo', vlo, len(seeds), REG, 'geometry_parts/g3_trained', '95% t-interval lower', f'{w} view control, interval lower')
        T.add(f'RtGThreeViewCtl{tag}Hi', vhi, len(seeds), REG, 'geometry_parts/g3_trained', '95% t-interval upper', f'{w} view control, interval upper')
        view_neg += vm < 0
        view_below += vhi < 0
    T.add('RtGThreeWorlds', len(G3_WORLD), 5, REG, 'geometry_parts/g3_trained', 'len(worlds)', 'G3 worlds', '{:.0f}')
    T.add('RtGThreeNets', sum(len(v) for v in g_t.values()), sum(len(v) for v in g_t.values()), REG, 'geometry_parts/g3_trained', 'count(parts)', 'G3 networks, trained', '{:.0f}')
    T.add('RtGThreeNeg', neg, len(G3_WORLD), POST, 'geometry_parts/g3_trained', 'count(mean trained - step 0 < 0)', 'G3 worlds in which training lowers the partial', '{:.0f}')
    T.add('RtGThreeDiffMin', min(diffs), len(G3_WORLD), POST, 'geometry_parts/g3_trained', 'min(mean differences)', 'most negative G3 difference', '{:.3f}')
    T.add('RtGThreeDiffMax', max(diffs), len(G3_WORLD), POST, 'geometry_parts/g3_trained', 'max(mean differences)', 'least negative G3 difference', '{:.3f}')
    T.add('RtGThreeViewNeg', view_neg, len(G3_WORLD), REG, 'geometry_parts/g3_trained', 'count(mean view control < 0)', 'G3 worlds with a negative view control', '{:.0f}')
    T.add('RtGThreeViewBelow', view_below, len(G3_WORLD), REG, 'geometry_parts/g3_trained', 'count(95% t-interval of the view control below 0)', 'G3 worlds whose view-control interval lies below zero (rule: upper end below 0)', '{:.0f}')


# ---------------------------------------------------------------- 11i. G5: AUC of -d_5 and -geodesic for the closest 1% of pairs (no text yet)
EXTRA = 'not registered'
G5_MEAS = {'auc_d5': ('AucD', REG), 'auc_geodesic': ('AucG', REG), 'diff_d5_minus_geodesic': ('Diff', REG),
           'auc_view': ('AucV', EXTRA), 'diff_view_minus_geodesic': ('DiffV', EXTRA), 'diff_d5_minus_view': ('DiffDV', EXTRA)}
G5_FAMILY = {'irregular': 'Irregular', 'tree': 'Tree', 'loops': 'Loops'}


def g5(T: Table, I: Inputs):
    """G5 (21 layouts x 5 seeds, trained and at step 0, scored once). The registration gives a direction and no pass rule. View rows are
    labelled not registered. The parts (about 900 MB) are not copied; every value is read from the summary, whose hash is recorded."""
    d = I.json('g5_auc_summary.json')
    src = 'g5_auc_summary.json'
    if set(d['registered']) != {'auc_d5', 'auc_geodesic', 'diff_d5_minus_geodesic'} or set(d['labelled_extra_not_registered']) != {'auc_view', 'diff_view_minus_geodesic', 'diff_d5_minus_view'}:
        raise ValueError('the registered and extra measures of G5 changed')
    T.txt('RtGFRule', 'direction registered, no pass rule', 'status of the G5 registration')
    T.txt('RtGFViewLabel', EXTRA, 'label of the G5 view rows')
    T.txt('RtGFFreezeFile', sha256(PRED / 'G5_analysis_v1.json')[:8], 'G5_analysis_v1.json file sha256, first 8 hex (frozen before scoring)')
    T.txt('RtGFFreezeWritten', json.loads((PRED / 'G5_analysis_v1.json').read_text())['written_utc'], 'G5_analysis_v1.json written_utc')
    for key, cond, lab in (('trained', 'T', REG), ('step0', 'S', POST), ('trained_minus_step0', 'D', POST)):
        blk = d[key]
        n = blk['n_layouts']
        T.add(f'RtGF{cond}Layouts', n, n, REG, src, f'{key}.n_layouts', f'layouts, {key}', '{:.0f}')
        for m, (tag, mlab) in G5_MEAS.items():
            c = blk['over_layouts'][m]
            interval(T, f'RtGF{cond}{tag}', c, c['n'], EXTRA if mlab == EXTRA else lab, src, f'{key}.over_layouts.{m}', f'G5 {m}, {key}, over layouts (each layout a mean of its seeds)')
            if m in blk['layouts_with_positive_mean']:
                T.add(f'RtGF{cond}{tag}Pos', blk['layouts_with_positive_mean'][m], n, EXTRA if mlab == EXTRA else lab, src, f'{key}.layouts_with_positive_mean.{m}', f'layouts with a positive mean, {m}, {key}', '{:.0f}')
        for fam, ft in G5_FAMILY.items():
            for m, (tag, mlab) in G5_MEAS.items():
                c = blk['by_family'][fam][m]
                interval(T, f'RtGF{cond}{ft}{tag}', c, c['n'], EXTRA if mlab == EXTRA else lab, src, f'{key}.by_family.{fam}.{m}', f'G5 {m}, {key}, {fam} layouts')
            T.add(f'RtGF{cond}{ft}N', blk['by_family'][fam]['auc_d5']['n'], blk['by_family'][fam]['auc_d5']['n'], REG, src, f'{key}.by_family.{fam}.auc_d5.n', f'layouts in the {fam} family', '{:.0f}')
    d_blk = d['trained_minus_step0']
    T.add('RtGFDNeg', d_blk['n_layouts'] - d_blk['layouts_with_positive_mean']['diff_d5_minus_geodesic'], d_blk['n_layouts'], POST, src, 'n_layouts - layouts_with_positive_mean.diff_d5_minus_geodesic', 'layouts in which trained minus step 0 of the registered measure is not positive (all layouts)', '{:.0f}')
    nl = d['trained']['n_layouts']
    nseeds = d['trained']['per_layout'][next(iter(d['trained']['per_layout']))]['auc_d5']['n']
    T.add('RtGFSeeds', nseeds, nl * nseeds, REG, src, 'per_layout[*].auc_d5.n', 'networks per layout', '{:.0f}')
    T.add('RtGFNets', nl * nseeds, nl * nseeds, REG, src, 'n_layouts * seeds', 'networks per condition (trained, step 0)', '{:.0f}')


# ---------------------------------------------------------------- 12. registration files
def hash_rules(doc: dict, key: str) -> list[str]:
    """Rules under which content_sha256 recomputes: the registered content with sorted keys and compact or one-space
    separators, or the whole document minus content_sha256 (T_CL_core and its amendments), compact, ensure_ascii False;
    two more serialisations for the cohort figure 4 and figure 6 files (listed in the dict below)."""
    stored = doc['content_sha256']
    cand = {
        'compact': json.dumps(doc.get(key), sort_keys=True, separators=(',', ':')),
        'indent1': json.dumps(doc.get(key), sort_keys=True, indent=1),
        'sorted': json.dumps(doc.get(key), sort_keys=True),
        'document minus hash, compact, ensure_ascii False': json.dumps({k: v for k, v in doc.items() if k != 'content_sha256'},
                                                                      sort_keys=True, separators=(',', ':'), ensure_ascii=False),
        'document minus hash and written_utc, sorted keys, default separators (cohortA_fig4)': json.dumps(
            {k: v for k, v in doc.items() if k not in ('content_sha256', 'written_utc')}, sort_keys=True),
        'prediction and entries together, sorted keys, compact (cohortA_fig6 and amendment1)': json.dumps(
            {k: doc[k] for k in ('prediction', 'entries') if k in doc}, sort_keys=True, separators=(',', ':')),
    }
    return [r for r, text in cand.items() if hashlib.sha256(text.encode()).hexdigest() == stored]


def registrations(T: Table, I: Inputs):
    names = {
        'Tint': 'T_integrator_carpenter', 'Tgru': 'T_gru_control', 'TgruOne': 'T_gru_control_amendment1', 'TgruTwo': 'T_gru_control_amendment2',
        'Tla': 'Y3_loss_arms', 'TlaSix': 'Y3_loss_arms_amendment6', 'Text': 'T_extended_training', 'Thor': 'T_horizon',
        'ThorOne': 'T_horizon_amendment1', 'ThorTwo': 'T_horizon_amendment2', 'ThorThree': 'T_horizon_amendment3',
        'Tcl': 'T_CL_core', 'Tpv': 'L4pilot_value', 'TpvOne': 'L4pilot_value_amendment1', 'Ttc': 'T_timing_endstate_cohort', 'TtcOne': 'T_timing_endstate_cohort_amendment1', 'TtcTwo': 'T_timing_endstate_cohort_amendment2',
        'TtcThree': 'T_timing_endstate_cohort_amendment3', 'TtcFour': 'T_timing_endstate_cohort_amendment4', 'TtcFive': 'T_timing_endstate_cohort_amendment5',
        'TtcSix': 'T_timing_endstate_cohort_amendment6', 'TclOne': 'T_CL_core_amendment1', 'TclTwo': 'T_CL_core_amendment2', 'Tcol': 'T_colgin_twin', 'Tct': 'T_carpenter_twin'}
    for tag, name in names.items():
        doc = json.loads((PRED / f'{name}.json').read_text())
        key = next(k for k in ('registration', 'amendment', 'prediction') if k in doc)
        stored = doc['content_sha256']
        hits = hash_rules(doc, key)
        T.txt(f'RtHash{tag}', stored[:8], f'{name}.json content_sha256, first 8 hex; recomputed under rule {hits[0] if hits else "none (stored value only)"}')
        T.txt(f'RtRecomp{tag}', 'recomputed' if hits else 'stored', f'{name}.json: did the content hash recompute from the file')
        when = doc.get('written_utc') or (doc[key].get('written_utc') if isinstance(doc[key], dict) else None) or 'not recorded'
        T.txt(f'RtWhen{tag}', when, f'{name}.json written_utc (top level or inside the registered content)')
    for tag, name in (('CaTwo', 'cohortA_fig2'), ('CaTwoOne', 'cohortA_fig2_amendment1'), ('CaTwoTwo', 'cohortA_fig2_amendment2'), ('CaFour', 'cohortA_fig4'), ('CaFourOne', 'cohortA_fig4_amendment1'),
                      ('CaFourTwo', 'cohortA_fig4_amendment2'), ('CaSix', 'cohortA_fig6'), ('CaSixOne', 'cohortA_fig6_amendment1'), ('CaSixTwo', 'cohortA_fig6_amendment2')):
        doc = json.loads((PRED / f'{name}.json').read_text())
        key = next((k for k in ('registration', 'amendment', 'prediction') if k in doc), None)
        hits = hash_rules(doc, key)
        T.txt(f'RtHash{tag}', doc['content_sha256'][:8], f'{name}.json content_sha256, first 8 hex; recomputed under rule {hits[0] if hits else "none (stored value only)"}')
        T.txt(f'RtRecomp{tag}', 'recomputed' if hits else 'stored', f'{name}.json: did the content hash recompute from the file')
        T.txt(f'RtWhen{tag}', doc.get('written_utc') or doc[key].get('written_utc'), f'{name}.json written_utc')
    for tag, name in (('Pl', 'planted_registration.json'), ('Ma', 'matched_registration.json'), ('MaTwo', 'matched2_registration.json'), ('Arms', 'arms_registration.json'), ('ArmsOne', 'arms_registration_amendment1.json'), ('Ideal', 'ideal_registration.json'), ('Conf', 'confirm_registration.json')):
        doc = I.json(name)
        T.txt(f'RtHash{tag}', sha256(I.path(name))[:8], f'{name} file sha256, first 8 hex (these files carry no content hash)')
        T.txt(f'RtWhen{tag}', doc['written_utc'], f'{name} written_utc')



# ---------------------------------------------------------------- 12. cohort figures 2, 4, 6 (seeds 25-29), scored once
F2_OUT = {'abl_side1_minus_rand1': 'AblOne', 'nov_side1_minus_rand1': 'NovOne', 'value_specificity_side1': 'ValSpec',
          'patch_side1_minus_rand1': 'PatchOne', 'patch_side1_minus_same': 'PatchSame', 'abl_sidek_minus_randk': 'AblK',
          'patch_sidek_minus_randk': 'PatchK', 'switch_sidek_minus_randk': 'SwitchK', 'log_half_causal_over_decode': 'LogHalf',
          'nov_pos1_minus_side1': 'PosCtl', 'late_patch_minus_decode': 'LatePatchDec', 'late_patch_sidek_minus_randk': 'LatePatchK'}


def figure2(T: Table, I: Inputs):
    """Cohort figure 2, both arms, from the verdict files. Rules are those of cohortA_fig2.json (read from the file):
    above0 = the 95% t-interval lies above 0; band = it lies inside (-0.1, 0.1). The bar ln 1.5 is computed here."""
    reg = json.loads((PRED / 'cohortA_fig2.json').read_text())['prediction']
    rules = {k: reg['outcomes'][k]['pass_rule'] for k in F2_OUT}
    assert all(('above 0' in r) or ('inside (-0.1, 0.1)' in r) for r in rules.values()), 'a pass rule of cohortA_fig2.json changed'
    for tag, name, role in (('Online', 'fig2_cohort_online_verdicts.json', 'secondary arm (amendment 1)'), ('Store', 'fig2_cohort_store_verdicts.json', 'deciding arm (amendment 1)')):
        d = I.json(name)
        nets = d['networks']
        T.add(f'RtHTwo{tag}Nets', len(nets), len(nets), REG, name, 'len(networks)', f'networks of the {role}', '{:.0f}')
        T.add(f'RtHTwo{tag}SeedMin', min(d['seeds']), len(nets), REG, name, 'min(seeds)', f'first seed of the {role}', '{:.0f}')
        T.add(f'RtHTwo{tag}SeedMax', max(d['seeds']), len(nets), REG, name, 'max(seeds)', f'last seed of the {role}', '{:.0f}')
        T.txt(f'RtHTwo{tag}Claim', 'confirmed' if d['figure_claim_confirmed'] else 'not confirmed', f'{name} figure_claim_confirmed ({role})')
        T.txt(f'RtHTwo{tag}Late', 'confirmed' if d['late_lag_confirmed'] else 'not confirmed', f'{name} late_lag_confirmed ({role})')
        for key, mac in F2_OUT.items():
            o = d['outcomes'][key]
            assert o['n'] == len(o['values']) == len(nets)
            lo, hi = o['lo'], o['hi']
            ok = (lo > 0) if 'above 0' in rules[key] else (lo > -0.1 and hi < 0.1)
            assert ok == o['passed'], f'{name} {key}: stored pass flag differs from the registered rule'
            interval(T, f'RtHTwo{tag}{mac}', o, o['n'], REG, name, f'outcomes.{key}', f'{key} ({role})')
            T.txt(f'RtHTwo{tag}{mac}Verdict', 'pass' if ok else 'fail', f'{key}: registered rule "{rules[key]}" applied to the interval ({role})')
    band = re.findall(r'inside \(-([0-9.]+), ([0-9.]+)\)', rules['nov_side1_minus_rand1'])
    assert len(band) == 1 and band[0][0] == band[0][1]
    T.add('RtHTwoBand', float(band[0][0]), 1, REG, 'project7_retention/predictions/cohortA_fig2.json', 'outcomes.nov_side1_minus_rand1.pass_rule', 'half-width of the registered band for the cost on no-value steps', '{:.1f}')
    # the 8 exploratory networks (seeds 20-27), scored with the same rules after the fact: the cohort reverses the position control and the clock band
    ex = I.json('fig2_exploratory_rules.json')
    exn = ex['outcomes']['abl_side1_minus_rand1']['n']
    for key, mac in F2_OUT.items():
        o = ex['outcomes'][key]
        ok = (o['lo'] > 0) if 'above 0' in rules[key] else (o['lo'] > -0.1 and o['hi'] < 0.1)
        assert ok == o['passed'] and o['n'] == exn == len(o['values'])
        interval(T, f'RtHTwoExp{mac}', o, o['n'], EXP, 'fig2_exploratory_rules.json', f'outcomes.{key}', f'{key}, the 8 exploratory networks (seeds 20-27, fixed store), rules applied after the fact')
        T.txt(f'RtHTwoExp{mac}Verdict', 'pass' if ok else 'fail', f'{key}: registered rule applied to the exploratory networks')
    T.add('RtHTwoExpNets', exn, exn, EXP, 'fig2_exploratory_rules.json', 'outcomes.abl_side1_minus_rand1.n', 'exploratory networks of Figure 2', '{:.0f}')
    T.txt('RtHTwoExpClock', 'inside the band' if ex['outcomes']['log_half_causal_over_decode']['hi'] < np.log(1.5) else 'upper end above the band', 'exploratory: upper end of the log(causal/decoding) interval against ln 1.5')
    ind = json.dumps(json.loads((PRED / 'cohortA_fig2_amendment1.json').read_text()))
    m1 = re.findall(r'online seeds (\d+)-(\d+) share starting weights with exploratory networks (\d+)-(\d+)', ind)
    m2 = re.findall(r'Online seeds (\d+)-(\d+) also share starting weights with store-arm seeds (\d+)-(\d+)', ind)
    assert len(m1) == 1 and len(m2) == 1 and m1[0][0] == m1[0][2] and m1[0][1] == m1[0][3] and m2[0][0] == m2[0][2] and m2[0][1] == m2[0][3]
    cpath = 'project7_retention/predictions/cohortA_fig2_amendment1.json'
    for q, v, sel, desc in (('RtHTwoShareExpLo', m1[0][0], 'independence (online seeds ... exploratory networks)', 'first online seed that shares starting weights with an exploratory network'),
                            ('RtHTwoShareExpHi', m1[0][1], 'independence', 'last online seed that shares starting weights with an exploratory network'),
                            ('RtHTwoShareStoreLo', m2[0][0], 'independence (online seeds ... store-arm seeds)', 'first online seed that shares starting weights with a store-arm seed'),
                            ('RtHTwoShareStoreHi', m2[0][1], 'independence', 'last online seed that shares starting weights with a store-arm seed')):
        T.add(q, int(v), 1, REG, cpath, f'prediction.change1_confirmatory_set.{sel}', desc + ' (stated "if the trainer confirms"; not checked)', '{:.0f}')
    # same-clock bar: ln 1.5, and the L_causal_rooms rule that needs 6 networks
    T.add('RtHTwoLnBar', float(np.log(1.5)), 1, REG, 'project7_retention/predictions/L_causal_rooms.json', 'ln(1.5): the factor-1.5 band of clock_verdict', 'upper edge of the same-clock band for log(causal/decoding)')
    L = json.loads((PRED / 'L_causal_rooms.json').read_text())
    rule = json.dumps(L)
    assert 'lies inside (-ln 1.5, ln 1.5)' in rule and '>= 6 finite ratios' in rule, 'the same-clock rule of L_causal_rooms.json changed'
    T.add('RtHTwoClockMinNets', 6, 1, REG, 'project7_retention/predictions/L_causal_rooms.json', 'clock_verdict: ">= 6 finite ratios"', 'networks the registered same-clock rule needs', '{:.0f}')
    for tag in ('Online', 'Store'):
        up = I.json({'Online': 'fig2_cohort_online_verdicts.json', 'Store': 'fig2_cohort_store_verdicts.json'}[tag])['outcomes']['log_half_causal_over_decode']['hi']
        T.txt(f'RtHTwo{tag}Clock', 'upper end above the band' if up > np.log(1.5) else 'inside the band', f'{tag}: upper end of the interval of log(causal/decoding) against ln 1.5')
    # the test file that was not found, and what the amendment records
    a2 = json.loads((PRED / 'cohortA_fig2_amendment2.json').read_text())['amendment']['change1_code_tree']
    m = re.findall(r'test_retention_l4\.py \(registered ([0-9a-f]{8})\) was not found', a2['deviation'])
    assert len(m) == 1
    T.txt('RtHTwoMissingTestHash', m[0], 'cohortA_fig2_amendment2.json change1_code_tree.deviation: registered sha256 prefix of the test file that was not found')
    v = re.findall(r'^(\d+) of (\d+) registered code and test files', a2['verified_files'])
    assert len(v) == 1
    T.add('RtHTwoVerified', int(v[0][0]), int(v[0][1]), REG, 'project7_retention/predictions/cohortA_fig2_amendment2.json', 'change1_code_tree.verified_files', 'registered code and test files that equal their registered sha256', '{:.0f}')
    T.add('RtHTwoRegistered', int(v[0][1]), int(v[0][1]), REG, 'project7_retention/predictions/cohortA_fig2_amendment2.json', 'change1_code_tree.verified_files', 'registered code and test files counted by the amendment', '{:.0f}')


def figure4(T: Table, I: Inputs):
    """Cohort figure 4 from figure4_stats.json. The falsifying outcome of cohortA_fig4.json is applied to the numbers here.
    The untrained file measures q of untrained networks, not dq: its numbers get their own macro group and are not compared."""
    reg = json.loads((PRED / 'cohortA_fig4.json').read_text())['registered_text']
    assert 'includes 0 or lies above it' in reg['falsifying_outcome'] and 'fewer than 4 of 5 seeds' in reg['falsifying_outcome'] and 'F test p < 0.05' in reg['falsifying_outcome'], 'the falsifying outcome changed'
    for tag, name, kind in (('', 'fig4_cohort_stats.json', 'dq = q(trained) - q(untrained)'), ('Untr', 'fig4_cohort_stats_untrained.json', 'q of untrained networks (not dq)')):
        d = I.json(name)
        assert d['measure'].startswith('dq =') == (tag == '')
        for key, mac in (('pooled_slope', 'Pooled'), ('matched_slope', 'Matched')):
            o = d[key]
            T.add(f'RtHFour{tag}{mac}', o['slope'], o['n_seeds'], REG, name, f'{key}.slope', f'{kind}: {key}')
            T.add(f'RtHFour{tag}{mac}Lo', o['ci95'][0], o['n_seeds'], REG, name, f'{key}.ci95[0]', f'{kind}: {key}, lower end')
            T.add(f'RtHFour{tag}{mac}Hi', o['ci95'][1], o['n_seeds'], REG, name, f'{key}.ci95[1]', f'{kind}: {key}, upper end')
            T.add(f'RtHFour{tag}{mac}Neg', o['n_negative'], o['n_seeds'], REG, name, f'{key}.n_negative', f'{kind}: seeds with a negative {key}', '{:.0f}')
            assert o['n_negative'] == sum(v < 0 for v in o['per_seed'].values()) and o['n_seeds'] == len(o['per_seed'])
        o = d['matched_pairs']
        T.add(f'RtHFour{tag}Tau', o['tau'], o['n_seeds'], REG, name, 'matched_pairs.tau', f'{kind}: mean concordance on the determined pairs of Y3b2')
        T.add(f'RtHFour{tag}TauPos', o['n_positive'], o['n_seeds'], REG, name, 'matched_pairs.n_positive', f'{kind}: seeds with a positive concordance', '{:.0f}')
        assert o['n_positive'] == sum(v > 0 for v in o['per_seed'].values())
        so = d['sense_and_information']
        T.add(f'RtHFour{tag}SenseP', so['sense_p'], so['n_worlds'], REG, name, 'sense_and_information.sense_p', f'{kind}: F test of the sense terms over world means')
        T.add(f'RtHFour{tag}SenseF', so['sense_F'], so['n_worlds'], REG, name, 'sense_and_information.sense_F', f'{kind}: F statistic of the sense terms')
        T.add(f'RtHFour{tag}Seeds', d['pooled_slope']['n_seeds'], d['pooled_slope']['n_seeds'], REG, name, 'pooled_slope.n_seeds', 'seeds in the slope tests', '{:.0f}')
        T.add(f'RtHFour{tag}Worlds', so['n_worlds'], so['n_worlds'], REG, name, 'sense_and_information.n_worlds', 'worlds in the sense test', '{:.0f}')
    bar = re.findall(r'fewer than (\d+) of (\d+) seeds', reg['falsifying_outcome'])
    assert len(bar) == 1
    T.add('RtHFourTauBar', int(bar[0][0]), int(bar[0][1]), REG, 'project7_retention/predictions/cohortA_fig4.json', 'registered_text.falsifying_outcome', 'seeds with a positive concordance that the falsifying outcome requires', '{:.0f}')
    d = I.json('fig4_cohort_stats.json')
    m, pr, so = d['matched_slope'], d['matched_pairs'], d['sense_and_information']
    met = [m['ci95'][1] >= 0, pr['n_positive'] < int(bar[0][0]), so['sense_p'] < 0.05]
    T.txt('RtHFourFalsifier', 'met' if any(met[:2]) or met[2] else 'not met', 'registered falsifying outcome: matched slope interval includes 0 or lies above it, or concordance positive in fewer than 4 of 5 seeds, or sense F p < 0.05')
    T.txt('RtHFourFalsMatched', 'met' if met[0] else 'not met', 'falsifier part 1: matched (Y3b2) slope interval includes 0 or lies above it')
    T.txt('RtHFourFalsConcord', 'met' if met[1] else 'not met', 'falsifier part 2: concordance positive in fewer than 4 of 5 seeds')
    T.txt('RtHFourFalsSense', 'met' if met[2] else 'not met', 'falsifier part 3: sense terms improve the pooled fit (p < 0.05)')
    T.txt('RtHFourPooledVerdict', 'confirmed' if d['pooled_slope']['ci95'][1] < 0 else 'not confirmed', 'E1 pooled: interval below 0 (cohortA_fig4.json E1_pooled)')
    # table of 160 networks: reproduce the stored slopes, then the S2 slope alone (post hoc: not a registered statistic of the cohort stats file)
    rows = I.csv('fig4_cohort_table.csv')
    T.add('RtHFourTableRows', len(rows), len(rows), REG, 'fig4_cohort_table.csv', 'len(rows)', 'networks (rows) in the Figure 4 cohort table', '{:.0f}')

    def fl(x):
        return float(x) if x not in ('', 'nan') else float('nan')

    def slope(sub, col='dq'):
        per = {}
        for sd in sorted({r['seed'] for r in sub}):
            g = [(fl(r['logd']), fl(r[col])) for r in sub if r['seed'] == sd and np.isfinite(fl(r['logd'])) and np.isfinite(fl(r[col]))]
            xs = np.array([a for a, _ in g])
            if len(g) >= 3 and len(set(xs)) >= 2:
                per[sd] = float(np.polyfit(xs, [b for _, b in g], 1)[0])
        return per

    def ci(per):
        x = np.array(list(per.values()))
        h = stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
        return float(x.mean()), float(x.mean() - h), float(x.mean() + h)
    pm = ci(slope(rows))
    assert abs(pm[0] - d['pooled_slope']['slope']) < 1e-9, 'the table does not reproduce the stored pooled slope'
    yb = [r for r in rows if r['exp'] == 'Y3b2']
    assert abs(ci(slope(yb))[0] - m['slope']) < 1e-9, 'the table does not reproduce the stored matched slope'
    s2 = [r for r in rows if r['exp'] == 'S2']
    per = slope(s2)
    mean, lo, hi = ci(per)
    n2 = len(per)
    T.add('RtHFourSTwoSlope', mean, n2, POST, 'fig4_cohort_table.csv', 'per-seed polyfit of dq on logd over the S2 rows; mean over seeds', 'S2 alone: slope of dq on log2(1 + delay); same method as the stored pooled and matched slopes, which this table reproduces to 1e-9')
    T.add('RtHFourSTwoSlopeLo', lo, n2, POST, 'fig4_cohort_table.csv', 't-interval over seeds, lower', 'S2 alone: slope, 95% interval lower end')
    T.add('RtHFourSTwoSlopeHi', hi, n2, POST, 'fig4_cohort_table.csv', 't-interval over seeds, upper', 'S2 alone: slope, 95% interval upper end')
    for col, tag, what in (('q', 'Q', 'trained q'), ('q0', 'QZero', 'untrained q (q0)')):
        pc = slope(s2, col)
        mc, loc, hic = ci(pc)
        T.add(f'RtHFourSTwo{tag}Slope', mc, len(pc), POST, 'fig4_cohort_table.csv', f'per-seed polyfit of {col} on logd over the S2 rows; mean over seeds', f'S2 alone: slope of {what} on log2(1 + delay)')
        T.add(f'RtHFourSTwo{tag}SlopeLo', loc, len(pc), POST, 'fig4_cohort_table.csv', f't-interval over seeds, lower ({col})', f'S2 alone: slope of {what}, interval lower end')
        T.add(f'RtHFourSTwo{tag}SlopeHi', hic, len(pc), POST, 'fig4_cohort_table.csv', f't-interval over seeds, upper ({col})', f'S2 alone: slope of {what}, interval upper end')
        T.add(f'RtHFourSTwo{tag}Neg', sum(v < 0 for v in pc.values()), len(pc), POST, 'fig4_cohort_table.csv', f'count(per-seed {col} slope < 0)', f'S2 alone: seeds with a negative slope of {what}', '{:.0f}')
    wm = {w: float(np.mean([fl(r['q']) for r in s2 if r['world'] == w])) for w in {r['world'] for r in s2}}
    T.add('RtHFourSTwoQMin', min(wm.values()), len(wm), POST, 'fig4_cohort_table.csv', 'min over S2 worlds of the mean trained q', 'smallest S2 world mean of trained q (chance is 0 on this scale)')
    T.add('RtHFourSTwoQMax', max(wm.values()), len(wm), POST, 'fig4_cohort_table.csv', 'max over S2 worlds of the mean trained q', 'largest S2 world mean of trained q')
    dl2 = [fl(r['delay']) for r in s2]
    T.add('RtHFourSTwoDelayMin', min(dl2), len(s2), POST, 'fig4_cohort_table.csv', 'min(delay) over S2 rows', 'smallest S2 delay (steps)', '{:.0f}')
    T.add('RtHFourSTwoDelayMax', max(dl2), len(s2), POST, 'fig4_cohort_table.csv', 'max(delay) over S2 rows', 'largest S2 delay (steps)', '{:.0f}')
    T.add('RtHFourSTwoBoundMean', float(np.mean([fl(r['bound']) for r in s2])), len(s2), POST, 'fig4_cohort_table.csv', 'mean(bound) over S2 rows', 'mean scored bound of the S2 worlds', '{:.2f}')
    T.add('RtHFourSTwoNeg', sum(v < 0 for v in per.values()), n2, POST, 'fig4_cohort_table.csv', 'count(per-seed S2 slope < 0)', 'S2 alone: seeds with a negative slope', '{:.0f}')
    T.add('RtHFourSTwoSeeds', n2, n2, POST, 'fig4_cohort_table.csv', 'seeds with an S2 slope', 'seeds in the S2 slope', '{:.0f}')
    T.add('RtHFourSTwoWorlds', len({r['world'] for r in s2}), len(s2), POST, 'fig4_cohort_table.csv', 'distinct S2 worlds', 'S2 worlds', '{:.0f}')
    T.add('RtHFourSTwoRows', len(s2), len(s2), POST, 'fig4_cohort_table.csv', 'count(S2 rows)', 'S2 networks', '{:.0f}')
    v5 = {w: float(np.mean([fl(r['V5']) for r in yb if r['world'] == w])) for w in {r['world'] for r in yb}}
    T.add('RtHFourYbVFold', max(v5.values()) / min(v5.values()), len(v5), REG, 'fig4_cohort_table.csv', 'max / min over Y3b2 worlds of mean V5', 'fold range of V5 across the Y3b2 worlds (registered limit: 221-fold)', '{:.0f}')
    dl = {w: float(np.mean([fl(r['delay']) for r in yb if r['world'] == w])) for w in v5}
    nf = [v for w, v in dl.items() if w != 'y3b2_floor']
    T.add('RtHFourYbDelayFloor', dl['y3b2_floor'], 5, REG, 'fig4_cohort_table.csv', 'mean delay of y3b2_floor', 'delay of the floor world of Y3b2 (steps)', '{:.1f}')
    T.add('RtHFourYbDelayMin', min(nf), 5, REG, 'fig4_cohort_table.csv', 'min over the other Y3b2 worlds of mean delay', 'smallest delay among the wall, odour and vision worlds of Y3b2 (steps)', '{:.1f}')
    T.add('RtHFourYbDelayMax', max(nf), 5, REG, 'fig4_cohort_table.csv', 'max over the other Y3b2 worlds of mean delay', 'largest delay among the wall, odour and vision worlds of Y3b2 (steps)', '{:.1f}')
    T.add('RtHFourYbVisionV', v5['y3b2_vision'], 5, REG, 'fig4_cohort_table.csv', 'mean V5, y3b2_vision', 'mean V5 of the Y3b2 vision world', '{:.2e}')
    # E3, second half: residual variance of dq ~ delay against dq ~ bound
    so = d['sense_and_information']
    T.add('RtHFourResDelay', so['resid_var_delay'], so['n_worlds'], REG, 'fig4_cohort_stats.json', 'sense_and_information.resid_var_delay', 'residual variance of dq on log2(1 + delay), world means', '{:.5f}')
    T.add('RtHFourResBound', so['resid_var_bound'], so['n_worlds'], REG, 'fig4_cohort_stats.json', 'sense_and_information.resid_var_bound', 'residual variance of dq on the bound, world means', '{:.5f}')
    T.txt('RtHFourResVerdict', 'met' if so['resid_var_delay'] < so['resid_var_bound'] else 'failed', 'E3 second half: predicted residual variance with delay smaller than with the bound')
    led0 = (ROOT / 'EXPERIMENT_LEDGER.md').read_text()
    mo = re.findall(r'residual variance ([0-9.]+) \(delay\) against ([0-9.]+)\s+\(bound\)', led0)
    assert len(mo) == 1, 'the original-seed residual variances are not stated once in the ledger'
    T.add('RtHFourOrigResDelay', float(mo[0][0]), 13, REG, 'EXPERIMENT_LEDGER.md', 'residual variance (delay), seeds 20-24', 'original-seed residual variance with delay; read from the ledger text, not recomputed', '{:.6f}')
    T.add('RtHFourOrigResBound', float(mo[0][1]), 13, REG, 'EXPERIMENT_LEDGER.md', 'residual variance (bound), seeds 20-24', 'original-seed residual variance with the bound; read from the ledger text, not recomputed', '{:.6f}')
    led = (ROOT / 'EXPERIMENT_LEDGER.md').read_text()
    ms = re.findall(r'sense-term F test p = ([0-9.]+) \(13 worlds\)', led)
    assert len(ms) == 1, 'the original-seed sense p is not stated once in the ledger'
    T.add('RtHFourOrigSenseP', float(ms[0]), 13, REG, 'EXPERIMENT_LEDGER.md', 'sense-term F test p (13 worlds), seeds 20-24', 'original-seed sense-term p; read from the ledger text, not recomputed (the original-seed stats file is not in the inputs)', '{:.4f}')


F6_E = (('E1_A1_prior_sf025_frequent_minus_rare', 'EOne'), ('E2_A1_rare_D_sr_minus_D_bayes', 'ETwoRare'), ('E2_A1_frequent_D_sr_minus_D_bayes', 'ETwoFreq'),
        ('E3_A2_parallel_minus_radial_random_walk', 'EThree'), ('E4_A2_radial_const_minus_full_random_walk', 'EFour'),
        ('E5_A2_parallel_const_minus_full_random_walk', 'EFive'), ('E6_A2_odour_shared_minus_identity_random_walk', 'ESix'))


def figure6(T: Table, I: Inputs):
    """Figure 6, cohort (seeds 25-29) and original (seeds 0-4), from figure6_stats.json and E5_equivalence.json. Pass rules from
    cohortA_fig6.json and cohortA_fig6_amendment1.json; the verdict words are computed from the intervals."""
    am = json.loads((PRED / 'cohortA_fig6_amendment1.json').read_text())['prediction']['E5_equivalence']
    margin = float(am['margin'])
    T.add('RtHSixMargin', margin, 5, REG, 'project7_retention/predictions/cohortA_fig6_amendment1.json', 'prediction.E5_equivalence.margin', 'equivalence margin of E5: 0.25 x the E4 contrast at initialisation', '{:.4f}')
    assert abs(margin - 0.25 * am['margin_source']['E4_init']['mean']) < 5e-5
    for who, stats_f, e5_f, lab in (('C', 'fig6_cohort_stats.json', 'fig6_cohort_E5.json', 'cohort, seeds 25-29'), ('O', 'fig6_orig_stats.json', 'fig6_orig_E5.json', 'original, seeds 0-4')):
        d, e5 = I.json(stats_f), I.json(e5_f)
        ver = {}
        for key, mac in F6_E:
            for part, pm in (('trained', 'Trained'), ('init', 'Init'), ('learning', 'Learn')):
                interval(T, f'RtHSix{who}{mac}{pm}', d['effects'][key][part], d['effects'][key][part]['n'], REG, stats_f, f'effects.{key}.{part}', f'{lab}: {key}, {part}')
            L = d['effects'][key]['learning']
            ver[mac] = 'confirmed' if L['lo'] > 0 else ('contradicted' if L['hi'] < 0 else 'not confirmed')
        T.txt(f'RtHSix{who}EOneVerdict', ver['EOne'], f'{lab}: E1 (rule: 95% interval of the change above 0)')
        both = ver['ETwoRare'] == 'confirmed' and ver['ETwoFreq'] == 'confirmed'
        T.txt(f'RtHSix{who}ETwoVerdict', 'confirmed' if both else 'not confirmed', f'{lab}: E2 (amendment 1: confirmed only when both priors lie above 0)')
        for k in ('EThree', 'EFour', 'ESix'):
            T.txt(f'RtHSix{who}{k}Verdict', ver[k], f'{lab}: {k} (rule: 95% interval of the change above 0)')
        e = e5['E5_A2_parallel_const_minus_full_random_walk']
        interval(T, f'RtHSix{who}EFiveNinety', e, e['n'], REG, e5_f, 'E5_A2_parallel_const_minus_full_random_walk', f'{lab}: E5 change, 90% t-interval (equivalence test)')
        inside = -margin < e['lo'] and e['hi'] < margin
        T.txt(f'RtHSix{who}EFiveVerdict', 'equivalent' if inside else ('heading effect present, prediction failed' if (e['lo'] > 0 or e['hi'] < 0) else 'inconclusive'), f'{lab}: E5 outcome by amendment 1 (90% interval inside the margin, else excludes 0, else inconclusive)')
        T.add(f'RtHSix{who}EFiveOver', e['hi'] - margin, e['n'], REG, e5_f, 'hi - margin', f'{lab}: amount by which the upper end of the E5 90% interval exceeds the margin', '{:.4f}')
        for key, mac in (('E2b_A1_rare_D_bayes_other_minus_D_bayes_own', 'ETwoBRare'), ('E2b_A1_frequent_D_bayes_other_minus_D_bayes_own', 'ETwoBFreq')):
            interval(T, f'RtHSix{who}{mac}Learn', d['effects'][key]['learning'], d['effects'][key]['learning']['n'], REG, stats_f, f'effects.{key}.learning', f'{lab}: {key}, change (reported, not primary)')
        for key, mac in (('E3_A2_parallel_minus_radial_rodent', 'EThree'), ('E4_A2_radial_const_minus_full_rodent', 'EFour'), ('E6_A2_odour_shared_minus_identity_rodent', 'ESix')):
            L = d['effects'][key]['learning']
            interval(T, f'RtHSix{who}Rod{mac}Learn', L, L['n'], REG, stats_f, f'effects.{key}.learning', f'{lab}: {key}, change (rodent-policy secondary)')
            T.txt(f'RtHSix{who}Rod{mac}Verdict', 'confirmed' if L['lo'] > 0 else ('contradicted' if L['hi'] < 0 else 'not confirmed'), f'{lab}: {key}, same rule as the primary (rodent-policy secondary)')
        er = e5['E5_A2_parallel_const_minus_full_rodent']
        interval(T, f'RtHSix{who}RodEFiveNinety', er, er['n'], REG, e5_f, 'E5_A2_parallel_const_minus_full_rodent', f'{lab}: E5 change, rodent policy, 90% t-interval (secondary)')
        T.txt(f'RtHSix{who}RodEFiveVerdict', 'equivalent' if (-margin < er['lo'] and er['hi'] < margin) else ('heading effect present, prediction failed' if (er['lo'] > 0 or er['hi'] < 0) else 'inconclusive'), f'{lab}: E5, rodent policy, by the amendment 1 rule (secondary)')
        r7 = d['E7_A5_rho_delay_vs_learned_split']
        T.add(f'RtHSix{who}ESevenRho', r7['rho'], r7['n_worlds'], REG, stats_f, 'E7_A5_rho_delay_vs_learned_split.rho', f'{lab}: Spearman rho of the oracle delay and the learned split')
        T.add(f'RtHSix{who}ESevenLo', r7['lo'], r7['n_worlds'], REG, stats_f, 'E7_A5_rho_delay_vs_learned_split.lo', f'{lab}: E7 bootstrap interval, lower end')
        T.add(f'RtHSix{who}ESevenHi', r7['hi'], r7['n_worlds'], REG, stats_f, 'E7_A5_rho_delay_vs_learned_split.hi', f'{lab}: E7 bootstrap interval, upper end')
        T.add(f'RtHSix{who}ESevenPerm', r7['perm_p_one_sided_negative'], r7['n_worlds'], REG, stats_f, 'E7_A5_rho_delay_vs_learned_split.perm_p_one_sided_negative', f'{lab}: exact one-sided permutation p over worlds (reported, not a pass rule)')
        T.add(f'RtHSix{who}ESevenWorlds', r7['n_worlds'], r7['n_worlds'], REG, stats_f, 'E7_A5_rho_delay_vs_learned_split.n_worlds', f'{lab}: worlds in E7', '{:.0f}')
        T.txt(f'RtHSix{who}ESevenVerdict', 'confirmed' if r7['hi'] < 0 else ('contradicted' if r7['lo'] > 0 else 'not confirmed'), f'{lab}: E7 (rule: bootstrap interval below 0)')
        r0 = d['E7_init_rho_delay_vs_repetition_at_init']
        T.add(f'RtHSix{who}ESevenInit', r0['rho'], r0['n_worlds'], EXP, stats_f, 'E7_init_rho_delay_vs_repetition_at_init.rho', f'{lab}: rho of the oracle delay and the repetition at initialisation (not registered)')
        T.add(f'RtHSix{who}ENetworks', d['n_network_rows'], d['n_network_rows'], REG, stats_f, 'n_network_rows', f'{lab}: network rows scored', '{:.0f}')
    # the unhashed collect modules (amendment 2 of figure 6)
    a2 = json.loads((PRED / 'cohortA_fig6_amendment2.json').read_text())['amendment']['change1_code_tree']['verified_files']
    mods = re.findall(r'`collect` also imports (project7_retention/pomdp/lagged\.py) and (project7_retention/pomdp/matched\.py).*?\(([0-9a-f]{16}) and ([0-9a-f]{16})\)', a2)
    assert len(mods) == 1, 'the unhashed-module sentence of cohortA_fig6_amendment2.json changed'
    T.txt('RtHSixUnhashedOne', mods[0][0], 'cohortA_fig6_amendment2.json: module that collect imports and the registration does not hash')
    T.txt('RtHSixUnhashedTwo', mods[0][1], 'cohortA_fig6_amendment2.json: module that collect imports and the registration does not hash')
    T.txt('RtHSixUnhashedOneHash', mods[0][2][:8], 'sha256 prefix (8 hex) of the first module in the frozen tree')
    T.txt('RtHSixUnhashedTwoHash', mods[0][3][:8], 'sha256 prefix (8 hex) of the second module in the frozen tree')
    v = re.findall(r'^(\d+) of (\d+) registered code and test files', a2)
    assert len(v) == 1
    T.add('RtHSixVerified', int(v[0][0]), int(v[0][1]), REG, 'project7_retention/predictions/cohortA_fig6_amendment2.json', 'change1_code_tree.verified_files', 'registered code and test files that equal their registered sha256', '{:.0f}')


def carpenter(T: Table, I: Inputs):
    """T_carpenter_twin on M6 (registered, run, failed): final between-room r of the identifiable world against the other world."""
    d = I.json('carpenter_twin_summary_m6.json')
    v, src = d['verdict'], 'carpenter_twin_summary_m6.json'
    n = v['n_pairs']
    if not (len(v['r_junction']) == len(v['r_none']) == n):
        raise ValueError('pair counts differ')
    below = sum(a < b for a, b in zip(v['r_junction'], v['r_none']))
    assert below == v['n_junction_below_none']
    diff = [a - b for a, b in zip(v['r_junction'], v['r_none'])]
    T.add('RtCarPairs', n, n, REG, src, 'verdict.n_pairs', 'seed pairs of the Carpenter twin on M6', '{:.0f}')
    T.add('RtCarBelow', below, n, REG, src, 'count(r_junction < r_none)', 'pairs with the identifiable world below the other at the final checkpoint', '{:.0f}')
    T.add('RtCarP', v['sign_test_p_one_sided'], n, REG, src, 'verdict.sign_test_p_one_sided', 'one-sided exact sign test p of the registered primary', '{:.3f}')
    T.add('RtCarDiff', float(np.mean(diff)), n, REG, src, 'mean(r_junction - r_none)', 'mean final-r difference, identifiable minus other world', '{:.4f}')
    T.add('RtCarDiffLo', v['mean_diff_ci95'][0], n, REG, src, 'verdict.mean_diff_ci95[0]', 'mean difference, 95% interval lower end', '{:.4f}')
    T.add('RtCarDiffHi', v['mean_diff_ci95'][1], n, REG, src, 'verdict.mean_diff_ci95[1]', 'mean difference, 95% interval upper end', '{:.4f}')
    assert abs(np.mean(diff) - v['mean_diff']) < 1e-12
    rho = v['rho_junction'] + v['rho_none']
    T.add('RtCarRise', sum(r > 0 for r in rho), len(rho), REG, src, 'count(spearman_rho > 0) over verdict.rho_junction and rho_none', 'networks in which r rises over training', '{:.0f}')
    T.add('RtCarNets', len(rho), len(rho), REG, src, 'len(rho_junction + rho_none)', 'networks of the Carpenter twin on M6 (both worlds)', '{:.0f}')
    T.add('RtCarFall', sum(r < 0 for r in v['rho_junction']), len(v['rho_junction']), REG, src, 'count(rho_junction < 0)', 'identifiable-world networks in which r falls over training (registered: at least 4 of 5)', '{:.0f}')
    T.add('RtCarRhoMin', min(rho), len(rho), REG, src, 'min(rho_junction + rho_none)', 'smallest Spearman rho of r against step', '{:.2f}')
    T.add('RtCarRhoMax', max(rho), len(rho), REG, src, 'max(rho_junction + rho_none)', 'largest Spearman rho of r against step', '{:.2f}')
    T.txt('RtCarVerdict', 'passes' if v['primary_pass'] else 'fails', 'registered primary of T_carpenter_twin (pass only at 5 of 5 pairs)')
    assert (not v['primary_pass']) == (below < n)


# ---------------------------------------------------------------- 13. constants of the measurement code
def constants(T: Table):
    lt, ir = 'project7_retention/analysis/weights/latch.py', 'project7_retention/analysis/weights/ideal_ratio.py'
    def grab(rel, pat):
        m = re.findall(pat, (ROOT / rel).read_text(), re.M)
        if len(m) != 1:
            raise ValueError(f'{pat!r} matches {len(m)} times in {rel}')
        return m[0]
    T.add('RtIdealMin', float(grab(ir, r'^IDEAL_MIN = ([0-9.]+)')), 1, REG, ir, 'IDEAL_MIN', 'smallest ideal switch for which a ratio is formed', '{:.1f}')
    T.add('RtMinAnchors', int(grab(lt, r'^QUOTA, MIN_SPLIT, VALUE_EPS, BOUND_MIN = \d+, (\d+),')), 1, REG, lt, 'MIN_SPLIT', 'fewest anchors in a lag bin', '{:.0f}')
    T.add('RtQuota', int(grab(lt, r'^QUOTA, MIN_SPLIT, VALUE_EPS, BOUND_MIN = (\d+),')), 1, REG, lt, 'QUOTA', 'most anchors kept per lag bin', '{:.0f}')
    T.add('RtBoundMin', float(grab(lt, r'^QUOTA, MIN_SPLIT, VALUE_EPS, BOUND_MIN = \d+, \d+, [0-9e.\-]+, ([0-9.]+)')), 1, REG, lt, 'BOUND_MIN', 'smallest ideal-observer bound for a registered anchor', '{:.2f}')
    T.add('RtEnergy', float(grab(lt, r'^ENERGY, K_MAX = ([0-9.]+),')), 1, REG, lt, 'ENERGY', 'fraction of squared norm that the class subspace keeps', '{:.2f}')
    T.add('RtKMax', int(grab(lt, r'^ENERGY, K_MAX = [0-9.]+, (\d+)')), 1, REG, lt, 'K_MAX', 'most directions in the class subspace', '{:.0f}')
    T.add('RtPatchHorizon', int(grab(lt, r'^T1, K_H, T_READ = \d+, (\d+),')), 1, REG, lt, 'K_H', 'steps ahead over which the switch is scored', '{:.0f}')


# ---------------------------------------------------------------- run
def compute(inp: Path = INP) -> tuple[Table, Inputs]:
    I = Inputs(inp)
    T = Table()
    w10 = ideal_ratio(T, I)
    calibration(T, I, w10)
    test_three(T, I)
    orig = by_world(I.json('ideal_table_arm_orig.json')['table'])
    gru(T, I, orig)
    arms(T, I)
    loss_arms(T, I)
    extended(T, I)
    horizon(T, I)
    value(T, I)
    clcore(T, I)
    colgin(T, I)
    confirmation(T, I)
    cohort_timing(T, I)
    figure3(T, I)
    postscore(T, I)
    symmetry(T, I)
    value_pilot(T, I)
    untestable(T, I)
    planted(T, I)
    matched(T, I)
    matched_two(T, I)
    geometry(T, I)
    g5(T, I)
    figure2(T, I)
    figure4(T, I)
    figure6(T, I)
    carpenter(T, I)
    registrations(T, I)
    constants(T)
    return T, I


def write(T: Table, I: Inputs, out_csv: Path = OUT_CSV, out_txt: Path = OUT_TXT):
    cols = ['quantity', 'value', 'n', 'label', 'source', 'sha256', 'selector', 'description']
    with open(out_csv, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in T.rows:
            w.writerow({**r, 'sha256': I.used[r['source']] if r['source'] in I.used else _unused(r['source'], I)})
    out_txt.write_text(json.dumps({'_note': 'text macros of retention_paper_numbers.py; sources and hashes are in the descriptions',
                                   **T.text}, indent=1, sort_keys=True) + '\n')


def _unused(name: str, I: Inputs) -> str:
    """sha256 of an input named in a row's source: a file, a folder of input files, or a repository file."""
    if name in I.manifest:
        return I.manifest[name]['sha256']
    members = sorted(k for k in I.manifest if k.startswith(name + '/'))
    if members:        # a folder of input files: sha256 of the sorted lines 'relative path:sha256'
        return hashlib.sha256('\n'.join(f"{k}:{I.manifest[k]['sha256']}" for k in members).encode()).hexdigest()
    return sha256(ROOT / name) if (ROOT / name).is_file() else ''


def write_sources(T: Table, sources: Path = SOURCES, csv_rel: str | None = None, txt_rel: str | None = None):
    csv_rel = csv_rel or REL(OUT_CSV)
    txt_rel = txt_rel or REL(OUT_TXT)
    entries = [e for e in json.loads(sources.read_text()) if e.get('file') not in (csv_rel, txt_rel)]
    for r in T.rows:
        entries.append({'macro': r['quantity'], 'file': csv_rel, 'csv': {'where': {'quantity': r['quantity']}, 'column': 'value'},
                        'fmt': T.fmt[r['quantity']], 'note': f"{r['label']}, n = {r['n']}; {r['description']}"})
    for q, v in T.text.items():
        entries.append({'macro': q, 'file': txt_rel, 'json': [q, 'text'], 'fmt': '{}', 'note': v['description']})
    sources.write_text(json.dumps(entries, indent=1) + '\n')
    return len(T.rows) + len(T.text)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--write-sources', action='store_true', help='replace the entries of these files in paper/numbers/sources.json')
    a = ap.parse_args(argv)
    T, I = compute()
    write(T, I)
    print(f'{len(T.rows)} numbers -> {REL(OUT_CSV)}; {len(T.text)} texts -> {REL(OUT_TXT)}; {len(I.used)} input files hashed')
    if a.write_sources:
        print(f'{write_sources(T)} entries written to {REL(SOURCES)}')


if __name__ == '__main__':
    main()
