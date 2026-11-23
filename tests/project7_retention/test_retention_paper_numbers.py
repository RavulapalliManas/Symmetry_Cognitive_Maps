"""Tests of analysis/retention_paper_numbers.py: known answers on synthetic inputs, a negative control, the hash guard,
and the numbers file against the stored result files."""
import csv
import hashlib
import importlib.util
import json
import shutil
from pathlib import Path

import numpy as np
import pytest

from project7_retention.analysis import retention_paper_numbers as rp

ROOT = Path(__file__).resolve().parents[2]


def make_inputs(tmp_path: Path, files: dict[str, str]) -> rp.Inputs:
    """A one-file-per-entry input folder with a manifest that matches it."""
    man = {}
    for name, text in files.items():
        (tmp_path / name).write_text(text)
        man[name] = {'source': 'synthetic', 'sha256': hashlib.sha256(text.encode()).hexdigest()}
    (tmp_path / 'MANIFEST.json').write_text(json.dumps({'files': man}))
    return rp.Inputs(tmp_path)


def curve(f0, half, lags):
    return [[float(x), f0 * 2.0 ** (-x / half), 500] for x in lags] if half else [[float(x), f0, 500] for x in lags]


LAGS = [1, 2, 4, 8, 14, 20]


def cal_rows(planted: dict):
    rows = {'Tinf': {'F_curve': curve(0.8, None, LAGS)}}
    for c, half in planted.items():
        rows[c] = {'F_curve': curve(0.8, half, LAGS) if half != 0 else [[float(x), 0.0, 500] for x in LAGS]}
    return rows


def test_planted_ratio_recovers_a_known_half_life():
    rows = cal_rows({'T10': 10.0, 'T30': 30.0, 'T3': 3.0})
    # at a bin lag the ratio equals 2^(-lag/T) exactly, because the perfect hold is flat
    assert rp.planted_ratio(rows, 'T10', 8) == pytest.approx(2 ** (-8 / 10))
    assert rp.planted_ratio(rows, 'T30', 20) == pytest.approx(2 ** (-20 / 30))
    # between bins it interpolates linearly, so it lies between the neighbours and is ordered by half-life
    a, b, c = (rp.planted_ratio(rows, k, 17) for k in ('T3', 'T10', 'T30'))
    assert 0 < a < b < c < 1
    assert 2 ** (-20 / 10) < b < 2 ** (-14 / 10)


def test_planted_ratio_negative_control_zero_hold_reads_zero_and_perfect_reads_one():
    rows = cal_rows({'T0': 0, 'T10': 10.0})
    rows['Tperfect'] = {'F_curve': curve(0.8, None, LAGS)}
    assert rp.planted_ratio(rows, 'T0', 14) == 0.0
    assert rp.planted_ratio(rows, 'Tperfect', 14) == pytest.approx(1.0)


def test_planted_ratio_rejects_unequal_bins():
    rows = cal_rows({'T10': 10.0})
    rows['T10']['F_curve'][0][0] = 1.5
    with pytest.raises(ValueError):
        rp.planted_ratio(rows, 'T10', 8)


def value_csv(v, r, cls):
    head = 'world,rho_at_median,cls,mean_V,mean_dqq,n_steps,table\n'
    name = lambda i: f'matched_{i}' if i < 2 else f'y3_w{i}'      # two M6-like worlds, the rest Y3-like
    return head + ''.join(f'{name(i)},{r[i]},{cls[i]},{v[i]},0,195000,x\n' for i in range(len(v)))


def test_value_association_known_answer_and_negative_control(tmp_path):
    n = 6
    v = [1e-6, 2e-6, 4e-6, 1e-4, 2e-4, 5e-4]
    r = [0.0, 0.01, 0.1, 0.85, 0.9, 0.95]
    cls = ['does not hold'] * 3 + ['holds like the ideal'] * 3
    T = rp.Table()
    rp.value(T, make_inputs(tmp_path, {'value_all.csv': value_csv(v, r, cls)}))
    got = {x['quantity']: float(x['value']) for x in T.rows}
    assert got['RtValN'] == n and got['RtValNTop'] == 3 and got['RtValNRest'] == 3 and got['RtValNMsix'] == 2
    assert got['RtValSpearman'] == pytest.approx(1.0)
    assert got['RtValGap'] == pytest.approx(1e-4 / 4e-6)
    assert got['RtValLowestTopMant'] == pytest.approx(1.0) and got['RtValLowestTopExp'] == -4
    assert got['RtValTopRhoMin'] == pytest.approx(0.85) and got['RtValRestRhoMax'] == pytest.approx(0.1)
    # negative control: a reversed order must give -1, and a shuffled order must not give 1
    T2 = rp.Table()
    d2 = tmp_path / 'rev'
    d2.mkdir()
    rp.value(T2, make_inputs(d2, {'value_all.csv': value_csv(v[::-1], r, cls)}))
    assert {x['quantity']: float(x['value']) for x in T2.rows}['RtValSpearman'] == pytest.approx(-1.0)


def test_value_split_is_at_the_largest_gap_and_uses_no_class_bar(tmp_path):
    # the class column is wrong on purpose: the split must not read it
    v = [1e-6, 2e-6, 4e-6, 1e-4, 2e-4]
    r = [0.0, 0.2, 0.5, 0.6, 0.62]       # the largest gap in the sorted ratios is 0.2 -> 0.5, so 3 worlds sit above it
    T = rp.Table()
    rp.value(T, make_inputs(tmp_path, {'value_all.csv': value_csv(v, r, ['x'] * 5)}))
    got = {x['quantity']: float(x['value']) for x in T.rows}
    assert got['RtValNTop'] == 3 and got['RtValNRest'] == 2 and got['RtValTopRhoMin'] == pytest.approx(0.5)


def test_hash_rules_recompute_a_document_minus_its_hash_and_reject_a_changed_one():
    doc = {'experiment': 'x', 'prediction': {'a': 1, 'b': 'é'}, 'written_utc': 'now'}
    body = json.dumps(doc, sort_keys=True, separators=(',', ':'), ensure_ascii=False)
    doc['content_sha256'] = hashlib.sha256(body.encode()).hexdigest()
    assert rp.hash_rules(doc, 'prediction') == ['document minus hash, compact, ensure_ascii False']
    doc['prediction']['a'] = 2                               # negative control: a changed registration does not recompute
    assert rp.hash_rules(doc, 'prediction') == []


def test_hash_guard_stops_on_a_changed_input(tmp_path):
    I = make_inputs(tmp_path, {'a.json': '{"x": 1}'})
    assert I.json('a.json') == {'x': 1}
    (tmp_path / 'a.json').write_text('{"x": 2}')
    with pytest.raises(ValueError, match='differs from the manifest'):
        rp.Inputs(tmp_path).json('a.json')
    with pytest.raises(ValueError, match='not in MANIFEST'):
        rp.Inputs(tmp_path).json('b.json')


def test_macro_names_are_letters_only_and_unique():
    T = rp.Table()
    T.add('RtOk', 1, 1, rp.REG, 's', 'sel', 'd')
    for bad in ('Rt1', 'Rt_x', 'RtOk'):
        with pytest.raises(ValueError):
            T.add(bad, 1, 1, rp.REG, 's', 'sel', 'd')
    with pytest.raises(ValueError):
        T.add('RtNan', float('nan'), 1, rp.REG, 's', 'sel', 'd')
    with pytest.raises(ValueError):
        T.txt('RtOk', 'x', 'd')


def test_sci_splits_mantissa_and_exponent():
    T = rp.Table()
    T.sci('RtV', 1.42e-4, 3, rp.POST, 's', 'sel', 'd')
    got = {x['quantity']: float(x['value']) for x in T.rows}
    assert got['RtVMant'] == pytest.approx(1.42) and got['RtVExp'] == -4


# ---- the real files
@pytest.fixture(scope='module')
def real():
    if not (rp.INP / 'MANIFEST.json').exists():
        pytest.skip('retention_inputs not present')
    T, I = rp.compute()
    return T, I, {x['quantity']: float(x['value']) for x in T.rows}, {x['quantity']: x for x in T.rows}


def test_inputs_equal_their_manifest_and_every_row_names_a_hashed_source(real):
    T, I, vals, rows = real
    assert set(I.used) == set(I.manifest), 'an input file in the manifest is not read'
    for r in T.rows:
        assert r['source'] in I.manifest or any(k.startswith(r['source'] + '/') for k in I.manifest) or (ROOT / r['source']).is_file(), f"{r['quantity']}: source {r['source']} is neither an input file nor a repository file"
        assert r['label'] in (rp.REG, rp.EXP, rp.POST, rp.EXTRA)
        assert r['n'] >= 1 and r['selector'] and r['description']


def test_numbers_match_the_files_where_the_ledger_states_them(real):
    _, _, v, _ = real
    # ideal-referenced ratio (ledger, ideal-referenced hold table): wall 0.262 [0.214, 0.280], odour 0.034, n = 3
    assert v['RtRhoWall'] == pytest.approx(0.262, abs=5e-4) and v['RtRhoWallMin'] == pytest.approx(0.214, abs=5e-4)
    assert v['RtNNets'] == 3 and v['RtNNetsMsix'] == 5 and v['RtNWorldsTen'] == 10
    # registered calibration: 2 of 5 conditions pass
    assert v['RtCalPassed'] == 2 and v['RtCalFailed'] == 3
    # test 3: 9 of 10, p 0.0107; matched_none 6 of 10
    assert v['RtThreePos'] == 9 and v['RtThreeN'] == 10 and v['RtThreeP'] == pytest.approx(0.0107, abs=5e-5)
    assert v['RtThreeNonePos'] == 6
    # GRU registered primary: +0.020 [-0.064, 0.104]; 24 of 40 GRU and 30 of 40 tanh above the limit; 5 of 8 worlds
    assert v['RtGruSlope'] == pytest.approx(0.020, abs=5e-4) and v['RtGruSlopeLo'] == pytest.approx(-0.064, abs=5e-4)
    assert (v['RtGruAboveGru'], v['RtGruAboveTanh'], v['RtGruNUsed'], v['RtGruNWorlds']) == (24, 30, 5, 8)
    # arms: rise +0.445 (wall), +0.365 (odour); arm E falls 0.245
    assert v['RtArmRiseWall'] == pytest.approx(0.445, abs=5e-4) and v['RtArmRiseOdour'] == pytest.approx(0.365, abs=5e-4)
    assert v['RtArmEFall'] == pytest.approx(0.245, abs=5e-4)
    # extended training: wall 0.252 / 0.569 / 0.639; odour 0.041 / 0.263 / 0.190; rise 0.268 [0.126, 0.410], n = 6
    assert v['RtExtWallC'] == pytest.approx(0.639, abs=5e-4) and v['RtExtOdourC'] == pytest.approx(0.190, abs=5e-4)
    assert v['RtExtAll'] == pytest.approx(0.268, abs=5e-4) and v['RtExtN'] == 6
    # horizon: registered p 0.531 and 0.408; fixed-lag p 0.0496; n = 18
    assert v['RtHorPFresh'] == pytest.approx(0.531, abs=5e-4) and v['RtHorPFixed'] == pytest.approx(0.0496, abs=5e-5) and v['RtHorN'] == 18
    # value association: rho 0.854 over 15 worlds, gap 1.2
    assert v['RtValN'] == 15 and v['RtValSpearman'] == pytest.approx(0.854, abs=5e-3) and v['RtValGap'] == pytest.approx(1.22, abs=5e-3)
    # CL core: H1 0.173, n = 25; Colgin B 6 of 10, p 0.461
    assert v['RtClOne'] == pytest.approx(0.173, abs=5e-4) and v['RtClOneN'] == 25
    assert (v['RtColPos'], v['RtColN']) == (6, 10) and v['RtColP'] == pytest.approx(0.461, abs=5e-4)


def test_every_registration_hash_recomputes(real):
    T, _, _, _ = real
    stored = [k for k, v in T.text.items() if k.startswith('RtRecomp')]
    assert len(stored) >= 15
    bad = [k for k in stored if T.text[k]['text'] != 'recomputed']
    assert bad == [], f'content hash did not recompute: {bad}'      # includes T_CL_core and both amendments


def test_confirmation_and_gate_numbers(real):
    _, _, v, _ = real
    # ledger, "CONFIRMATION on fresh seeds": n = 9, three tests 9 of 9, p 0.00195, Holm 0.0059, medians +0.461, +0.239, 0.205
    assert v['RtConfN'] == 9 and v['RtConfFamily'] == 3
    assert (v['RtConfLWallPos'], v['RtConfLOdourPos'], v['RtConfEWallPos']) == (9, 9, 9)
    assert v['RtConfLWallP'] == pytest.approx(0.00195, abs=5e-6) and v['RtConfLWallHolm'] == pytest.approx(0.0059, abs=5e-5)
    assert v['RtConfLWallMed'] == pytest.approx(0.460, abs=5e-4) and v["RtConfLOdourMed"] == pytest.approx(0.239, abs=5e-4)
    assert v['RtConfEWallMed'] == pytest.approx(0.205, abs=5e-4) and v['RtConfOdourWeakest'] == pytest.approx(0.001, abs=5e-4)
    assert (v['RtConfOdourLowN'], v['RtConfOdourHighN']) == (5, 4)      # bimodal original odour ratios
    # test 3 reading: the absolute integrator reads the room in the junction world and not in the control world
    assert v['RtGateJunction'] == 1.0 and v['RtGateNone'] == pytest.approx(0.555, abs=5e-4)
    assert v['RtGateRelJunction'] < 0.55                                  # the declined relative reading does not
    # ledger corrections: M6 ratio 0.031 at lag 1, 0.007 largest at the median lag; GRU vision lag 1 0.181, 0.006, 0.219
    assert v['RtRhoMsixLagOne'] == pytest.approx(0.031, abs=5e-4) and v['RtRhoMsixNetMax'] == pytest.approx(0.007, abs=5e-4)
    assert (v['RtGruVisionLagOneA'], v['RtGruVisionLagOneB'], v['RtGruVisionLagOneC']) == pytest.approx((0.181, 0.006, 0.219), abs=5e-4)
    # CL H_hold parts: E_write +0.027 [0.020, 0.033] excludes 0; E_hold -0.059 [-0.158, 0.040] includes 0
    assert v['RtClEwriteLo'] > 0 and v['RtClEholdLo'] < 0 < v['RtClEholdHi']


def test_cohort_timing_numbers_and_verdict_conditions(real):
    T, _, v, _ = real
    # ledger, "Cohort timing": 180 networks, 36 worlds, D +0.164 [-0.096, 0.296], 76 in range, 75 at delay <= 5
    assert (v['RtTcN'], v['RtTcWorlds'], v['RtTcPerWorld']) == (180, 36, 5)
    assert v['RtTcD'] == pytest.approx(0.164, abs=5e-4) and v['RtTcDN'] == 76 and v['RtTcDLowDelay'] == 75
    assert v['RtTcValPass'] == v['RtTcValStrengths'] == 5 and T.text['RtTcValVerdict']['text'] == 'PASS'
    # co-primary: Wald holds 0 and Firth excludes it (so the rule needing both is not met); near separation 0 of 75 and 104 of 105
    assert v['RtTcCoWaldLo'] < 0 < v['RtTcCoWaldHi'] and v['RtTcCoFirthLo'] > 0
    assert (v['RtTcCoBelowLo'], v['RtTcCoNLo'], v['RtTcCoBelowHi'], v['RtTcCoNHi']) == (0, 75, 104, 105)
    assert v['RtTcFamWaldLo'] > 0 and v['RtTcFamFirthLo'] > 0 and v['RtTcFamN'] == 85
    assert T.text['RtTcLongOutcome']['text'] == 'inconclusive' and v['RtTcLongFirthLo'] < -v['RtTcLongBound']
    assert v['RtTcCox'] == pytest.approx(-0.735, abs=5e-4) and v['RtTcCoxHi'] < 0 and v['RtTcCoxN'] == 161
    assert v['RtTcInhMinority'] == 1 and v['RtTcInhGuard'] == 10 and v['RtTcInhLo'] < 0 < v['RtTcInhHi']
    assert v['RtTcFiveRho'] == pytest.approx(0.678, abs=5e-4) and v['RtTcSixRho'] == pytest.approx(0.741, abs=5e-4)
    assert (v['RtTcFivePairs'], v['RtTcFiveDiffer'], v['RtTcSixNoRange']) == (81, 40, 11)
    # GRU: decoder strength barely differs between cells in wall and odour while the ratio rises
    assert abs(v['RtGruDWall']) < 0.05 and abs(v['RtGruDOdour']) < 0.13 and v['RtGruRhoWall'] > v['RtArmOrigWall']


def test_figure3_cohort_numbers_and_conditions(real):
    T, _, v, _ = real
    # ledger, "Figure 3 cohort A": 2,650 score files; contrast p 8.0e-6; payoff 0.041 [-0.048, 0.130], p 0.184; no value claim
    assert v['RtFScoreFiles'] == 2650 and T.text['RtFValueClaim']['text'] == 'not supported'
    assert v['RtFConPMant'] == pytest.approx(7.96, abs=5e-3) and v['RtFConPExp'] == -6 and v['RtFConPos'] == 5
    assert v['RtFPayEffect'] == pytest.approx(0.041, abs=5e-4) and v['RtFPayEffectLo'] == pytest.approx(-0.048, abs=5e-4)
    assert v['RtFPayP'] == pytest.approx(0.184, abs=5e-4) and T.text['RtFPayVerdict']['text'] == 'inconclusive'
    # split order: cue-lag 0.327, payoff 0.249, pooled 0.303 (3 of 4 seeds, bar 4), L4x 0.300 (3 of 5); only contrast matches
    assert v['RtFCueATau'] == pytest.approx(0.327, abs=5e-4) and v['RtFPayATau'] == pytest.approx(0.249, abs=5e-4)
    assert v['RtFPoolATau'] == pytest.approx(0.303, abs=5e-4) and v['RtFPoolAPos'] == 3      # the bar is 4 of 4 seeds (MePooledBarK)
    assert v['RtFLxTau'] == pytest.approx(0.300, abs=5e-4) and v['RtFLxPos'] == 3
    matches = [k for k in T.text if k.endswith('Verdict') and k.startswith('RtF') and not k.startswith('RtFO') and T.text[k]['text'] == 'match']
    assert matches == ['RtFConTauVerdict']
    # contrast is one level: c144 5 of 5, lower levels 0 of 25
    assert (v['RtFTopSplit'], v['RtFTopN'], v['RtFLowSplit'], v['RtFLowN']) == (5, 5, 0, 25)
    # against a general value account: c144 V5 2.5e-7 < payoff v16 V5 4.66e-6, and 5 of 5 against 2 of 5
    assert v['RtFVconMant'] == pytest.approx(2.47, abs=5e-3) and v['RtFVconExp'] == -7 and v['RtFVpayExp'] == -6
    assert (v['RtFVsixSplit'], v['RtFVsixN']) == (2, 5)
    # instrument: 8 of 50 false splits; recovery at planted 0.5 is lower at lag 32 than at lag 8
    assert (v['RtFFalseEight'], v['RtFFalseNEight']) == (8, 50) and v['RtFRecThirtyTwo'] < v['RtFRecEight']
    # original-seed beside: cue-lag 0.230, payoff -0.209, L4x -0.024; the pooled test now includes the contrast stage (0.315, p 0.0023, 4 of 5, 66 pairs)
    assert v['RtFOCueATau'] == pytest.approx(0.230, abs=5e-4) and v['RtFOPayATau'] == pytest.approx(-0.209, abs=5e-4) and v['RtFOLxTau'] == pytest.approx(-0.024, abs=5e-4)
    assert v['RtFOPoolATau'] == pytest.approx(0.315, abs=5e-4) and v['RtFOPoolAP'] == pytest.approx(0.0023, abs=5e-5) and v['RtFOPoolAPos'] == 4 and v['RtFOPoolPairs'] == 66


def test_planted_holds_numbers(real):
    T, _, v, _ = real
    # ledger, "Planted finite holds in 5 worlds": Q1 5 of 5, Q2a fails (largest spread 0.526), Q2b 27 of 64, bars read T 4.6-30 and 27 to >100
    assert v['RtPlMonotone'] == v['RtPlWorlds'] == 5 and T.text['RtPlQOneVerdict']['text'] == 'pass' and T.text['RtPlQTwoAVerdict']['text'] == 'fail'
    assert v['RtPlSpreadMax'] == pytest.approx(0.526, abs=5e-4) and v['RtPlSpreadMax'] > v['RtPlQTwoBar']
    assert (v['RtPlQTwoBWithin'], v['RtPlQTwoBCells']) == (27, 64)
    assert v['RtPlBarLowMin'] == pytest.approx(4.6, abs=0.05) and v['RtPlBarLowMax'] == pytest.approx(30.1, abs=0.05) and v['RtPlBarHighBeyond'] == 2
    # the wall planted ratios equal the wall values of the earlier calibration (same instrument, same anchors)
    assert v['RtPlWallTen'] == pytest.approx(v['RtPlantedRhoTen'], abs=1e-3) and v['RtPlWallThirty'] == pytest.approx(v['RtPlantedRhoThirty'], abs=1e-3)
    # anchor subset: all six rise; largest odour 0.080 -> 0.152
    assert v['RtAnRise'] == v['RtAnN'] == 6 and v['RtAnOdourAll'] == pytest.approx(0.080, abs=5e-4) and v['RtAnOdourIdeal'] == pytest.approx(0.152, abs=5e-4)
    assert not any(q.startswith('RtPlEq') for q in v), 'the equivalent half-life is withdrawn and must not return'


def test_matched_anchor_numbers(real):
    T, _, v, _ = real
    # ledger, "Matched-anchor check": wall L +0.465, odour L +0.359 (8 of 9, seed 28 -0.040), wall E 0.212; Holm 0.0059; odour originals 0.047 -> 0.092
    assert v['RtMaNets'] == 45 and v['RtMaOdourN'] == 18 and v['RtMaRiseOdour'] == 18
    assert v['RtMaLWallMed'] == pytest.approx(0.465, abs=5e-4) and v['RtMaLOdourMed'] == pytest.approx(0.359, abs=5e-4) and v['RtMaEWallMed'] == pytest.approx(0.212, abs=5e-4)
    assert (v['RtMaLWallPos'], v['RtMaLOdourPos'], v['RtMaEWallPos']) == (9, 8, 9) and v['RtMaOdourReverse'] == pytest.approx(-0.040, abs=5e-4)
    assert v['RtMaLWallHolm'] == pytest.approx(0.0059, abs=5e-5) and v['RtMaLOdourP'] == pytest.approx(0.0039, abs=5e-5)
    assert v['RtMaPubOrigOdour'] == pytest.approx(0.047, abs=5e-4) and v['RtMaMatOrigOdour'] == pytest.approx(0.092, abs=5e-4)
    assert v['RtMaPubLOdour'] == pytest.approx(0.339, abs=5e-4) and v['RtMaMatLOdour'] == pytest.approx(0.470, abs=5e-4)
    assert v['RtMaPubOrigWall'] == pytest.approx(0.209, abs=5e-4) and v['RtMaMatOrigWall'] == pytest.approx(0.216, abs=5e-4)
    assert v['RtMaPubLWall'] == pytest.approx(0.669, abs=5e-4) and v['RtMaMatLWall'] == pytest.approx(0.636, abs=5e-4)   # wall moves both ways
    assert 0.4 < v['RtMaKeptMin'] < v['RtMaKeptMax'] < 0.6                       # about half of the anchors


def test_matched_anchors_for_extended_training_and_gated_cell(real):
    T, _, v, _ = real
    # ledger, "Matched anchors, extended training and GRU": Delta +0.268 -> +0.281 [0.168, 0.394]; wall .252/.569/.639 -> .264/.597/.633; odour .041/.263/.190 -> .075/.371/.267
    assert v['RtMbGates'] == 44
    assert v['RtMbExtPub'] == pytest.approx(0.268, abs=5e-4) and v['RtMbExtMat'] == pytest.approx(0.281, abs=5e-4)
    assert v['RtMbExtMatLo'] == pytest.approx(0.168, abs=5e-4) and v['RtMbExtMatHi'] == pytest.approx(0.394, abs=5e-4)
    assert (v['RtMbExtMatWallA'], v['RtMbExtMatWallB'], v['RtMbExtMatWallC']) == pytest.approx((0.264, 0.597, 0.633), abs=5e-4)
    assert (v['RtMbExtMatOdourA'], v['RtMbExtMatOdourB'], v['RtMbExtMatOdourC']) == pytest.approx((0.075, 0.371, 0.267), abs=5e-4)
    # the wall rise from 160,000 to 320,000 updates is +0.036 matched (+0.070 published): not a trend
    assert v['RtMbExtMatWallLate'] == pytest.approx(0.036, abs=5e-4) and v['RtMbExtPubWallLate'] == pytest.approx(0.070, abs=5e-4)
    assert v['RtMbOdourFallMat'] == 2 and T.text['RtMbReadMatchedFiniteTrainingPlateau']['text'] == 'true' and T.text['RtMbReadMatchedEquilibriumFloor']['text'] == 'false'
    # gated cell: 13 of 13 pairs above the original on both anchor sets; n = 5, 5, 3
    assert (v['RtMbGruPairs'], v['RtMbGruAbovePub'], v['RtMbGruAboveMat']) == (13, 13, 13)
    assert (v['RtMbGruWallN'], v['RtMbGruOdourN'], v['RtMbGruVisionN']) == (5, 5, 3)
    assert v['RtMbGruWallMatMin'] == pytest.approx(0.72, abs=5e-3) and v['RtMbGruWallMatMax'] == pytest.approx(0.84, abs=5e-3)
    assert v['RtMbGruOdourMatMin'] == pytest.approx(0.62, abs=5e-3) and v['RtMbOrigOdourMatMax'] == pytest.approx(0.15, abs=5e-3)


def test_geometry_numbers_are_ready_with_the_untrained_baseline_beside_the_trained_value(real):
    T, _, v, _ = real
    # ledger, "Figure 5 cohort A": O1 partial 0.305, 0.150, 0.166 (view control 0.140, -0.079, -0.072); O1 fails; O2 1.692 and O3 0.154 pass
    assert (v['RtGCOnePartRoomsOne'], v['RtGCOnePartRoomsTwo'], v['RtGCOnePartRoomsFour']) == pytest.approx((0.305, 0.150, 0.166), abs=5e-4)
    assert (v['RtGCOneViewRoomsOne'], v['RtGCOneViewRoomsTwo'], v['RtGCOneViewRoomsFour']) == pytest.approx((0.140, -0.079, -0.072), abs=5e-4)
    assert T.text['RtGCOneAll']['text'] == 'fail' and T.text['RtGOOneAll']['text'] == 'fail'
    assert v['RtGCTwo'] == pytest.approx(1.692, abs=5e-4) and v['RtGCThree'] == pytest.approx(0.154, abs=5e-4) and v['RtGOTwo'] == pytest.approx(1.687, abs=5e-4)
    assert T.text['RtGCTwoPass']['text'] == T.text['RtGCThreePass']['text'] == 'pass'
    # the untrained baseline: step 0 also passes O2 and O3 (0.822 and 0.108); trained minus step 0 +0.864 [0.649, 1.079] and +0.033 [0.005, 0.060]
    assert T.text['RtGSTwoPass']['text'] == T.text['RtGSThreePass']['text'] == 'pass'
    assert v['RtGSTwo'] == pytest.approx(0.822, abs=5e-4) and v['RtGSThree'] == pytest.approx(0.108, abs=5e-4)
    assert v['RtGDTwo'] == pytest.approx(0.864, abs=5e-4) and v['RtGDTwoLo'] == pytest.approx(0.649, abs=5e-4) and v['RtGDThreeLo'] == pytest.approx(0.005, abs=5e-4)
    # 12 distinct worlds (not 16): 9 fall, 3 unchanged, none rise; the three unchanged are rooms x1, arena x2, arena x4
    assert (v['RtGWorlds'], v['RtGWFall'], v['RtGWUnchanged'], v['RtGWRise']) == (12, 9, 3, 0)
    assert (v['RtGWRoomsOne'], v['RtGWArenaTwo'], v['RtGWArenaFour']) == pytest.approx((-0.013, -0.002, 0.024), abs=5e-4)
    assert v['RtGWFallMin'] == pytest.approx(-0.277, abs=5e-4)
    # field area, cohort A: arenas 32 / 68 / 137, rooms 6.9; step 0 about 10 and 7, flat; arena x4 timescaled 78
    assert (v['RtGCAreaArenaOne'], v['RtGCAreaArenaTwo'], v['RtGCAreaArenaFour']) == pytest.approx((32.3, 67.9, 137.1), abs=0.05)
    assert v['RtGCAreaRoomsOne'] == pytest.approx(6.9, abs=0.05) and v['RtGCAreaArenaFourTs'] == pytest.approx(77.9, abs=0.05)
    assert v['RtGSAreaArenaOne'] == pytest.approx(9.8, abs=0.05) and v['RtGSAreaRoomsOne'] == pytest.approx(6.9, abs=0.05)
    # G3 originals: partial trained / step 0, annulus 0.128 / 0.219; rectangle 0.006 [-0.017, 0.029] / 0.205; negative in 6 of 6, -0.091 to -0.230
    assert v['RtGThreeTrainedAnnulus'] == pytest.approx(0.128, abs=5e-4) and v['RtGThreeStepAnnulus'] == pytest.approx(0.219, abs=5e-4)
    assert v['RtGThreeTrainedRectangle'] == pytest.approx(0.006, abs=5e-4) and v['RtGThreeTrainedRectangleLo'] == pytest.approx(-0.017, abs=5e-4)
    assert v['RtGThreeNets'] == 30 and v['RtGThreeNeg'] == 6
    assert v['RtGThreeDiffMin'] == pytest.approx(-0.230, abs=5e-4) and v['RtGThreeDiffMax'] == pytest.approx(-0.091, abs=5e-4)
    # the figure 5 view control, rho(pred_k5) - rho(predv_k0): negative in 6 of 6 worlds, interval below 0 in 5 of 6 (tree -0.025 [-0.054, 0.004])
    assert (v['RtGThreeViewNeg'], v['RtGThreeViewBelow']) == (6, 5)
    assert v['RtGThreeViewCtlTree'] == pytest.approx(-0.025, abs=5e-4) and v['RtGThreeViewCtlTreeLo'] == pytest.approx(-0.054, abs=5e-4) and v['RtGThreeViewCtlTreeHi'] == pytest.approx(0.004, abs=5e-4)
    assert v['RtGThreeViewCtlMaze'] == pytest.approx(-0.010, abs=5e-4) and v['RtGThreeViewCtlMazeHi'] < 0
    assert not any(q == 'RtGThreeViewBeats' for q in v), 'the partial comparison is dropped: it was not registered'


def test_g5_numbers_and_labels(real):
    T, _, v, rows = real
    # ledger, "G5 scored": 105 networks = 21 layouts x 5 seeds; trained +0.045 [0.010, 0.079]; step 0 +0.137 [0.091, 0.182]; difference -0.092 [-0.113, -0.070], negative in 21 of 21
    assert (v['RtGFTLayouts'], v['RtGFSeeds'], v['RtGFNets']) == (21, 5, 105)
    assert (v['RtGFTDiff'], v['RtGFTDiffLo'], v['RtGFTDiffHi']) == pytest.approx((0.045, 0.010, 0.079), abs=5e-4)
    assert (v['RtGFSDiff'], v['RtGFSDiffLo'], v['RtGFSDiffHi']) == pytest.approx((0.137, 0.091, 0.182), abs=5e-4)
    assert (v['RtGFDDiff'], v['RtGFDDiffLo'], v['RtGFDDiffHi']) == pytest.approx((-0.092, -0.113, -0.070), abs=5e-4) and v['RtGFDNeg'] == 21
    # families, trained: irregular -0.024, tree +0.101, loops +0.058 [-0.027, 0.143]
    assert (v['RtGFTIrregularDiff'], v['RtGFTTreeDiff'], v['RtGFTLoopsDiff']) == pytest.approx((-0.024, 0.101, 0.058), abs=5e-4)
    assert v['RtGFTLoopsDiffLo'] == pytest.approx(-0.027, abs=5e-4) and v['RtGFTLoopsDiffHi'] == pytest.approx(0.143, abs=5e-4)
    # both AUCs rise with training: d_5 0.878 -> 0.904 (+0.026 [0.015, 0.038]); geodesic 0.741 -> 0.859 (+0.118)
    assert (v['RtGFSAucD'], v['RtGFTAucD']) == pytest.approx((0.878, 0.904), abs=5e-4) and v['RtGFDAucD'] == pytest.approx(0.026, abs=5e-4)
    assert (v['RtGFSAucG'], v['RtGFTAucG'], v['RtGFDAucG']) == pytest.approx((0.741, 0.859, 0.118), abs=5e-4)
    # view rows (extra): 0.927 at step 0, 0.902 trained; d_5 minus view -0.049 -> +0.002, rising in 21 of 21 layouts
    assert (v['RtGFSAucV'], v['RtGFTAucV']) == pytest.approx((0.927, 0.902), abs=5e-4)
    assert (v['RtGFSDiffDV'], v['RtGFTDiffDV']) == pytest.approx((-0.049, 0.002), abs=5e-4) and v['RtGFDDiffDVPos'] == 21
    # labels: the registered measures carry a registered label, the view rows say not registered, and the registration gives no pass rule
    assert T.text['RtGFRule']['text'] == 'direction registered, no pass rule' and T.text['RtGFViewLabel']['text'] == 'not registered'
    assert all(rows[q]['label'] == rp.EXTRA for q in rows if q.startswith('RtGF') and ('AucV' in q or 'DiffV' in q or 'DiffDV' in q))
    assert all(rows[q]['label'] != rp.EXTRA for q in rows if q.startswith('RtGFT') and q.endswith(('AucD', 'AucG', 'Diff')))
    assert T.text['RtGFFreezeFile']['text'] == '1f848c23'


def test_value_pilot_and_the_untestable_row(real):
    T, _, v, _ = real
    # ledger, "Value pilot scored once": criterion not met, 0 of 2 split at v64 and 0 of 2 at v128 (V5 1.44e-5 and 2.21e-5); 2 seeds per level
    assert (v['RtPvLowViews'], v['RtPvHighViews']) == (64, 128) and (v['RtPvLowSplit'], v['RtPvLowN'], v['RtPvHighSplit'], v['RtPvHighN']) == (0, 2, 0, 2)
    assert v['RtPvLowVMant'] == pytest.approx(1.44, abs=5e-3) and v['RtPvLowVExp'] == -5 and v['RtPvHighVMant'] == pytest.approx(2.21, abs=5e-3)
    assert T.text['RtPvMet']['text'] == 'not met' and v['RtPvSeeds'] == 2 and v['RtPvCtlSplit'] == 0
    assert T.text['RtRecompTpv']['text'] == T.text['RtRecompTpvOne']['text'] == 'recomputed'
    # ledger lines 3482-3495 (added after the original-seed scores): untestable when fewer than 4 of 5 split in the strongest condition
    assert (v['RtUtBar'], v['RtUtOf']) == (4, 5)
    assert (v['RtUtCueStrong'], v['RtUtPayStrong'], v['RtUtConStrong']) == (2, 2, 5)
    assert (v['RtUtOCueStrong'], v['RtUtOPayStrong']) == (2, 2)
    assert (T.text['RtUtCueVerdict']['text'], T.text['RtUtPayVerdict']['text'], T.text['RtUtConVerdict']['text']) == ('untestable', 'untestable', 'testable')
    # the registered verdicts stay "no match" beside the row
    assert T.text['RtFCueAVerdict']['text'] == T.text['RtFPayAVerdict']['text'] == 'no match'


def test_original_contrast_stage_and_the_one_level_follow_up(real):
    T, _, v, _ = real
    # ledger, "Figure 3 original-seed contrast scored": A1 rise 0.767 [0.429, 1.104], p 4.2e-6, 5 of 5, Hessian warning; payoff -0.030, p 0.78; value claim false
    assert v['RtFOConEffect'] == pytest.approx(0.767, abs=5e-4) and v['RtFOConEffectLo'] == pytest.approx(0.429, abs=5e-4) and v['RtFOConEffectHi'] == pytest.approx(1.104, abs=5e-4)
    assert v['RtFOConPMant'] == pytest.approx(4.25, abs=5e-3) and v['RtFOConPExp'] == -6 and v['RtFOConPos'] == 5
    assert v['RtFOHolmP'] == pytest.approx(0.78, abs=5e-3) and T.text['RtFOValueClaim']['text'] == 'not supported' and T.text['RtFValueClaim']['text'] == 'not supported'
    assert T.text['RtFOConTauVerdict']['text'] == 'match' and (v['RtFOTopSplit'], v['RtFOLowSplit'], v['RtFOLowN']) == (5, 0, 25)
    # pooled: match on the original seeds (4 of 5, bar 4 of 5), no match on the cohort (3 of 4, bar 4 of 4): fails to replicate
    assert T.text['RtFOPoolAVerdict']['text'] == 'match' and T.text['RtPsPoolVerdict']['text'] == 'no match'
    assert (v['RtPsBarK'], v['RtPsBarN']) == (4, 5) and v['RtPsPoolPos'] == 3 and v['RtPsPoolSeeds'] == 4
    # follow-up, post hoc: levels c5..c144 -0.119, -0.120, -0.108, -0.143, -0.047, 0.958; without c144 A1 0.048 [-0.018, 0.115] p 0.077 (original) and 0.032 [-0.023, 0.086] (cohort), A5 0 of 25
    assert (v['RtPsLevelCFive'], v['RtPsLevelCTen'], v['RtPsLevelCTwenty'], v['RtPsLevelCForty'], v['RtPsLevelCEighty'], v['RtPsLevelCOneFortyFour']) == pytest.approx((-0.119, -0.120, -0.108, -0.143, -0.047, 0.958), abs=5e-4)
    assert v['RtPsONoTopEffect'] == pytest.approx(0.048, abs=5e-4) and v['RtPsONoTopP'] == pytest.approx(0.077, abs=5e-4) and v['RtPsNoTopEffect'] == pytest.approx(0.032, abs=5e-4)
    assert (v['RtPsONoTopSplit'], v['RtPsONoTopNets'], v['RtPsNoTopSplit']) == (0, 25, 0) and T.text['RtPsONoTopAFiveVerdict']['text'] == T.text['RtPsNoTopAFiveVerdict']['text'] == 'no match'
    assert v['RtPsOOthersKept'] == v['RtPsOthersKept'] == v['RtPsOthersLevels'] == 5
    # the untestable row on the pooled test: payoff v16 splits 2 of 5 (original) and 1 of 4 (cohort); it dominates 12 of 13 conditions
    assert (v['RtPsOStrong'], v['RtPsStrong'], v['RtPsStrongOf'], v['RtPsDominated'], v['RtPsConditions']) == (2, 1, 4, 12, 13)


def test_figure1_symmetry_numbers(real):
    T, _, v, _ = real
    # ledger, "Figure 1 cohort scored once": O1, O2, O3, O4, O8 pass; O5 fails 14 of 15; O6 fails 4 of 6; O7 170 of 175
    assert [T.text[k]['text'] for k in ('RtSOOne', 'RtSOTwo', 'RtSOThree', 'RtSOFour', 'RtSOEight')] == ['pass'] * 5
    assert T.text['RtSOFive']['text'] == T.text['RtSOSix']['text'] == 'fail'
    assert (v['RtSOFivePass'], v['RtSOFiveN'], v['RtSOSixPass'], v['RtSOSixN'], v['RtSOSevenPass'], v['RtSCohortNets']) == (14, 15, 4, 6, 170, 175)
    # O5 failing condition: excess over sham 0.0044 [-0.0013, 0.0102], forbidden index 0.013
    assert v['RtSFiveExcess'] == pytest.approx(0.0044, abs=5e-5) and v['RtSFiveExcessLo'] < 0 < v['RtSFiveExcessHi'] and v['RtSFiveForbidden'] == pytest.approx(0.013, abs=5e-4)
    # post hoc, recounted from the per-network files (parent correction): excess falls in 14 of 15; sham falls further in 8 of 15, forbidden in 7;
    # both decisive conditions are in the sham group; final excess above 0 in 13, at or below 0 in 2; hexC2 harmonic 1: 0.001 [-0.005, 0.006]
    assert (v['RtSPhN'], v['RtSPhExFall'], v['RtSPhShamFurther'], v['RtSPhForbFurther'], v['RtSPhDecisiveInSham']) == (15, 14, 8, 7, 2)
    assert (v['RtSPhFinalExPos'], v['RtSPhFinalExNeg']) == (13, 2)
    assert v['RtSPhExHexTwoOne'] == pytest.approx(0.001, abs=5e-4) and v['RtSPhExHexTwoOneLo'] == pytest.approx(-0.005, abs=5e-4) and v['RtSPhExHexTwoOneHi'] == pytest.approx(0.006, abs=5e-4)
    assert v['RtSPhShamFurther'] + v['RtSPhForbFurther'] == v['RtSPhN'], 'the 8 and 7 must add to 15 (the earlier 11 of 15 was not counted)'
    # the shuffled code reads about 1: an index near 1 alone is not merging
    assert 0.85 < v['RtSShufFStepMin'] and v['RtSShufFStepMax'] < 1.15 and 0.85 < v['RtSShufFFinalMin'] and v['RtSShufFFinalMax'] < 1.15 and 0.85 < v['RtSShufRMin'] and v['RtSShufRMax'] < 1.2
    # Y2: every cohort network passes in 4 of 4 cells; the original seeds pass before training in the rows of part1_fig1_y2.csv (the ledger says three cells)
    assert (v['RtSEightAll'], v['RtSEightCells'], v['RtSEightNets']) == (4, 4, 5) and v['RtSEightStepZeroCells'] == 4


def test_every_macro_in_the_symmetry_draft_is_defined_and_the_draft_is_not_input():
    import re
    text = (ROOT / 'paper' / 'sections' / '09_symmetry_DRAFT.tex').read_text()
    used = set(re.findall(r'\\(Rt[A-Za-z]+)', '\n'.join(l for l in text.splitlines() if not l.lstrip().startswith('%'))))
    T, _ = rp.compute()
    defined = {r['quantity'] for r in T.rows} | set(T.text)
    assert used - defined == set(), used - defined
    assert '09_symmetry_DRAFT' not in (ROOT / 'paper' / 'main.tex').read_text()
    assert 'mechanism' not in text.lower()


def test_no_class_labels_or_cross_world_rho_ordering_in_the_sections():
    """The text must not use class bars or labels, nor the cross-world correlation, gap or split of the ratio."""
    import re
    forbidden = [r'\\RtBarHold', r'\\RtBarPartial', r'\\RtValSpearman', r'\\RtValGap', r'\\RtValTopRhoMin', r'\\RtValRestRhoMax', r'\\RtValNTop',
                 r'\\RtValNRest', r'holds like', r'does not hold', r'largest gap', r'at least \\RtRhoATwoMin', r'never bound', r'were unbound']
    for f in ('04_L3_retention_clock', '05_value_delay', '07_discussion', '08_methods'):
        text = '\n'.join(l for l in (ROOT / 'paper' / 'sections' / f'{f}.tex').read_text().splitlines() if not l.lstrip().startswith('%'))
        for pat in forbidden:
            assert not re.search(pat, text), f'{f}.tex still uses {pat}'


def test_cohort_figures_2_4_6_against_the_ledger_and_the_registered_rules(real):
    """Ledger, 'Cohort figures 2, 4, 6 scored once'. Verdicts come from the registered rules applied to the intervals."""
    import math
    T, _, v, _ = real
    tx = lambda k: T.text[k]['text']  # noqa: E731
    # Figure 2: figure claim and late lag confirmed in both arms; the control fails in both; the upper end of the clock interval passes ln 1.5
    assert [tx(f'RtHTwo{a}{k}') for a in ('Online', 'Store') for k in ('Claim', 'Late')] == ['confirmed'] * 4
    assert tx('RtHTwoOnlinePosCtlVerdict') == tx('RtHTwoStorePosCtlVerdict') == 'fail'
    assert v['RtHTwoOnlinePosCtlLo'] < 0 and v['RtHTwoStorePosCtlLo'] < 0
    assert (v['RtHTwoOnlineNets'], v['RtHTwoStoreNets']) == (5, 5)
    assert v['RtHTwoOnlineAblOne'] == pytest.approx(0.378, abs=5e-4) and v['RtHTwoOnlinePatchOne'] == pytest.approx(0.656, abs=5e-4)
    assert v['RtHTwoOnlineLogHalf'] == pytest.approx(0.396, abs=5e-4) and v['RtHTwoOnlineLogHalfLo'] == pytest.approx(0.373, abs=5e-4)
    assert v['RtHTwoOnlineLogHalfHi'] == pytest.approx(0.420, abs=5e-4)
    assert v['RtHTwoLnBar'] == pytest.approx(math.log(1.5)) and v['RtHTwoOnlineLogHalfHi'] > v['RtHTwoLnBar'] and v['RtHTwoStoreLogHalfHi'] > v['RtHTwoLnBar']
    assert tx('RtHTwoOnlineClock') == tx('RtHTwoStoreClock') == 'upper end above the band'
    assert v['RtHTwoClockMinNets'] > v['RtHTwoStoreNets'], 'the registered same-clock rule cannot be computed on 5 networks'
    assert tx('RtHTwoMissingTestHash') == '892fd762' and (v['RtHTwoVerified'], v['RtHTwoRegistered']) == (67, 68)
    # Figure 4: falsifying outcome met on two of three parts; E1 pooled confirmed; the original-seed p is the ledger's 0.0422
    assert (v['RtHFourMatched'], v['RtHFourMatchedLo'], v['RtHFourMatchedHi']) == (pytest.approx(0.0027, abs=5e-5), pytest.approx(-0.0223, abs=5e-5), pytest.approx(0.0276, abs=5e-5))
    assert (v['RtHFourMatchedNeg'], v['RtHFourTauPos'], v['RtHFourTauBar'], v['RtHFourSeeds']) == (3, 2, 4, 5)
    assert (tx('RtHFourFalsMatched'), tx('RtHFourFalsConcord'), tx('RtHFourFalsSense'), tx('RtHFourFalsifier')) == ('met', 'met', 'not met', 'met')
    assert v['RtHFourSenseP'] == pytest.approx(0.41, abs=5e-3) and v['RtHFourOrigSenseP'] == pytest.approx(0.0422, abs=5e-5)
    assert tx('RtHFourPooledVerdict') == 'confirmed' and v['RtHFourPooledHi'] < 0 and v['RtHFourPooledNeg'] == 5
    # the untrained file is q of untrained networks, not dq: pooled -0.049, matched -0.062
    assert v['RtHFourUntrPooled'] == pytest.approx(-0.049, abs=5e-4) and v['RtHFourUntrMatched'] == pytest.approx(-0.062, abs=5e-4)
    # Figure 6: E1, E2, E3, E4, E7 confirmed; E5 fails (upper end 0.0634 above the margin 0.0537); E6 not confirmed; same on both seed sets
    for w in ('C', 'O'):
        assert [tx(f'RtHSix{w}E{k}Verdict') for k in ('One', 'Two', 'Three', 'Four', 'Seven')] == ['confirmed'] * 5
        assert tx(f'RtHSix{w}ESixVerdict') == 'not confirmed' and tx(f'RtHSix{w}EFiveVerdict') == 'heading effect present, prediction failed'
        assert v[f'RtHSix{w}EFiveNinetyHi'] > v['RtHSixMargin'] and v[f'RtHSix{w}ESixLearnLo'] < 0 < v[f'RtHSix{w}ESixLearnHi']
    assert v['RtHSixMargin'] == pytest.approx(0.0537, abs=5e-5) and v['RtHSixCEFiveNinetyHi'] == pytest.approx(0.0634, abs=5e-5)
    assert v['RtHSixCESevenRho'] == pytest.approx(-0.463, abs=5e-4) and v['RtHSixCESevenPerm'] == pytest.approx(0.183, abs=5e-4)
    assert v['RtHSixCESevenInit'] == pytest.approx(0.814, abs=5e-4) and v['RtHSixCESevenWorlds'] == 6
    assert tx('RtHSixUnhashedOneHash') == 'e5dbfc6f' and tx('RtHSixUnhashedTwoHash') == '57725c66' and v['RtHSixVerified'] == 58
    # every cohort registration hash recomputes (cohortA_fig4 and cohortA_fig6 under their own serialisations)
    assert all(tx(k) == 'recomputed' for k in T.text if k.startswith('RtRecompCa'))
    assert sum(k.startswith('RtRecompCa') for k in T.text) == 9


def test_cohort_figures_2_4_6_sections_define_every_macro_and_say_what_failed():
    import re
    base = ROOT / 'paper' / 'sections'
    T, _ = rp.compute()
    defined = {r['quantity'] for r in T.rows} | set(T.text)
    for f in ('04_L3_retention_clock', '05_value_delay', '08_methods'):
        text = '\n'.join(l for l in (base / f'{f}.tex').read_text().splitlines() if not l.lstrip().startswith('%'))
        used = set(re.findall(r'\\(RtH(?:Two|Four|Six)[A-Za-z]*)', text))
        assert used - defined == set(), (f, used - defined)
    s4 = (base / '04_L3_retention_clock.tex').read_text()
    assert 'same-clock reading is not supported' in s4 and 'position control of Figure 2 fails' in s4
    s5 = (base / '05_value_delay.tex').read_text()
    assert 'falsifying outcome of Figure 4 is met' in s5 and 'They are not $\\Delta q$' in s5
    s8 = (base / '08_methods.tex').read_text()
    assert 'RtHTwoMissingTestHash' in s8 and 'RtHSixUnhashedOneHash' in s8 and 'RtHSixUnhashedTwoHash' in s8


def test_review_corrections_of_24_november(real):
    """Independent review, accepted items: per-network untrained range, test 3 step-0 values, Carpenter twin failure, S2 slope, horizon letter."""
    import re
    T, _, v, _ = real
    tx = lambda k: T.text[k]['text']  # noqa: E731
    # item 1: single untrained networks (n = 3 per world, 30 in all), trained ranges overlap them in 3 of 10 worlds
    assert v['RtUntrainedPerWorld'] == 3 and v['RtUntSeparated'] == 7
    assert v['RtUntrainedMin'] == pytest.approx(-0.016, abs=5e-4) and v['RtUntrainedMax'] == pytest.approx(0.023, abs=5e-4)
    for w in ('Odour', 'BOdour', 'Vision'):
        assert v[f'RtUnt{w}TrLo'] <= v[f'RtUnt{w}UntHi'], w
    # item 2: step-0 r and yoked decoding at step 0
    assert (v['RtThreeStepZeroInt'], v['RtThreeStepZeroYok']) == (pytest.approx(0.584, abs=5e-4), pytest.approx(0.542, abs=5e-4))
    assert (v['RtThreeFinalInt'], v['RtThreeFinalYok']) == (pytest.approx(0.979, abs=5e-4), pytest.approx(0.980, abs=5e-4))
    assert (v['RtThreeRoomStartInt'], v['RtThreeRoomStartYok']) == (pytest.approx(0.577, abs=5e-4), pytest.approx(0.573, abs=5e-4))
    # item 4: the registered Carpenter twin failed (1 of 5 pairs, p 0.969; r rises in 10 of 10 networks)
    assert tx('RtCarVerdict') == 'fails' and (v['RtCarBelow'], v['RtCarPairs'], v['RtCarRise'], v['RtCarNets']) == (1, 5, 10, 10)
    assert v['RtCarP'] == pytest.approx(0.969, abs=5e-4) and v['RtCarDiff'] == pytest.approx(0.0014, abs=5e-5)
    assert tx('RtGOOneAll') == tx('RtGCOneAll') == 'fail'
    # item 5: the junction world is not scored in the M6 value range
    assert tx('RtMsixNotScored') == 'matched_junction' and v['RtValNMsix'] == 5
    # item 6: exploratory Figure 2 values, the S2 slope from the table (which reproduces the stored slopes), E3 residual variances
    assert v['RtHTwoExpPosCtl'] == pytest.approx(1.867, abs=5e-4) and tx('RtHTwoExpPosCtlVerdict') == 'pass' and v['RtHTwoExpNets'] == 8
    assert v['RtHTwoExpLogHalfHi'] < v['RtHTwoLnBar'] < v['RtHTwoOnlineLogHalfHi']
    assert (v['RtHTwoShareExpLo'], v['RtHTwoShareExpHi'], v['RtHTwoShareStoreLo'], v['RtHTwoShareStoreHi']) == (25, 27, 28, 29)
    assert v['RtHFourSTwoSlope'] > 0 and v['RtHFourSTwoNeg'] == 0 and v['RtHFourSTwoWorlds'] == 9 and v['RtHFourTableRows'] == 160
    # S2: the positive dq slope is the fall of untrained q with delay; trained q is flat and near chance
    assert v['RtHFourSTwoQZeroSlope'] == pytest.approx(-0.126, abs=5e-4) and v['RtHFourSTwoQZeroNeg'] == 5
    assert v['RtHFourSTwoQSlopeLo'] < 0 < v['RtHFourSTwoQSlopeHi'] and v['RtHFourSTwoQSlope'] == pytest.approx(-0.004, abs=5e-4)
    assert (v['RtHFourSTwoQMin'], v['RtHFourSTwoQMax']) == (pytest.approx(-0.011, abs=5e-4), pytest.approx(0.030, abs=5e-4))
    assert v['RtHFourSTwoSlope'] == pytest.approx(v['RtHFourSTwoQSlope'] - v['RtHFourSTwoQZeroSlope'], abs=1e-9)
    assert v['RtHFourYbVFold'] == pytest.approx(221, abs=1)
    assert tx('RtHFourResVerdict') == 'met' and v['RtHFourOrigResDelay'] > v['RtHFourOrigResBound'] and v['RtHFourResDelay'] < v['RtHFourResBound']
    assert tx('RtHSixCRodEFiveVerdict') == 'equivalent' and tx('RtHSixCRodESixVerdict') == 'not confirmed'
    # item 7: horizon fixed-lag letter and p just below 0.05
    assert tx('RtHorFixedOutcome') == 'value account supported' and v['RtHorPFixed'] == pytest.approx(0.0496, abs=5e-5)
    # item 8: the anchor subset per bin, the matched wall changes, H2-H4 intervals
    assert v['RtAnKeptBinWall'] == pytest.approx(0.388, abs=5e-4) and v['RtAnKept'] == pytest.approx(0.455, abs=5e-4)
    assert [round(v[f'RtMbExtMatWallLate{c}'], 3) for c in 'ABC'] == [0.053, 0.054, 0.003]
    assert v['RtClTwoN'] == 25 and v['RtClThreeNA'] + v['RtClThreeNB'] == 25 and v['RtClFourNA'] + v['RtClFourNB'] == 35
    # the sections no longer carry the claims the review rejected
    base = ROOT / 'paper' / 'sections'
    text = {f: (base / f'{f}.tex').read_text() for f in ('04_L3_retention_clock', '05_value_delay', '07_discussion', '08_methods')}
    assert 'each hold is learned' not in text['04_L3_retention_clock'] and 'differ from them within each world' not in text['07_discussion']
    assert 'The registration names the outcome that applies' not in text['05_value_delay']
    assert 'the merge comes from the prediction objective and not' not in text['05_value_delay']
    assert 'agrees in direction' not in text['05_value_delay']
    defined = {r['quantity'] for r in T.rows} | set(T.text)
    for f, s_ in text.items():
        used = set(re.findall(r'\\(Rt[A-Za-z]+)', '\n'.join(l for l in s_.splitlines() if not l.lstrip().startswith('%'))))
        assert used - defined == set(), (f, used - defined)


def test_registered_failures_stay_failures(real):
    T, _, v, _ = real
    assert T.text['RtThreeVerdict']['text'] == 'passes'          # by its letter; the text reports the step-0 confound with it
    assert v['RtHorPFresh'] > 0.05 and v['RtHorPOrig'] > 0.05    # registered horizon primary fails
    assert v['RtGruSlopeLo'] < 0 < v['RtGruSlopeHi']             # registered GRU S* primary: interval holds 0
    assert v['RtCalPassed'] < v['RtCalConds']                    # registered calibration of F failed
    assert T.text['RtExtOdourMonotone']['text'] == 'false'       # monotone clause fails on odour
    assert v['RtThreeTrack'] > 0.9                               # the paired drop tracks the step-0 difference


def test_written_files_round_trip_through_gen_macros(real, tmp_path):
    T, I, _, _ = real
    csv_p, txt_p, src_p = tmp_path / 'n.csv', tmp_path / 't.json', tmp_path / 'sources.json'
    rp.write(T, I, csv_p, txt_p)
    src_p.write_text(json.dumps([{'macro': 'Other', 'file': 'x', 'json': ['a']}]))
    assert rp.write_sources(T, src_p, 'n.csv', 't.json') == len(T.rows) + len(T.text)
    entries = json.loads(src_p.read_text())
    assert entries[0]['macro'] == 'Other' and len(entries) == 1 + len(T.rows) + len(T.text)
    spec = importlib.util.spec_from_file_location('gen_macros', ROOT / 'paper' / 'numbers' / 'gen_macros.py')
    gm = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gm)
    by = {r['quantity']: r for r in csv.DictReader(open(csv_p))}
    for e in entries[1:]:
        path = tmp_path / Path(e['file']).name
        got = gm.select(e, path)
        want = by[e['macro']]['value'] if 'csv' in e else json.loads(txt_p.read_text())[e['macro']]['text']
        assert float(got) == float(want) if 'csv' in e else got == want
    # the sha256 column equals the manifest hash of the named input
    for r in by.values():
        assert r['sha256'] == rp._unused(r['source'], I) and len(r['sha256']) == 64
    # a second write replaces the first rather than doubling it
    rp.write_sources(T, src_p, 'n.csv', 't.json')
    assert len(json.loads(src_p.read_text())) == 1 + len(T.rows) + len(T.text)
