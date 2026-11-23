#!/usr/bin/env python3
"""Numbers for the methods section of the paper (paper/sections/08_methods.tex), from code, configs and records.

    python project7_retention/analysis/methods_paper_numbers.py      # from the repository root

Inputs (no network is loaded; nothing is computed from network outputs):
  code       project5_symmetry/training/ensemble.py, project5_symmetry/experiments/run_ensemble_sweep.py,
             project5_symmetry/analysis/stage2_retention.py, utils/Architectures.py,
             project7_retention/training/train.py, project7_retention/analysis/{side_retention,retention_l4}.py,
             project7_retention/analysis/guarded_run.sh
  configs    reports/data/methods_inputs/L4_config_*.json (config.json of two L4 networks, copied from cpu-angad;
             reports/data/methods_inputs/MANIFEST.json holds their sha256)
  records    project7_retention/predictions/*.json (registration and amendment files), predictions/AMENDMENT_LOG.md,
             reports/data/methods_inputs/cohortA_checks_SUMMARY.json, reports/data/methods_inputs/deviations_excerpt.txt
             (verbatim lines of AMENDMENT_LOG.md and EXPERIMENT_LEDGER.md section 38),
             reports/data/methods_inputs/init_check_output.txt (j3_comp starting-weight check)
Outputs:
  reports/data/methods_paper_numbers.csv   quantity, value, description (numbers; gen_macros.py 'csv' selector)
  reports/data/methods_paper_text.json     {quantity: {"text": ..., "description": ...}} for times and hash
                                           prefixes, which are not numbers (gen_macros.py 'json' selector)
Every content hash quoted is recomputed here from the file: sha256 of json.dumps of the hashed key with sorted keys,
either with compact separators or (L4x.json) with a one-space indent; a file whose stored hash is reproduced by
neither rule, or by both, stops the run.
"""
from __future__ import annotations

import csv
import datetime
import hashlib
import json
import math
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
P7 = ROOT / 'project7_retention'
PRED = P7 / 'predictions'
INP = P7 / 'reports' / 'data' / 'methods_inputs'
OUT_CSV = P7 / 'reports' / 'data' / 'methods_paper_numbers.csv'
OUT_TXT = P7 / 'reports' / 'data' / 'methods_paper_text.json'
MONTH = {11: 'November'}


def one(text: str, pattern: str, where: str, flags=re.M):
    m = re.findall(pattern, text, flags)
    if len(m) != 1:
        raise ValueError(f'{pattern!r} matches {len(m)} times in {where}')
    return m[0]


def code(rel: str, pattern: str):
    return one((ROOT / rel).read_text(), pattern, rel)


def load(name: str) -> dict:
    return json.loads((PRED / f'{name}.json').read_text())


RULES = {'compact': dict(sort_keys=True, separators=(',', ':')),   # sorted keys, no spaces
         'indent1': dict(sort_keys=True, indent=1)}                  # sorted keys, one-space indent, no final newline


def content_hash(doc: dict, key: str, rule: str = 'compact', field: str = 'content_sha256') -> str:
    """sha256 of json.dumps(doc[key]) under one serialisation rule; a mismatch stops the run."""
    h = hashlib.sha256(json.dumps(doc[key], **RULES[rule]).encode()).hexdigest()
    if h != doc[field]:
        raise ValueError(f"{doc.get('experiment')}: {field} does not recompute from '{key}' under rule {rule}")
    return h


def hash_rule(doc: dict, key: str) -> str:
    """The one rule that reproduces the stored content_sha256; none or both stops the run."""
    hits = [r for r, kw in RULES.items()
            if hashlib.sha256(json.dumps(doc[key], **kw).encode()).hexdigest() == doc['content_sha256']]
    if len(hits) != 1:
        raise ValueError(f"{doc.get('experiment')}: rules reproducing content_sha256 from '{key}': {hits}")
    return hits[0]


# ------------------------------------------------------------------ network and training
def network() -> dict:
    cue = json.loads((INP / 'L4_config_cue_lag_L32_seed20.json').read_text())
    rooms = json.loads((INP / 'L4_config_rooms_translation_seed20.json').read_text())
    shared = ('k', 'hidden', 'batch_size', 'path_len', 'anchors', 'n_steps', 'noise_std', 'dropout_p',
              'hidden_init_sigma', 'clip', 'room_weight', 'source', 'policy', 'amp')
    for k in shared:
        if cue[k] != rooms[k]:
            raise ValueError(f'L4 configs differ in {k}')
    if (cue['init'], rooms['init']) != ('seed', 'j3_comp'):
        raise ValueError('unexpected init rules')
    names = [(c['name'], c['predicted']) for c in cue['layout']['obs']]
    if names != [('vision', True), ('cue', False), ('payoff', True)] or [c['name'] for c in rooms['layout']['obs']] != ['vision']:
        raise ValueError(f'unexpected observation channels {names}')
    if 'tbptt' in cue or 'tbptt' in rooms:
        raise ValueError('an L4 config records a BPTT window; the text assumes the full path')
    ens = 'project5_symmetry/training/ensemble.py'
    train = 'project7_retention/training/train.py'
    arch = (ROOT / 'utils' / 'Architectures.py').read_text()
    timescale = int(one((ROOT / train).read_text(), r'neuralTimescale=(\d+)', train))
    q = {
        'hidden': (cue['hidden'], 'hidden units (L4 config.json)'),
        'horizon': (cue['k'], 'rollout horizon k (L4 config.json)'),
        'batch': (cue['batch_size'], 'paths per update (L4 config.json batch_size)'),
        'path_len': (cue['path_len'], 'steps per path (L4 config.json path_len)'),
        'anchors': (cue['anchors'], 'rollout anchors per path (L4 config.json)'),
        'updates_L4': (cue['n_steps'], 'updates, L4 and L4x networks (L4 config.json n_steps)'),
        'online_paths_L4': (cue['n_steps'] * cue['batch_size'], 'fresh paths seen by one online L4 network (updates x batch)'),
        'noise_std': (cue['noise_std'], 'hidden-state noise SD (L4 config.json)'),
        'dropout': (cue['dropout_p'], 'input dropout probability (L4 config.json)'),
        'init_state': (cue['hidden_init_sigma'], 'initial hidden state: uniform on [0, this] (L4 config.json)'),
        'clip': (cue['clip'], 'gradient norm clip per network (L4 config.json)'),
        'obs_dim': (rooms['layout']['obs_dim'], 'observation columns, translated rooms: the view (L4 config.json layout)'),
        'obs_dim_timed': (cue['layout']['obs_dim'], 'observation columns, timed worlds: view, cue, payoff (L4 config.json layout)'),
        'act_dim': (cue['layout']['act_dim'], 'action input columns: speed bit and heading (L4 config.json layout)'),
        'updates_default': (int(code(train, r"'--n-steps', type=int, default=([0-9_]+)\)").replace('_', '')),
                            'updates, trainer default (train.py --n-steps)'),
        'lr': (float(code(ens, r'^GLOBAL_LR = ([0-9e.\-]+)')), 'base learning rate (ensemble.GLOBAL_LR)'),
        'lr_bias_scale': (float(code(ens, r'^BIAS_LR_SCALE = ([0-9e.\-]+)')), 'bias learning-rate factor (ensemble.BIAS_LR_SCALE)'),
        'weight_decay': (float(code(ens, r'^WEIGHT_DECAY = ([0-9e.\-]+)')), 'bias weight decay (ensemble.WEIGHT_DECAY)'),
        'rms_alpha': (float(code(ens, r'^RMSPROP_ALPHA = ([0-9e.\-]+)')), 'RMSprop smoothing (ensemble.RMSPROP_ALPHA)'),
        'rms_eps': (float(code(ens, r'^RMSPROP_EPS = ([0-9e.\-]+)')), 'RMSprop epsilon (ensemble.RMSPROP_EPS)'),
        'ref_batch': (int(code(ens, r'^REFERENCE_BATCH_SIZE = (\d+)')), 'reference batch of the learning-rate rule (ensemble)'),
        'timescale': (timescale, 'neuralTimescale of pRNN_th (train.build_net)'),
        'recurrent_diag': (1 - 1 / timescale, 'added to the recurrent diagonal at initialisation: 1 - 1/neuralTimescale (Architectures.pRNN)'),
        'out_init_sd': (float(one(arch, r'self\.W_out\.normal_\(mean=0\.0, std=([0-9.]+)\)', 'Architectures.py')),
                        'readout weight SD at initialisation (Architectures.pRNN)'),
        'log_ckpts_L4': (load('L4')['entries']['rooms_translation']['training']['log_ckpts'], 'log-spaced checkpoints (L4.json training)'),
    }
    q['online_paths_L4_millions'] = (q['online_paths_L4'][0] / 1e6, 'the same, in millions')
    return q


def stores() -> dict:
    l4d = load('L4d')['protocol']['stores']
    sizes = [int(x.replace(',', '')) for x in re.findall(r'([0-9][0-9,]*) and ([0-9][0-9,]*) paths', l4d)[0]]
    first = int(one(l4d, r'fixed stores of ([0-9,]+),', 'L4d stores').replace(',', ''))
    fig2 = json.dumps(load('cohortA_fig2_amendment1'))
    legacy = int(one(fig2, r'compartment/translation, ([0-9,]+) paths\)', 'cohortA_fig2_amendment1').replace(',', ''))
    store_seed = int(one(l4d, r'store seed = network seed \+ (\d+)', 'L4d stores'))
    return {'store_small': (first, 'L4d fixed store, smallest (L4d.json)'),
            'store_mid': (sizes[0], 'L4d fixed store, middle'),
            'store_large': (sizes[1], 'L4d fixed store, largest'),
            'store_seed_offset': (store_seed, 'L4d store seed = network seed + this'),
            'store_legacy': (legacy, 'paths in the fold-paper store (cohortA_fig2_amendment1)'),
            'heldout_loss_paths': (int(code('project7_retention/training/train.py',
                                            r"'--heldout-paths', type=int, default=(\d+)")),
                                   'fresh held-out paths for the L4d held-out loss (train.py)')}


# ------------------------------------------------------------------ decoders and probes
def probes() -> dict:
    s2 = 'project5_symmetry/analysis/stage2_retention.py'
    s2t = (ROOT / s2).read_text()
    folds = {int(x) for x in re.findall(r'GroupKFold\(n_splits=(\d+)\)', s2t)}
    if len(folds) != 1:
        raise ValueError(f'GroupKFold folds {folds}')
    sr = 'project7_retention/analysis/side_retention.py'
    rl = 'project7_retention/analysis/retention_l4.py'
    rng = code(rl, r'^SCORE_RANGE = \((\d+), (\d+)\)')
    a4 = load('L4_amendment4')['amendment']['remedy']
    a8 = json.dumps(load('L4_amendment8'))
    half = load('L4')['protocol']['measures']['half_life']
    window = code(rl, r'^WINDOW = \(([0-9_]+), ([0-9_]+)\)')
    return {
        'folds': (folds.pop(), 'path-grouped cross-validation folds (stage2_retention GroupKFold)'),
        'logit_iter': (int(one(s2t, r'LogisticRegression\(max_iter=(\d+)\)', s2)), 'logistic regression iterations (stage2_retention)'),
        'mem_noise': (float(one(s2t, r'memoryless code: the current input x_t = \(o_t, m_t\) \+ N\(0, ([0-9.]+)\)', s2)),
                      'noise SD added to the current input in the memoryless code (stage2_retention)'),
        'path_code_dim': (int(one(s2t, r'memoryless \+ a random (\d+)-d vector per path', s2)), 'dimension of the path-identity code (stage2_retention)'),
        'min_bin': (int(code(sr, r'^MIN_SPLIT = (\d+)')), 'scored states a lag bin needs (side_retention.MIN_SPLIT)'),
        'bound_min': (float(code(sr, r'^BOUND_MIN = ([0-9.]+)')), 'eligible step: oracle bound at least this (side_retention.BOUND_MIN)'),
        'half_threshold': (float(one(half, r'rho falls below ([0-9.]+)\)', 'L4.json half_life')), 'half-life: first lag where rho falls below this (L4.json)'),
        'heldout_paths': (int(code(rl, r'^HELDOUT_PATHS = ([0-9_]+)').replace('_', '')), 'held-out paths per network (retention_l4.HELDOUT_PATHS, L4_amendment1)'),
        'heldout_max': (int(one(a4, r'or ([0-9,]+) \(10 times the original\)', 'L4_amendment4').replace(',', '')), 'held-out paths, ceiling of the remedy (L4_amendment4)'),
        'chunk': (int(one(a8, r'chunk index\); chunk (\d+); per-bin quota', 'L4_amendment8')), 'paths per chunk of the held-out stream (L4_amendment8)'),
        'quota': (int(one(a8, r'; per-bin quota ([0-9,]+);', 'L4_amendment8').replace(',', '')), 'states kept per lag bin (L4_amendment8)'),
        'score_lag_lo': (int(rng[0]), 'scorable lag bins lie within this lag ... (retention_l4.SCORE_RANGE)'),
        'score_lag_hi': (int(rng[1]), '... and this lag'),
        'score_bins_min': (int(code(rl, r'^SCORE_BINS_MIN = (\d+)')), 'bins a half-life needs (retention_l4.SCORE_BINS_MIN)'),
        'primary_lag_outcome': (int(one(load('L4')['protocol']['measures']['primary_outcome'], r'rho at lag exactly (\d+) steps', 'L4.json')),
                                'lag of the primary single-lag outcome drho (L4.json)'),
        'sei': (float(code(rl, r'^SEI = ([0-9.]+)')), 'smallest effect of interest in drho4; split threshold (retention_l4.SEI)'),
        'a4_lo': (int(window[0].replace('_', '')), 'A4 window: first update'),
        'a4_hi': (int(window[1].replace('_', '')), 'A4 window: last update'),
    }


def causal() -> dict:
    p = load('L_causal_rooms')['prediction']
    content_hash(load('L_causal_rooms'), 'prediction')
    d = p['definitions']
    seeds = one(p['networks'], r'seed_\{(\d+)\.\.(\d+)\}', 'L_causal_rooms networks')
    data = p['data']['heldout']
    return {
        'causal_networks': (int(seeds[1]) - int(seeds[0]) + 1, 'translated-room networks in the causal tests (L_causal_rooms.json)'),
        'causal_ckpt': (int(one(p['networks'], r'ckpt_(\d+)\.pt', 'L_causal_rooms networks')), 'checkpoint of the causal tests'),
        'causal_paths': (int(one(data, r'paths 0\.\.([0-9,]+) of', 'L_causal_rooms').replace(',', '')) + 1, 'held-out paths (L_causal_rooms.json)'),
        'causal_donors': (int(one(data, r'donor paths 0\.\.([0-9,]+);', 'L_causal_rooms').replace(',', '')) + 1, 'donor paths'),
        'causal_quota': (int(one(data, r'quota ([0-9,]+) anchors', 'L_causal_rooms').replace(',', '')), 'anchors per lag bin per set'),
        'causal_rand': (int(one(d['subspaces'], r'rand1, randk: (\d+) isotropic', 'L_causal_rooms')), 'random directions (draws) per control'),
        'causal_var': (int(one(d['subspaces'], r'reaching (\d+)% of their squared norm', 'L_causal_rooms')), 'sidek: percent of squared norm'),
        'causal_kmax': (int(one(d['subspaces'], r'at most (\d+);', 'L_causal_rooms')), 'sidek: largest k'),
        'causal_lag_hi': (int(one(p['primary']['outcome'], r'lag 1\.\.(\d+)', 'L_causal_rooms')), 'primary outcome pools lags 1 to this'),
        'causal_band': (float(one(p['primary']['rule'], r'inside \(-([0-9.]+), ', 'L_causal_rooms')), 'no-useful-effect band half-width'),
    }


# ------------------------------------------------------------------ registration record
REG = [('L4', 'entries'), *[(f'L4_amendment{i}', 'amendment') for i in range(1, 9)],
       ('L4x', 'prediction'), ('L4x_amendment1', 'amendment'), ('L5_combination', 'prediction'), ('L4d', 'entries'),
       ('L4d_amendment1', 'amendment'), ('cohortA_fig3', 'registration'), ('cohortA_fig3_amendment1', 'amendment'),
       ('cohortA_fig3_amendment2', 'amendment')]


WORD = dict(zip('0123456789', ('Zero', 'One', 'Two', 'Three', 'Four', 'Five', 'Six', 'Seven', 'Eight', 'Nine')))


def letters(name: str) -> str:
    """A macro-safe tag: digits spelled out, everything but letters removed (L4_amendment3 -> LFourAmThree)."""
    return re.sub(r'[^A-Za-z]', '', ''.join(WORD.get(c, c) for c in name))


def registrations():
    num, txt = {}, {}
    log = (PRED / 'AMENDMENT_LOG.md').read_text()
    # Each file's content_sha256 is reproduced under exactly one of the two serialisation rules (RULES):
    # L4x.json under 'indent1', every other file of the table under 'compact'.
    rules = {}
    for name, key in REG:
        doc = load(name)
        rules[name] = hash_rule(doc, key)
        h = content_hash(doc, key, rules[name])
        t = datetime.datetime.fromisoformat(doc['written_utc'])
        tag = letters(name.replace('amendment', 'Am').replace('cohortA_fig3', 'Cohort'))
        txt[f'when_{tag}'] = (f'{t.day} {MONTH[t.month]} {t:%H:%M}', f'{name}.json written_utc')
        txt[f'hash_{tag}'] = (h[:8], f'{name}.json content_sha256, first 8 hex (recomputed from {key}, rule {rules[name]})')
    num['reg_files'] = (len(REG), 'registration files in Table 1')
    num['reg_compact'] = (sum(r == 'compact' for r in rules.values()), 'of those, hash reproduced with compact separators')
    num['reg_indent'] = (sum(r == 'indent1' for r in rules.values()), 'of those, hash reproduced with a one-space indent (L4x)')
    if [n for n, r in rules.items() if r == 'indent1'] != ['L4x']:
        raise ValueError(f'indent rule files: {rules}')
    # Networks scored before each L4 amendment: the last column of the AMENDMENT_LOG table.
    rows = re.findall(r'^\| `(L4(?:_amendment\d)?)\.json` \|.*\| ([^|]+) \|$', log, re.M)
    if [r[0] for r in rows] != ['L4'] + [f'L4_amendment{i}' for i in range(1, 9)]:
        raise ValueError(f'AMENDMENT_LOG table rows {rows}')
    counts = [int(re.match(r'\s*(\d+)', c).group(1)) for _, c in rows]
    num['n_amendments'] = (len(rows) - 1, 'L4 amendments (AMENDMENT_LOG.md table)')
    num['scored_before_max'] = (max(counts), 'largest count of L4 networks scored before an amendment (AMENDMENT_LOG.md)')
    for (name, _), c in zip(rows, counts):
        num[f'scored_{name}'] = (c, f'L4 networks scored before {name}.json (AMENDMENT_LOG.md)')
    # The training-code change during L4 (AMENDMENT_LOG.md).
    m = one(log, r'\((\d+) networks, ([0-9,]+) updates; ([0-9,]+) values per\s+trace, maximum difference ([0-9.]+)\)', 'AMENDMENT_LOG', re.M | re.S)
    num['codechange_nets'] = (int(m[0]), 'CPU check of the training-code change: networks')
    num['codechange_updates'] = (int(m[1].replace(',', '')), 'CPU check: updates')
    num['codechange_maxdiff'] = (float(m[3]), 'CPU check: largest loss difference')
    return num, txt


# ------------------------------------------------------------------ statistics, cohort, compute
def statistics() -> dict:
    rl = 'project7_retention/analysis/retention_l4.py'
    p = load('L4')['protocol']
    a6 = load('L4_amendment6')['amendment']['value_claim']
    holm = one(a6, r'smaller p <= ([0-9.]+), larger p <= ([0-9.]+)', 'L4_amendment6')
    seeds = load('L4')['entries']['rooms_translation']['training']['seeds']
    return {
        'ci': (int(one(p['A1_value_test']['rise'], r'the (\d+)% Wald interval', 'L4.json A1')), 'interval level, percent (L4.json A1)'),
        'n_perm': (int(code(rl, r'^N_BOOT = N_PERM = ([0-9_]+)').replace('_', '')), 'permutations and bootstrap resamples (retention_l4)'),
        'min_positive': (int(code(rl, r'^MIN_POSITIVE = (\d+)')), 'seeds with a positive per-seed slope or tau (retention_l4)'),
        'n_seeds': (len(seeds), 'seeds per condition (L4.json)'),
        'holm_first': (float(holm[0]), 'Holm: smaller p at most (L4_amendment6)'),
        'holm_second': (float(holm[1]), 'Holm: larger p at most (L4_amendment6)'),
        'a4_ci': (int(one(p['A4_plateau']['model'], r'(\d+)% interval by cluster bootstrap', 'L4.json A4')), 'A4 interval level'),
        'a4_band': (math.log(float(one(p['A4_plateau']['verdict'], r'-ln\(([0-9.]+)\)', 'L4.json A4'))), 'A4 band half-width, ln units'),
        'a4_band_factor': (float(one(p['A4_plateau']['verdict'], r'-ln\(([0-9.]+)\)', 'L4.json A4')), 'A4 band: factor'),
    }


def cohort() -> dict:
    reg = load('cohortA_fig3')['registration']
    lo, hi = one(reg['cohort'], r'seeds (\d+)-(\d+)', 'cohortA_fig3 cohort')
    s = json.loads((INP / 'cohortA_checks_SUMMARY.json').read_text())
    g = s['groups']
    l4 = ('L4_v1', 'L4_v2', 'L4x')
    bad = sorted(k for k, v in g.items() if v['mismatches'])
    fig2 = one(json.dumps(load('cohortA_fig2_amendment1')), r'source = store \(.*?\), seeds (\d+)-(\d+)', 'cohortA_fig2_amendment1')
    return {
        'cohort_first': (int(lo), 'cohort A seeds: first (cohortA_fig3.json)'),
        'cohort_last': (int(hi), 'cohort A seeds: last'),
        'cohort_fig2_first': (int(fig2[0]), 'figure 2 store arm seeds: first (cohortA_fig2_amendment1.json)'),
        'cohort_fig2_last': (int(fig2[1]), 'figure 2 store arm seeds: last'),
        'cohort_l4_nets': (sum(g[k]['networks'] for k in l4), 'cohort networks checked, L4 and L4x groups L4_v1, L4_v2, L4x (SUMMARY.json)'),
        'cohort_l4_mismatch': (sum(g[k]['mismatches'] for k in l4), 'config mismatches in those groups'),
        'cohort_groups_with_mismatch': (len(bad), f'groups with a mismatch: {bad}'),
        'cohort_nets_all': (sum(v['networks'] for v in g.values()), 'cohort networks checked, all groups'),
        'cohort_mismatch_all': (sum(v['mismatches'] for v in g.values()), 'config mismatches, all groups'),
        'cohort_jobs': (s['queued_jobs'], 'queued cohort jobs'),
        'cohort_job_mismatch': (s['queued_job_mismatches'], 'queued jobs with a mismatch'),
    }


def cohort_amendment2() -> dict:
    a = load('cohortA_fig3_amendment2')['amendment']['changes']
    c = one(a['2_seed_rule'], r'use seeds (\d+)-(\d+), because seed (\d+) would duplicate', 'amendment2 seed rule')
    o = one(a['2_seed_rule'], r'every other L4 and L4x world uses seeds (\d+)-(\d+)', 'amendment2 seed rule')
    p = one(a['3_section_8'], r'uses seeds (\d+)-(\d+) only', 'amendment2 section 8')
    bar = one(a['3_section_8'], r'becomes (\d+) of (\d+), stricter than the original (\d+) of (\d+)', 'amendment2 section 8')
    desc = one(a['3_section_8'], r'taus of seed (\d+) \(timed worlds only\) and seed (\d+) \(contrast only\)', 'amendment2 section 8')
    worlds = one(a['2_seed_rule'], r'\((contrast_corrected_c[^)]*)\)', 'amendment2 worlds').split(', ')
    return {'contrast_seed_first': (int(c[0]), 'contrast family cohort seeds: first (cohortA_fig3_amendment2)'),
            'contrast_seed_last': (int(c[1]), 'contrast family cohort seeds: last'),
            'pilot_seed': (int(c[2]), 'seed of the L4 contrast pilot, excluded from the contrast family'),
            'contrast_worlds': (len(worlds), 'contrast-family worlds under the seed rule'),
            'other_seed_first': (int(o[0]), 'other L4 and L4x worlds: first cohort seed'),
            'other_seed_last': (int(o[1]), 'other L4 and L4x worlds: last cohort seed'),
            'pooled_seed_first': (int(p[0]), 'pooled split order (section 8): first seed'),
            'pooled_seed_last': (int(p[1]), 'pooled split order (section 8): last seed'),
            'pooled_bar_k': (int(bar[0]), 'section 8 bar in the cohort: seeds with tau > 0'),
            'pooled_bar_n': (int(bar[1]), 'section 8 bar in the cohort: of seeds'),
            'pooled_orig_k': (int(bar[2]), 'section 8 bar, original: seeds with tau > 0'),
            'pooled_orig_n': (int(bar[3]), 'section 8 bar, original: of seeds'),
            'desc_seed_timed': (int(desc[0]), 'seed reported descriptively, timed worlds only'),
            'desc_seed_contrast': (int(desc[1]), 'seed reported descriptively, contrast worlds only')}


def deviations() -> dict:
    """Corrections and changes made after the original-seed scoring, from the verbatim excerpt of
    AMENDMENT_LOG.md and EXPERIMENT_LEDGER.md section 38 (methods_inputs/deviations_excerpt.txt)."""
    t = (INP / 'deviations_excerpt.txt').read_text()
    w = 'deviations_excerpt'
    a1 = one(t, r'effect (-?[0-9.]+) \(95% CI (-?[0-9.]+) to (-?[0-9.]+)\), (\d+) of (\d+) per-seed\s+slopes positive, '
                r'one-sided p ([0-9.]+), n = (\d+) rows', w, re.S)
    fail = one(t, r'the (\d+) staged score jobs failed', w)
    res = one(t, r'\((\d+) score files, (\d+) per world, each from its own runs; (\d+) failed;', w)
    cens = re.findall(r'n = (\d+), (\d+) censored \((\d+)%\), inconclusive', t)
    if len(cens) != 2 or len({c for c in cens}) != 1:
        raise ValueError(f'A4 rows {cens}')
    unt = one(t, r'untestable when fewer than\s+(\d+) of (\d+) networks split', w, re.S)
    jobs = one(t, r'with `--jobs (\d+)` in place of `--jobs (\d+)`', w)
    return {'a1_effect': (float(a1[0]), 'A1 payoff rerun after the column fix: effect'),
            'a1_lo': (float(a1[1]), 'A1 rerun: 95% CI low'),
            'a1_hi': (float(a1[2]), 'A1 rerun: 95% CI high'),
            'a1_pos': (int(a1[3]), 'A1 rerun: seeds with a positive slope'),
            'a1_seeds': (int(a1[4]), 'A1 rerun: seeds'),
            'a1_p': (float(a1[5]), 'A1 rerun: one-sided p'),
            'a1_n': (int(a1[6]), 'A1 rerun: rows (worlds x seeds)'),
            'tag_failed': (int(fail), 'score jobs of the staged world that failed in the record'),
            'tag_files': (int(res[0]), 'pair rescore: score files'),
            'tag_per_world': (int(res[1]), 'pair rescore: score files per world'),
            'tag_rescore_failed': (int(res[2]), 'pair rescore: failed jobs'),
            'tag_a4_n': (int(cens[0][0]), 'pair rescore: A4 rows, values per world'),
            'tag_a4_censored_pct': (int(cens[0][2]), 'pair rescore: A4 rows, percent censored'),
            'untestable_k': (int(unt[0]), 'untestable row: fewer than this many networks split ...'),
            'untestable_n': (int(unt[1]), '... of this many, in the strongest condition'),
            'jobs_new': (int(jobs[0]), 'cohort scoring: concurrent jobs used'),
            'jobs_registered': (int(jobs[1]), 'cohort scoring: concurrent jobs registered')}


def init_check() -> dict:
    """j3_comp starting weights: methods_inputs/init_check_output.txt (cpu-angad init_check_20261121, 21 November
    2026), one line per code tree and seed comparing the trainer's ckpt_0 with the earlier work's reference ckpt_0."""
    t = (INP / 'init_check_output.txt').read_text()
    rows = re.findall(r'^(\w+) seed (\d+): core max \|diff\| ([0-9.e\-]+) over (\d+) tensors \(unmatched keys \[\]\); '
                      r'readout max \|diff\| ([0-9.e\-]+); seed-init \(negative control\) max \|diff\| ([0-9.e\-]+)$', t, re.M)
    lines = [x for x in t.splitlines() if ' seed ' in x and 'core max' in x]
    if len(rows) != len(lines):
        raise ValueError('an init-check line does not parse')
    missing = sorted({int(x) for x in re.findall(r'^seed (\d+): no reference ckpt_0', t, re.M)})
    seeds = sorted({int(r[1]) for r in rows})
    neg = [float(r[5]) for r in rows]
    return {'init_cases': (len(rows), 'j3_comp init check: tree-seed cases'),
            'init_trees': (len({r[0] for r in rows}), 'j3_comp init check: code trees'),
            'init_seed_first': (seeds[0], 'j3_comp init check: first seed'),
            'init_seed_last': (seeds[-1], 'j3_comp init check: last seed'),
            'init_tensors': (int(rows[0][3]) if len({r[3] for r in rows}) == 1 else float('nan'), 'core tensors compared per case'),
            'init_core_max': (max(float(r[2]) for r in rows), 'largest core max |diff| over cases'),
            'init_readout_max': (max(float(r[4]) for r in rows), 'largest readout max |diff| over cases'),
            'init_neg_min': (min(neg), 'negative control (seed init): smallest max |diff|'),
            'init_neg_max': (max(neg), 'negative control (seed init): largest max |diff|'),
            'init_missing_first': (missing[0], 'first seed without a reference ckpt_0'),
            'init_missing_last': (missing[-1], 'last seed without a reference ckpt_0')}


def compute() -> dict:
    cmd = load('cohortA_fig3')['registration']['commands']['where']
    gr = (P7 / 'analysis' / 'guarded_run.sh').read_text()
    return {
        'cpu_threads': (int(one(cmd, r'every process at (\d+) threads', 'cohortA_fig3 commands')), 'threads per analysis process (cohortA_fig3)'),
        'cpu_nice': (int(one(cmd, r'and nice (\d+)', 'cohortA_fig3 commands')), 'nice level (cohortA_fig3)'),
        'cpu_mem_mb': (int(one(gr, r'^MEM=\$\{GUARD_MEM:-(\d+)M\}', 'guarded_run.sh')), 'memory cap per guarded job, MB (guarded_run.sh)'),
    }


SCI = ('lr', 'weight_decay', 'rms_eps')


def scientific(rows: dict) -> dict:
    """Mantissa and power of ten, for m x 10^e in the text."""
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


# ------------------------------------------------------------------ GPU hours
GPU_TABLE = INP / 'gpu_hours_ensembles.csv'
# Run folders of each main figure: those in the brief's six-figure list (docs/brief_full_paper_20261120.md, priority
# update of 20 November) that its cohort registration (predictions/cohortA_fig<N>.json) also names. Figure 2's
# original networks are the earlier work's eight translated-room networks, trained elsewhere; they have no log on
# the mirrors. runs/L4_pilot is excluded (seed 25, not an L4 seed; cohortA_fig3.json).
FIGURE_RUNS = {1: ('Y1', 'Y2'), 2: (), 3: ('L4', 'L4x', 'L4d', 'M1', 'M3'), 4: ('Y3', 'S2', 'Y3b2'),
               5: ('G1', 'G3', 'G4'), 6: ('A1', 'A2')}
# Cohort-A networks that the trainer placed in an original folder (EXPERIMENT_LEDGER.md section 38, defect note:
# "20 cohort-A Y3b2 networks (seeds 25-29) sit in the original folder gpu_mirror_61781421/runs/Y3b2/Y3b/").
# An ensemble in such a folder whose seeds all lie in the range is counted as cohort A.
COHORT_IN_ORIGINAL_FOLDER = {'Y3b2': range(25, 30)}
GPU_FIELDS = ('kind', 'ensemble', 'set', 'run_folder', 'figure', 'mirrors', 'n_networks', 'n_steps',
              'ms_per_ensemble_step', 'gpu_hours', 'hours_logged', 'worlds', 'seeds', 'detail')


def gpu_extract(root: Path, out: Path):
    """Run on cpu-angad: one row per ensemble (kind 'ensemble') and one per log that cannot be counted (kind 'unread').

    Reads root/gpu_mirror_*/runs/**/training_log.json one file at a time (peak memory: one log, under 2 MB). The
    trainer writes 'hours' and 'ms_per_ensemble_step' once, when a run finishes, with the same value for every
    network of the ensemble (train.py: tot_s / n_steps); a log without them belongs to a run that did not finish.
    Networks are grouped into an ensemble by mirror, run folder and the exact value of ms_per_ensemble_step; the
    same member set found on two mirrors is counted once. GPU hours of an ensemble = ms_per_ensemble_step x n_steps.
    """
    import glob
    groups, unread = {}, []
    for f in sorted(glob.glob(str(root / 'gpu_mirror_*' / 'runs' / '**' / 'training_log.json'), recursive=True)):
        rel = Path(f).relative_to(root)
        parts = rel.parts                      # gpu_mirror_X / runs / [cohortA / group /] experiment / config / seed / log
        try:
            d = json.load(open(f))
        except Exception as e:                  # noqa: BLE001  (the reason is recorded)
            unread.append((str(rel), f'not readable JSON: {type(e).__name__}'))
            continue
        if 'ms_per_ensemble_step' not in d or 'hours' not in d:
            last = d.get('steps', [None])[-1] if d.get('steps') else None
            unread.append((str(rel), f'no ms_per_ensemble_step or hours (run not finished; last logged step {last})'))
            continue
        m = d.get('meta', {})
        cohort = parts[2] == 'cohortA'
        folder = parts[4] if cohort else parts[2]
        key = (parts[0], '/'.join(parts[2:5] if cohort else parts[2:3]), repr(float(d['ms_per_ensemble_step'])))
        g = groups.setdefault(key, dict(set='cohortA' if cohort else 'original', run_folder=folder, mirror=parts[0],
                                        ms=float(d['ms_per_ensemble_step']), hours=set(), n_steps=set(), members=set(),
                                        worlds=set(), seeds=set()))
        g['hours'].add(round(float(d['hours']), 9))
        g['n_steps'].add(int(m.get('n_steps', d['steps'][-1])))
        g['members'].add((m.get('config_hash', parts[-3]), str(m.get('seed', parts[-2]))))
        g['worlds'].add(str(m.get('world')))
        g['seeds'].add(str(m.get('seed')))
    rows, seen = [], {}
    for (mirror, path, _), g in sorted(groups.items()):
        sig = (tuple(sorted(g['members'])), repr(g['ms']))
        if sig in seen:                         # the same ensemble mirrored twice
            seen[sig]['mirrors'] += ';' + mirror
            continue
        if len(g['n_steps']) != 1 or len(g['hours']) != 1:
            raise ValueError(f'{mirror}/{path}: networks of one ensemble disagree on n_steps or hours')
        n = g['n_steps'].pop()
        fig = [k for k, v in FIGURE_RUNS.items() if g['run_folder'] in v]
        moved = COHORT_IN_ORIGINAL_FOLDER.get(g['run_folder'])
        if g['set'] == 'original' and moved is not None and all(int(x) in moved for x in g['seeds']):
            g['set'] = 'cohortA'
        if g['run_folder'] == 'L4_pilot':
            fig = []
        row = dict(kind='ensemble', ensemble=hashlib.sha256(repr(sig).encode()).hexdigest()[:12], set=g['set'],
                   run_folder=g['run_folder'], figure=fig[0] if fig else '', mirrors=mirror,
                   n_networks=len(g['members']), n_steps=n, ms_per_ensemble_step=g['ms'],
                   gpu_hours=g['ms'] * n / 3.6e6, hours_logged=g['hours'].pop(),
                   worlds=';'.join(sorted(g['worlds'])), seeds=';'.join(sorted(g['seeds'], key=int)), detail=path)
        seen[sig] = row
        rows.append(row)
    rows += [dict(kind='unread', detail=f'{r}: {why}') for r, why in unread]
    with open(out, 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=GPU_FIELDS)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, '') for k in GPU_FIELDS})
    ens = [r for r in rows if r['kind'] == 'ensemble']
    for r in ens:
        print(f"{r['ensemble']} {r['set']:8s} fig {str(r['figure']):1s} {r['run_folder']:10s} {r['n_networks']:3d} nets "
              f"{r['n_steps']:7d} steps {r['gpu_hours']:7.2f} h  {r['mirrors']}/{r['detail']}")
    for r, why in unread:
        print('UNREAD', r, '|', why)
    print(f'{len(ens)} ensembles, {len(unread)} unread logs -> {out}')


def gpu_hours() -> dict:
    """Totals from the copied per-ensemble table (methods_inputs/gpu_hours_ensembles.csv, sha256 in MANIFEST.json)."""
    rows = list(csv.DictReader(open(GPU_TABLE)))
    ens = [r for r in rows if r['kind'] == 'ensemble']
    for r in ens:                               # the table's hours equal the trainer's logged hours
        if abs(float(r['gpu_hours']) - float(r['hours_logged'])) > 1e-6:
            raise ValueError(f"ensemble {r['ensemble']}: ms x steps differs from logged hours")
    orig = [r for r in ens if r['set'] == 'original' and r['figure']]
    coh = [r for r in ens if r['set'] == 'cohortA']
    q = {'gpu_h_original': (sum(float(r['gpu_hours']) for r in orig), 'GPU hours, original-seed main-figure ensembles'),
         'gpu_n_original': (len(orig), 'ensembles counted, original-seed main figures'),
         'gpu_nets_original': (sum(int(r['n_networks']) for r in orig), 'networks in those ensembles'),
         'gpu_h_cohort': (sum(float(r['gpu_hours']) for r in coh), 'GPU hours, cohort A ensembles finished so far'),
         'gpu_n_cohort': (len(coh), 'cohort A ensembles finished so far'),
         'gpu_unread': (sum(r['kind'] == 'unread' for r in rows), 'logs not counted (not finished or unreadable)')}
    for fig in FIGURE_RUNS:
        sub = [r for r in orig if r['figure'] == str(fig)]
        q[f'gpu_h_fig{fig}'] = (sum(float(r['gpu_hours']) for r in sub), f'GPU hours, figure {fig}, original seeds')
        q[f'gpu_n_fig{fig}'] = (len(sub), f'ensembles, figure {fig}, original seeds')
    return q


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', nargs='?', default='numbers', choices=['numbers', 'gpu-extract'])
    ap.add_argument('--root', default='~/symm/results/project7')
    ap.add_argument('--out', default=str(GPU_TABLE))
    a = ap.parse_args()
    if a.mode == 'gpu-extract':
        gpu_extract(Path(a.root).expanduser(), Path(a.out).expanduser())
        return
    reg_num, reg_txt = registrations()
    num = {**network(), **stores(), **probes(), **causal(), **reg_num, **statistics(), **cohort(), **cohort_amendment2(),
           **deviations(), **init_check(), **compute(), **gpu_hours()}
    num.update(scientific(num))
    for k, (v, _) in num.items():
        if not isinstance(v, (int, float)) or (isinstance(v, float) and not math.isfinite(v)):
            raise ValueError(f'{k}: {v!r}')
    with open(OUT_CSV, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['quantity', 'value', 'description'])
        for k, (v, d) in num.items():
            w.writerow([k, v, d])
    OUT_TXT.write_text(json.dumps({k: {'text': v, 'description': d} for k, (v, d) in reg_txt.items()}, indent=1) + '\n')
    for k, (v, d) in {**num, **reg_txt}.items():
        print(f'{k:26s} {v!r:>22}  {d}')
    print(f'{len(num)} numbers -> {OUT_CSV.relative_to(ROOT)}; {len(reg_txt)} texts -> {OUT_TXT.relative_to(ROOT)}')


if __name__ == '__main__':
    main()
