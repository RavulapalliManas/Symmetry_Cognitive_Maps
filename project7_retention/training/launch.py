#!/usr/bin/env python3
"""Plan the ensembles of an experiment on one GPU, and run them only when asked.

    python -m project7_retention.training.launch --experiment L4 --predictions <file>          # plan only
    python -m project7_retention.training.launch --experiment L4 --predictions <file> --run    # launch

Training settings per entry. An entry's `training` block (seeds, init, k, hidden, n_steps,
log_ckpts, source; store_paths and store_seed for source 'fixed') sets its networks; an entry
without the block takes DEFAULT and --seeds (the behaviour before the block existed). An explicit
--seeds replaces the block's seeds. The experiment arm (EXPERIMENTS) then overrides k or hidden.
A block's hd_sigma_schedule is read by train.py itself, per network.

Ensembles. Networks are grouped by (gate, bridge.graph_key, settings): one ensemble holds one
graph, one init and one schedule length. Each group is cut into ensembles of at most S networks
of near-equal size, worlds kept together. Order: ungated ensembles first, largest first (so the
first ensemble measures the throughput of the largest packing), then the gated ones.
Gate: tags starting with CONTRAST (the contrast sweep) run last and only when <runs>/<experiment>/
CONTRAST_GO exists (the owner's A7 pilot decision; this program never writes it). When every
ungated ensemble is done and CONTRAST_GO is absent, the launcher writes WAITING_CONTRAST and
stops; the same command, rerun after CONTRAST_GO appears, skips the finished ensembles
(logs/ensemble_<id>.done) and runs the gated ones.

--run runs one train.py process at a time; with --pair-small, ensembles of at most SMALL networks
run two at a time, and only next to each other (never next to a larger ensemble). Each ensemble
resumes from its state file (--state-every), so the same command continues after an interruption.
A process that exits non-zero gets logs/ensemble_<id>.failed and the run ends with FAILED instead of
DONE. A running ensemble is never stopped by the launcher.
Code record: <runs>/<experiment>/code_sha256.txt (CODE files and the prediction file); a rerun
with different code refuses to start. An accepted code change continues under a new record,
--code-record <name> (for example code_sha256_v2.txt), which needs <runs>/<experiment>/CODE_CHANGE.txt
(old and new hashes, reason, evidence); the earlier records stay as they are.
Budget guard, checked before every start, per stage: the ungated ensembles against --budget-hours,
the gated ensembles against their own cap, the first number (hours) in CONTRAST_GO; a CONTRAST_GO
without a number starts nothing. A stage's predicted total = the GPU hours used by that stage so far
(GPU_HOURS, or GPU_HOURS_CONTRAST for the gated stage: the launcher's wall time in that stage,
summed over its invocations) + the remaining updates of every unfinished ensemble of the stage x its
time per update. An ensemble that has run at least GUARD_FROM updates
uses its own measured time (train.py's cumulative ms/step, compile excluded); the others use the
step time affine in S measured on the RTX 4090 (S = 16: 23.745 ms, S = 32: 39.955 ms) times the
mean measured/affine ratio of the ensembles measured while running alone (1 before any), times
--pair-factor for an ensemble that will run paired; plus one compile per ensemble not yet started
(the mean 'first step (incl. compile)' time measured so far, COMPILE_S before any: 422 and 454 s for
S = 5 with CUDA graphs on the RTX 4090, 19 November 2026); a paired ensemble's time counts half (two
run at once). If the prediction exceeds the budget the launcher starts nothing more, writes
PAUSED_BUDGET, lets the running ensembles finish and stops. THROUGHPUT holds the latest prediction.

Experiments (spec Part 8):
  L4  k = 5, 500 units, 320,000 updates, 40 log-spaced checkpoints
  L8  the L4 networks at k = 1, 2, 4, 8
  L6  the L4 networks at 250 and 1,000 units (500 is L4). The report networks of L6 need a
      readout target (train.py --report-labels); they are not planned here.
Defaults are the packing measured best on the RTX 4090 (19 November 2026): ensembles of at most
32 networks, one process, CUDA graphs (--compile reduce-overhead), page-locked copies (--pin):
800.9 network-updates per second. Nothing here starts on import or without --run.
Output: <runs>/<experiment>/ (train.py layout), one log per ensemble in <runs>/<experiment>/logs/.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import subprocess
import sys
import time
from pathlib import Path

from project7_retention.training import bridge

EXPERIMENTS = {
    'L4': [{}],
    'L8': [dict(k=k) for k in (1, 2, 4, 8)],
    'L6': [dict(hidden=h) for h in (250, 1000)],
    # L4d (predictions/L4d.json protocol): stores of 1,000, 10,000 and 100,000 paths, one per network
    # (store seed = network seed + 1000), folded (report weight 0) and forced (1); plus online forced.
    # The online folded arm is the L4 network itself, not retrained.
    'L4d': [dict(source='fixed', store_paths=n, store_seed_offset=1000, report_weight=w)
            for n in (1_000, 10_000, 100_000) for w in (0.0, 1.0)] + [dict(report_weight=1.0)],
    # link 2 of the causal chain (predictions/L_mechanism.json): full BPTT, truncation at W = 4 and 16,
    # replay of every cue-holding path, compressed and sham (lagged worlds only).
    'LM': [{}, dict(tbptt=4), dict(tbptt=16), dict(replay_compress=1.0), dict(replay_sham=1.0)],
    # L6 and L8 split across two instances each (owner, 20 November 2026); the same ensembles and ids.
    'L6_250': [dict(hidden=250)], 'L6_1000': [dict(hidden=1000)],
    'L8_k12': [dict(k=1), dict(k=2)], 'L8_k48': [dict(k=4), dict(k=8)],
    # Full-paper brief (20 November 2026), 80,000 updates (the prediction files' training blocks).
    # M1: backpropagation window 0.25x .. 4x the original 200-step window (full BPTT over the path);
    # 2x and 4x on 400- and 800-step paths with batch and anchors scaled (1,600 steps, 256 anchors per
    # update), plus the 400- and 800-step paths at the original window (path-length control).
    'M1': [dict(tbptt=50), dict(tbptt=100), {}, dict(path_len=400, paths_per_update=4, anchors=64),
           dict(path_len=800, paths_per_update=2, anchors=128),
           dict(path_len=400, paths_per_update=4, anchors=64, tbptt=200),
           dict(path_len=800, paths_per_update=2, anchors=128, tbptt=200)],
    # M3: auxiliary loss on the pending payoff (bridge.payoff_labels) at weights 0, 0.01, 0.1, 1, one ensemble.
    'M3': [dict(report_weights=(0.0, 0.01, 0.1, 1.0))],
    # M7: report-trained (weight 1, the L4d labels) against prediction-only (0) at 250, 500, 1,000 units.
    'M7': [dict(hidden=h, report_weights=(0.0, 1.0)) for h in (250, 500, 1000)],
    # Part 1 (symmetry) workstream: one arm each; the settings come from the entries' training blocks.
    **{f'Y{i}': [{}] for i in (1, 2, 4, 5, 6, 7)},
    # Part 5 (twins) workstream: one arm each; settings and rodent arms from the training blocks.
    **{f'A{i}': [{}] for i in (1, 2, 3, 4, 5)},
    # Part 2 (geometry), the senses workstream (Y3, S2, M6) and Part 4 (N2): one arm each.
    **{f'G{i}': [{}] for i in range(1, 7)}, 'Y3': [{}], 'S2': [{}], 'M6': [{}], 'N2': [{}],
    'N1': [{}], 'N3a': [{}], 'N3b': [{}], 'Y3b': [{}], 'Y5b': [{}], 'N2b': [{}], 'N2c': [{}], 'N1b': [{}],
    'N3a_erratum_1': [{}], 'L4x': [{}],
    'L4_gru': [dict(cell='layernorm_gru')],   # architecture control B: L4.json core tags, the GRU cell   # L4x is trained by L4's code_v2 tree as experiment L4 (exact L4 settings)     # the 5 N3a cue-lag rows at 80,000 updates; N3a itself is queued without them                   # scenes workstream (natural walls)
}
GATED_EXPERIMENTS = ('L4', 'L6', 'L8', 'L6_250', 'L6_1000', 'L8_k12', 'L8_k48')         # the L4 networks: contrast ensembles wait for CONTRAST_GO
K_FACTOR = {1: 0.611, 2: 0.708, 4: 0.903, 5: 1.0, 8: 1.292}   # step time / k = 5 (bench, estimates.json)
HIDDEN_FACTOR = {250: 1.0, 500: 1.0, 1000: 3.95}              # bench: 1,000 units 3.95 x; 250 assumed 1.0
DEFAULT = dict(k=5, hidden=500, n_steps=320_000, log_ckpts=40, init='seed', source='online')
STORE_KEYS = ('store_paths', 'store_seed', 'store_seed_offset')
DEFAULT_SEEDS = '0-4'
CONTRAST = 'contrast_corrected_c'
STATE_EVERY = 5_000
STEP_MS = {16: 23.745, 32: 39.955}             # bench (phase1_bridge_20261119/estimates.json)
GUARD_FROM = 2_000
SMALL = 5                                      # --pair-small: ensembles of at most this many networks
COMPILE_S = 450.0                              # compile time of an ensemble before one is measured
CODE = ('project7_retention/training/train.py', 'project7_retention/training/sampler.py',
        'project7_retention/training/bridge.py', 'project7_retention/training/launch.py',
        'project7_retention/pomdp/layouts.py', 'project7_retention/pomdp/lagged.py',
        'project7_retention/pomdp/matched.py', 'project7_retention/pomdp/model.py',
        'project7_retention/pomdp/channels.py', 'project7_retention/policies.py',
        'project7_retention/pomdp/symmetry_worlds.py', 'project7_retention/rodent.py',
        'project7_retention/pomdp/twin_worlds.py', 'project7_retention/training/cells.py',
        'project5_symmetry/experiments/run_round3_train.py', 'project5_symmetry/experiments/run_ensemble_sweep.py',
        'project5_symmetry/experiments/run_multi.py', 'project5_symmetry/training/ensemble.py',
        'utils/Architectures.py', 'utils/thetaRNN.py')


def parse_seeds(text):
    lo, _, hi = text.partition('-')
    return list(range(int(lo), int(hi or lo) + 1))


BLOCK_KEYS = {*('k', 'hidden', 'n_steps', 'log_ckpts', 'init', 'source', 'seeds'), 'store_paths', 'store_seed',
              'store_seed_offset', 'hd_sigma_schedule', 'policy'}


def settings(block, arm):
    """The training settings of one entry under one experiment arm. A training-block key the trainer
    does not honour raises: an entry must never train silently without the setting it asks for."""
    block = block or {}
    unknown = sorted(set(block) - BLOCK_KEYS)
    if unknown:
        raise ValueError(f'training block keys the trainer does not support: {unknown}')
    if not isinstance(block.get('policy', 'random_walk'), str):
        raise ValueError(f'policy {block["policy"]!r}: only a policy name (rodent.policy_paths) is supported')
    sp = DEFAULT | {k: block[k] for k in (*DEFAULT, *STORE_KEYS) if k in block} | arm
    if sp['source'] == 'fixed' and ('store_paths' not in sp or ('store_seed' in sp) == ('store_seed_offset' in sp)):
        raise ValueError('source fixed needs store_paths and one of store_seed, store_seed_offset')
    return sp


def plan(predictions, experiment, seeds=None, S=32, tags=None):
    """Ensembles (dicts: settings, obs, act, nets, spec, gated, id) in launch order. seeds: None
    takes each entry's block seeds (DEFAULT_SEEDS without a block)."""
    entries = list(json.load(open(predictions))['entries'])
    tags = entries if tags is None else list(tags)
    unknown = sorted(set(tags) - set(entries))
    if unknown:
        raise KeyError(f'not in {predictions}: {unknown}')
    worlds = bridge.worlds_from_predictions(predictions, tags)
    blocks = bridge.training_blocks(predictions, tags)
    groups = {}
    for arm in EXPERIMENTS[experiment]:
        for t in tags:
            sp = settings(blocks[t], arm)
            if (sp.get('replay_compress') or sp.get('replay_sham')) and bridge.timer_of(worlds[t]) is None:
                print(f'  {t}: arm {arm} not applicable (no cue timer): skipped')
                continue
            ss = seeds if seeds is not None else (blocks[t] or {}).get('seeds', parse_seeds(DEFAULT_SEEDS))
            key = (experiment in GATED_EXPERIMENTS and t.startswith(CONTRAST), bridge.graph_key(bridge.layout(worlds[t])), tuple(sorted(sp.items())))
            ws = sp.get('report_weights') or (None,)
            groups.setdefault(key, []).extend((t, int(s), w) for w in ws for s in ss)
    jobs = []
    for (gated, gkey, sp), nets in groups.items():
        n = math.ceil(len(nets) / S)
        size = math.ceil(len(nets) / n)
        for i in range(n):
            part = nets[i * size:(i + 1) * size]
            spec = [f'{t}:{s}-{s}' + ('' if w is None else f'@{w}') for t, s, w in part]
            jobs.append(dict(dict(sp), obs=gkey[0], act=gkey[1], nets=[(t, s) for t, s, _ in part], spec=spec, gated=gated,
                             id=hashlib.sha256(json.dumps([spec, sp]).encode()).hexdigest()[:12]))
    return sorted(jobs, key=lambda j: (j['gated'], -len(j['nets'])))


def job_policies(predictions, jobs) -> dict:
    """tag -> policy name of every network in `jobs` (the training block's policy, else random_walk)."""
    tags = sorted({t for j in jobs for t, _ in j['nets']})
    blocks = bridge.training_blocks(predictions, tags)
    return {t: (blocks[t] or {}).get('policy', 'random_walk') for t in tags}


def check_policy_hash(predictions, jobs, expected):
    """Refuse to start a job set with a non-random-walk policy unless this copy of rodent.py has the sha256
    the job file names (parent rule, 20 Nov 2026). Returns the hash checked, or None for random-walk jobs."""
    rodent = sorted({p for p in job_policies(predictions, jobs).values() if p != 'random_walk'})
    if not rodent:
        return None
    have = bridge.file_sha256(bridge.RODENT_FILE)
    if expected is None:
        raise SystemExit(f'REFUSED: policies {rodent} need --policy-sha256 (the {bridge.RODENT_FILE} sha256 the '
                         f'job was planned with); this copy has {have}')
    if have != expected:
        raise SystemExit(f'REFUSED: {bridge.RODENT_FILE} sha256 {have} != {expected} named in the job; '
                         f'policies {rodent} would train with another kernel')
    return have


def command(job, a):
    cmd = [sys.executable, '-m', 'project7_retention.training.train', '--nets', *job['spec'],
           '--predictions', a.predictions, '--out', str(Path(a.runs) / a.experiment), '--device', 'cuda',
           '--compile', a.compile, '--k', str(job['k']), '--hidden', str(job['hidden']), '--init', job['init'],
           '--source', job['source'], '--n-steps', str(job['n_steps']), '--log-ckpts', str(job['log_ckpts']),
           '--state-every', str(STATE_EVERY), '--resume', '--workers', str(a.workers), '--pin']
    if job['source'] == 'fixed':
        cmd += ['--store-paths', str(job['store_paths'])]
        cmd += (['--store-seed', str(job['store_seed'])] if 'store_seed' in job
                else ['--store-seed-offset', str(job['store_seed_offset'])])
    if job.get('report_weights') and any(job['report_weights']) and not getattr(a, 'report_labels', None):
        raise ValueError(f'ensemble {job["id"]}: report weights {job["report_weights"]} need --report-labels')
    if job.get('report_weights') and any(job['report_weights']):
        cmd += ['--report-labels', a.report_labels]
    for key, flag in (('path_len', '--path-len'), ('paths_per_update', '--paths-per-update'),
                      ('batch_size', '--batch-size'), ('anchors', '--anchors')):
        if key in job:
            cmd += [flag, str(job[key])]
    if job.get('report_weight'):
        if not getattr(a, 'report_labels', None):
            raise ValueError(f'ensemble {job["id"]}: report weight {job["report_weight"]} needs --report-labels')
        cmd += ['--report-weight', str(job['report_weight']), '--report-labels', a.report_labels]
    if job.get('cell'):
        cmd += ['--cell', job['cell']]
    if job.get('tbptt'):
        cmd += ['--tbptt', str(job['tbptt'])]
    if job.get('replay_compress'):
        cmd += ['--replay-compress', str(job['replay_compress'])]
    if job.get('replay_sham'):
        cmd += ['--replay-sham', str(job['replay_sham'])]
    return cmd


def step_ms_at(S):
    """Step time (ms) affine in S through the two bench points."""
    (s1, t1), (s2, t2) = sorted(STEP_MS.items())
    return t1 + (t2 - t1) * (S - s1) / (s2 - s1)


def segment(log_text):
    """(start step, rows) of the last train.py process in a log: rows are (updates done by that
    process, its cumulative ms per update, compile included) from 'step N/M ... X ms/step' lines."""
    seg = log_text[max(log_text.rfind('ensemble S='), 0):]
    m = re.search(r'resumed from .* at step (\d+)', seg)
    s0 = int(m.group(1)) if m else 0
    return s0, [(int(a) - s0, float(b)) for a, b in re.findall(r'step\s+(\d+)/\d+ .*? ([\d.]+) ms/step', seg)]


def progress(log_text):
    """The last logged update of the log's last process (0 before any)."""
    s0, rows = segment(log_text)
    return s0 + rows[-1][0] if rows else s0


def compile_s(log_text):
    """Seconds to the first update of the log's last process (compile included), or None."""
    m = re.findall(r'first step \(incl\. compile\) (\d+)s', log_text)
    return float(m[-1]) if m else None


def measured_ms(log_text, lo=GUARD_FROM):
    """ms per update between the first logged row at >= lo updates of the last process and its last
    row (compile cancels in the difference); None until both exist."""
    _, rows = segment(log_text)
    a = next(((n, ms) for n, ms in rows if n >= lo), None)
    if a is None or rows[-1][0] <= a[0]:
        return None
    b = rows[-1]
    return (b[0] * b[1] - a[0] * a[1]) / (b[0] - a[0])


def model_ms(job):
    """Step time (ms) of an ensemble before it is measured: affine in S, times the bench factors of
    its horizon k (K_FACTOR) and hidden size (HIDDEN_FACTOR), times path_len / 200 (serial in time). A
    measured step time replaces it in predict() once the ensemble has run GUARD_FROM updates."""
    return (step_ms_at(len(job['nets'])) * K_FACTOR.get(job.get('k', 5), 1.0)
            * HIDDEN_FACTOR.get(job.get('hidden', 500), 1.0)
            * job.get('path_len', 200) / 200)      # the time loop is serial in the path length (review fix)


def predict(jobs, state, used_h, pair_small=False, pair_factor=1.0):
    """Predicted total GPU hours (module docstring). state: id -> dict(ms, step, done, alone, and
    optionally started, compile)."""
    comp = [st['compile'] for st in state.values() if st.get('compile') is not None]
    comp = sum(comp) / len(comp) if comp else COMPILE_S
    ratios = [state[j['id']]['ms'] / model_ms(j) for j in jobs
              if state[j['id']]['ms'] is not None and state[j['id']]['alone']]
    scale = sum(ratios) / len(ratios) if ratios else 1.0
    rem = 0.0
    for j in jobs:
        st = state[j['id']]
        if st['done']:
            continue
        paired = pair_small and len(j['nets']) <= SMALL
        ms = st['ms'] if st['ms'] is not None else model_ms(j) * scale * (pair_factor if paired else 1)
        rem += ((j['n_steps'] - st['step']) * ms + (0 if st.get('started') else comp * 1000)) / (2 if paired else 1)
    return used_h + rem / 1000 / 3600


def record_code(root, predictions, name='code_sha256.txt'):
    lines = [f'{hashlib.sha256(open(p, "rb").read()).hexdigest()}  {p}' for p in (*CODE, predictions)]
    text = '\n'.join(lines) + '\n'
    f = Path(root) / name
    if name != 'code_sha256.txt' and not (Path(root) / 'CODE_CHANGE.txt').exists():
        raise RuntimeError(f'{f}: a new code record needs {Path(root) / "CODE_CHANGE.txt"}')
    if f.exists() and f.read_text() != text:
        raise RuntimeError(f'{f}: the code differs from the code this run started with')
    f.write_text(text)


def contrast_cap(go_file):
    """The gated stage's cap in hours: the first number in CONTRAST_GO, or None."""
    m = re.search(r'\d+(?:\.\d+)?', Path(go_file).read_text())
    return float(m.group()) if m else None


def execute(jobs, root, start, budget_hours=None, pair_small=False, pair_factor=1.0, stagger=60.0,
            tick=30.0, clock=time.time, sleep=time.sleep, log=print):
    """Run the plan. start(job, logfile) -> a Popen-like object (poll). Returns 'done', 'waiting',
    'paused' or 'failed'. clock and sleep are injectable (tests use a fake clock)."""
    root = Path(root)
    logs = root / 'logs'
    logs.mkdir(parents=True, exist_ok=True)
    path = lambda j, ext: logs / f'ensemble_{j["id"]}.{ext}'             # noqa: E731
    stamp = lambda: time.strftime('%FT%TZ', time.gmtime(clock()))          # noqa: E731
    state = {j['id']: dict(ms=None, step=0, done=path(j, 'done').exists(), alone=True, started=False, compile=None)
             for j in jobs}
    failed = []
    small = lambda j: pair_small and len(j['nets']) <= SMALL                # noqa: E731

    def can_start(j, running):
        return not running or (len(running) == 1 and small(j) and small(running[0][0]))

    def drain(scope, cap, hours, label):
        """Run the unfinished ensembles of `scope` under `cap` (None: no guard); False if paused."""
        queue = [j for j in scope if not state[j['id']]['done']]
        used0, t0 = (float(hours.read_text().split()[0]) if hours.exists() else 0.0), clock()
        running, paused = [], []

        def measure():
            for j, _ in running:
                text = path(j, 'log').read_text() if path(j, 'log').exists() else ''
                st = state[j['id']]
                st['step'] = progress(text)
                st['ms'] = measured_ms(text) or st['ms']
                st['compile'] = compile_s(text) or st['compile']
                if len(running) > 1:
                    st['alone'] = False
            used = used0 + (clock() - t0) / 3600
            hours.write_text(f'{used:.4f}\n')
            pred = predict(scope, state, used, pair_small, pair_factor)
            lines = [f'{stamp()} {label}: used {used:.3f} GPU hours; predicted total {pred:.2f} (cap {cap})']
            for j in scope:
                st = state[j['id']]
                ms = '-' if st['ms'] is None else f"{st['ms']:.2f}"
                cs = '-' if st['compile'] is None else f"{st['compile']:.0f}"
                lines.append(f"  {j['id']} S={len(j['nets'])} step={st['step']} ms/update={ms} compile_s={cs} "
                             f"alone={st['alone']} done={st['done']}")
            (root / 'THROUGHPUT').write_text('\n'.join(lines) + '\n')
            return pred, lines[0]

        while queue or running:
            still = []
            for j, p in running:
                rc = p.poll()
                if rc is None:
                    still.append((j, p))
                    continue
                if rc == 0:
                    path(j, 'done').write_text(stamp() + '\n')
                    state[j['id']]['done'] = True
                else:
                    path(j, 'failed').write_text(f'exit code {rc}\n')
                    failed.append(j['id'])
            running = still
            pred, head = measure()
            if queue and not paused and can_start(queue[0], running):
                if cap is not None and pred > cap:
                    paused.append(head)
                    (root / 'PAUSED_BUDGET').write_text(head + f'\nnot started: {[j["id"] for j in queue]}\n')
                    log('PAUSED_BUDGET ' + head)
                else:
                    j = queue.pop(0)
                    log(f'start ensemble {j["id"]} S={len(j["nets"])} {stamp()}; {head}')
                    state[j['id']]['started'] = True
                    running.append((j, start(j, path(j, 'log'))))
                    sleep(stagger)              # compilation is CPU-bound: stagger the starts
                    continue
            if paused and not running:
                return False
            if queue or running:
                sleep(tick)
        return True

    if not drain([j for j in jobs if not j['gated']], budget_hours, root / 'GPU_HOURS', 'ungated'):
        return 'paused'
    gated = [j for j in jobs if j['gated'] and not state[j['id']]['done']]
    if gated and not failed:
        go = root / 'CONTRAST_GO'
        cap = contrast_cap(go) if go.exists() else None
        if cap is None:
            why = 'CONTRAST_GO absent' if not go.exists() else 'CONTRAST_GO holds no cap in hours'
            (root / 'WAITING_CONTRAST').write_text(
                f'{stamp()} ungated ensembles done; {why}; waiting ensembles: {[j["id"] for j in gated]}\n')
            return 'waiting'
        if not drain(gated, cap, root / 'GPU_HOURS_CONTRAST', 'contrast'):
            return 'paused'
    if failed:
        (root / 'FAILED').write_text(f'{failed}\n')
        return 'failed'
    (root / 'DONE').write_text(stamp() + '\n')
    return 'done'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--experiment', required=True, choices=list(EXPERIMENTS))
    ap.add_argument('--predictions', default='project7_retention/predictions/deciding_run.json')
    ap.add_argument('--tags', nargs='+', default=None, help='entries to plan (default: all)')
    ap.add_argument('--seeds', default=None, help=f'lo-hi; default: the block seeds, else {DEFAULT_SEEDS}')
    ap.add_argument('--S', type=int, default=32)
    ap.add_argument('--pair-small', action='store_true', help=f'run ensembles of <= {SMALL} networks two at a time')
    ap.add_argument('--pair-factor', type=float, default=1.0,
                    help='time per update of a paired ensemble / alone (budget guard; from the compiled smoke)')
    ap.add_argument('--compile', default='reduce-overhead', choices=['default', 'reduce-overhead'])
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--runs', default='runs')
    ap.add_argument('--budget-hours', type=float, default=None,
                    help='cap of the ungated ensembles: start nothing more once their total predicts more')
    ap.add_argument('--report-labels', default=None, help='npz of report labels (arms with a report weight)')
    ap.add_argument('--jobs', nargs='+', default=None, help='run only these ensemble ids (one share of a split plan)')
    ap.add_argument('--code-record', default='code_sha256.txt',
                    help='code record file in the run folder; another name needs CODE_CHANGE.txt there')
    ap.add_argument('--policy-sha256', default=None,
                    help=f'sha256 of {bridge.RODENT_FILE} the job was planned with (required for non-random-walk policies)')
    ap.add_argument('--run', action='store_true', help='launch (default: print the plan)')
    a = ap.parse_args()
    seeds = None if a.seeds is None else parse_seeds(a.seeds)
    jobs = plan(a.predictions, a.experiment, seeds, a.S, a.tags)
    if a.jobs:
        missing = set(a.jobs) - {j['id'] for j in jobs}
        if missing:
            raise KeyError(f'--jobs not in the plan: {sorted(missing)}')
        jobs = [j for j in jobs if j['id'] in a.jobs]
    n_nets = sum(len(j['nets']) for j in jobs)
    print(f'{a.experiment}: {n_nets} networks in {len(jobs)} ensembles, sizes {[len(j["nets"]) for j in jobs]}')
    for j in jobs:
        print(f'  {j["id"]} {"GATED " if j["gated"] else ""}k={j["k"]} hidden={j["hidden"]} init={j["init"]} '
              f'n_steps={j["n_steps"]} source={j["source"]} obs={j["obs"]} act={j["act"]} S={len(j["nets"])} '
              f'seeds={sorted({s for _, s in j["nets"]})}: {sorted({t for t, _ in j["nets"]})}')
    st = {j['id']: dict(ms=None, step=0, done=False, alone=True) for j in jobs}
    for label, scope in (('ungated', [j for j in jobs if not j['gated']]), ('gated', [j for j in jobs if j['gated']])):
        print(f'predicted at the bench step times (S = 32: {STEP_MS[32]} ms/update), with one compile of '
              f'{COMPILE_S:.0f} s each, {label} ensembles: {predict(scope, st, 0.0, a.pair_small, a.pair_factor):.2f} '
              f'GPU hours{" (small ensembles paired)" if a.pair_small else ", one process"}')
    if not a.run:
        return
    checked = check_policy_hash(a.predictions, jobs, a.policy_sha256)
    if checked:
        print(f'policy file {bridge.RODENT_FILE} sha256 {checked}: matches the job', flush=True)
    root = Path(a.runs) / a.experiment
    root.mkdir(parents=True, exist_ok=True)
    record_code(root, a.predictions, a.code_record)

    def start(job, logfile):
        f = open(logfile, 'a')
        return subprocess.Popen(command(job, a), stdout=f, stderr=subprocess.STDOUT)
    result = execute(jobs, root, start, a.budget_hours, a.pair_small, a.pair_factor)
    print(result, flush=True)
    sys.exit(0 if result == 'done' else 1)        # failed, paused, waiting: non-zero (review fix)


if __name__ == '__main__':
    main()
