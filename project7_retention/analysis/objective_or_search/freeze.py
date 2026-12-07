#!/usr/bin/env python3
"""Workstream Q: write frozen.json (design, hashes of code, banks and planted results) before any trained network is scored; make the job lists."""
import hashlib
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
Q = Path('~/symm/results/project7/coverage_20261124/Q').expanduser()
R = Q / 'ckpt'
SEEDS3, STEPS3 = range(20, 26), ('0', '2000', '8000', '32000', 'final')
ARMS3, ARMS5 = ('base_tr', 'roomaux', 't600'), ('base_tr', 'room_p008', 'room_p040', 'room_p200', 'roomaux')
SEEDSY, STEPSY = range(23, 32), (2918, 7516, 12061, 19356, 31063, 49850, 80000)

DESIGN = dict(
    Q3=dict(
        unit='network; pairs by seed inside one run (round 3: roomaux, t600 against base_tr; round 5: room_p008, room_p040, room_p200, roomaux against base_tr), n = 6 pairs each, seeds 20-25, 80,000 updates; 95% t interval of the paired difference. Whole-path bootstrap (500) inside a network for the step-sampling error.',
        sets=dict(known='room step, silent, lag >= 0, exact room bound B >= 0.99, t < 195', roll='known and Va5 > 1e-12 (conditioned on the future movement inputs, the network conditioning)',
                  pol='known and Vp5 > 1e-12 (future actions averaged over the policy)', rest='known minus the affected set (one per conditioning)', unknown='room steps that are not known',
                  outside='steps outside the rooms'),
        loss='mean squared error of the next five views (th 1..5); (l0 + 5 l5)/6 is the training loss. clean and trained (dropout 0.15, noise 0.03) evaluations reported apart',
        observer='exact observer loss lE, forgetful observer loss lF (worth_exact forgetter) on the same steps; gain available V = mean(lF - lE)',
        room_part='pooled gain G and captured share of the room direction D = e - f (stats.room_part); total, and by lag <= 10, 11-20, > 20',
        rules=dict(lower='interval of (arm - unchanged) below 0 on roll', equal='interval of the difference inside +-5% of the unchanged loss on that set', higher='interval above 0',
                   search='report arms captured share higher than unchanged on roll with interval above 0 AND five-view loss lower on roll (clean): prediction alone would gain from the memory and does not find it',
                   silent='captured-share difference interval inside +-0.10 and loss not lower: the room is kept without use for views (objective silent)',
                   head_cost='loss higher on rest, unknown or outside: the report head costs prediction',
                   mixed='captured share higher but loss not lower: the gain and the cost are both present; they are reported apart'),
        lag_split='an unchanged network still holds the room at lags <= 10: the informative subset for forgetting is lag > 10; also lag > 20'),
    Q1=dict(cells='a lag cell needs >= 200 scored states and >= 30 paths (rule fixed before any network); rooms lags 0-60 balanced over rooms, Y3 lags 1-40 pairwise accuracy of the 4-class decoder',
            fit='binomial maximum likelihood of probit_exp with a lapse in [0, 0.02]; A = FITTED INTERCEPT at lag 0 (extrapolation), T = time constant; fit range = first to last retained lag',
            gate='a network time constant is CERTIFIED only when pooled and windowed decoders agree (ratio within 1.35), both identified with >= 3 informative cells, probit_exp is best on held-out lags, and d-prime at the first lag >= 2.5 (stats.gate; amendment 3, chosen from planted codes alone); T of uncertified networks is reported as descriptive only. All T are decoder time constants of readable information, not state time constants: a planted passive leaky trace of T 5 reads A 33, T 5.8 through the same decoder',
            identified='T is identified when its 95% profile interval (overdispersion-scaled) has a finite upper end; otherwise reported as T > lower end. A curve with fewer than 3 cells of accuracy in (0.55, 0.98) is reported as not resolvable',
            heldout='leave 4-lag blocks out; deviance of probit_exp, probit_pow, acc_exp', gaussian='d from decision-value moments against 2 z(acc), skew, excess kurtosis by lag window',
            inference='networks, 95% t interval of log A, log T, d at the first observed lag; paired by seed; censored networks counted, not imputed',
            expectation='report arms raise T; loss weight raises hold more than write in the wall world (R2b); to be confirmed or refuted'),
    Q2=dict(decoder_free='window-3 mode gains of section 39 (nets_traj and nets2): mean gain over cue modes (share >= 0.2) and over non-cue modes (share < 0.05), seeds 23-31, steps 1133..80000; L against original per world',
            decoder_based='per checkpoint: log A, log T, d at the first lag, mean pairwise d over lags 1-5, 6-15, 16-30 (accuracy clipped), seeds 23-31, checkpoints ' + str(STEPSY),
            test='stats.rescale_test: one factor c with L(t) = O(c t); statistic against split-halves of the original group (200 splits; the halves differ in noise only). p < 0.05 rejects one factor. Four tests: cue only, non-cue only, both together, decoder-based set',
            plane='time-free: path of (d first, log T) over checkpoints, L against originals, distance at matched d-first (nearest point) against the split-half distance',
            limit='arm L has no checkpoint beyond 80,000 updates: no level claim beyond it'))


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    f = Q / 'frozen.json'
    g = json.loads((Q / 'planted/planted_final_gate.json').read_text())
    if len(g) != 3 or not all(v['all_ok'] for v in g.values()):
        raise SystemExit('planted gate not passed: ' + str({k: v['all_ok'] for k, v in g.items()}))
    if f.exists():
        raise FileExistsError(f)
    here = Path(__file__).resolve().parent
    from project7_retention.analysis.manifold import belief_modes_followup as bmf
    jobs = []
    for s in SEEDS3:
        for arm in ARMS3:
            for st in STEPS3:
                if st == '0' and arm != 'base_tr':
                    continue
                jobs.append((f'r3_{arm}_s{s}_c{st}', 'rooms_net.py', ['--checkpoint', str(R / f'runs_round3/gpu/runs/{arm}/seed_{s}/ckpt_{st}.pt'), '--modes', 'clean'] + (['trained'] if st == 'final' else [])))
        for arm in ARMS5:
            jobs.append((f'r5_{arm}_s{s}_cfinal', 'rooms_net.py', ['--checkpoint', str(R / f'runs_round5/gpu/runs/{arm}/seed_{s}/ckpt_final.pt'), '--modes', 'clean', 'trained']))
    # final first, then development checkpoints
    jobs.sort(key=lambda j: (not j[0].endswith('cfinal'), j[0]))
    yj = []
    for tag in ('y3_wall_n1_r1', 'y3_odour_n1_r1'):
        for arm in ('orig', 'L', 'E') if 'wall' in tag else ('orig', 'L'):
            for s in SEEDSY:
                for st in (STEPSY if arm != 'E' else (80000,)) + (0,):
                    if st == 0 and arm != 'orig':
                        continue
                    p = bmf.run_dir(arm, tag, s) / f'ckpt_{st}.pt'
                    yj.append((f'{arm}_{tag}_s{s}_c{st}', 'y3_net.py', ['net', '--tag', tag, '--checkpoint', str(p)] + (['--arm-e'] if arm == 'E' else [])))
    yj.sort(key=lambda j: (int(j[0].rsplit('_c', 1)[1]) not in (80000, 0), j[0]))
    miss = [j[0] for j in jobs + yj if not Path(j[2][j[2].index('--checkpoint') + 1]).exists()]
    pl = sorted((Q / 'planted').glob('*.json'))
    doc = dict(utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), design=DESIGN, missing_checkpoints=miss, n_jobs=dict(rooms=len(jobs), y3=len(yj)),
               code={p.name: sha(p) for p in sorted(here.glob('*.py'))}, banks={p.name: sha(p) for p in [Q / 'rooms_bank.npz', *sorted((Q / 'y3').glob('bank_*.npz'))]},
               planted={p.name: dict(sha=sha(p), all_passed=json.loads(p.read_text()).get('all_passed'), passed=json.loads(p.read_text()).get('passed')) for p in pl if p.exists()})
    (Q / 'jobs_rooms.txt').write_text('\n'.join(' '.join([n, s, *a, '--name', n]) for n, s, a in jobs) + '\n')
    (Q / 'jobs_y3.txt').write_text('\n'.join(' '.join([n, s, *a, '--name', n]) for n, s, a in yj) + '\n')
    f.write_text(json.dumps(doc, indent=1))
    print(json.dumps({k: doc[k] for k in ('utc', 'n_jobs', 'missing_checkpoints', 'planted')}, indent=1), sha(f))


if __name__ == '__main__':
    main()
