#!/usr/bin/env python3
"""Writes and freezes predictions/T_extended_training.json (parent, intervention 13, 22 Nov 2026), before any training.
Hash: sha256 of json.dumps(registration, sort_keys=True, separators=(',', ':')). Read-only; refuses to overwrite.
CLI: write_extended_training.py --repo DIR --root DIR --out FILE
"""
import argparse, hashlib, json, os, stat, time
from pathlib import Path


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--repo', type=Path, required=True)
    ap.add_argument('--root', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args()
    if a.out.exists():
        raise FileExistsError(a.out)
    R = a.root
    runs = {('y3_wall_n1_r1', s): R / f'gpu_mirror_61665755/runs/Y3/054a9afd6f04de86/seed_{s}' for s in (20, 21, 22)}
    runs |= {('y3_odour_n1_r1', s): R / f'gpu_mirror_61665759/runs/Y3/992ea876563cbcb0/seed_{s}' for s in (20, 21, 22)}
    resume = {'y3_wall_n1_r1': R / 'gpu_mirror_61665755/runs/Y3/resume_e9620372acda7dfc.pt',
              'y3_odour_n1_r1': R / 'gpu_mirror_61665759/runs/Y3/resume_6b3057e62af13ca7.pt'}
    W = a.repo / 'project7_retention/analysis/weights'
    block = dict(
        written_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        decided_by='parent agent under the owner\'s delegation (intervention 13, ledger "Parent synthesis, 22 Nov ~18:00 UTC")',
        question='Is the short hold in Y3 wall and odour a finite-training plateau (value sets the speed) or an equilibrium '
                 'floor? Continue the same networks with their optimiser state for 4x the original budget.',
        networks=dict(worlds=['y3_wall_n1_r1', 'y3_odour_n1_r1'], seeds=[20, 21, 22],
                      parents={f'{w}|{s}': str(p) for (w, s), p in runs.items()},
                      parent_ckpt80000_sha256={f'{w}|{s}': sha(p / 'ckpt_80000.pt') for (w, s), p in runs.items()},
                      resume_files={w: dict(path=str(p), sha256=sha(p), step=80000,
                                            ensemble='20 networks: the four wall (or odour) worlds x seeds 20-24')
                                    for w, p in resume.items()}),
        continuation=dict(
            from_step=80000, to_step=320000, added_updates=240000,
            settings='the original Y3 settings (Y3.json entries, hidden 500, k 5, batch, RMSprop groups and their constant '
                     'learning rates, clip, noise, random-walk policy); no learning-rate schedule exists, so the rate is '
                     'unchanged by the longer run',
            state='the 6 networks\' stacked parameters and RMSprop state taken from the step-80,000 resume files '
                  '(the ensemble dimension sliced to the 6 networks, one ensemble per world, S = 3), or the full 20-network '
                  'ensembles if slicing is not implemented; the training noise after the slice is drawn for the new '
                  'ensemble (the original ensemble\'s stream is not continued); recorded',
            checks_before_launch=['the sliced parameters at step 80,000 equal each parent network\'s ckpt_80000.pt model '
                                  'tensors bit for bit', 'the sliced RMSprop state equals the slice of the saved state',
                                  'a new output folder (the parents hold ckpt_final.pt and are never written); config '
                                  'records parent run, resume file and its sha256'],
            checkpoints='160,000 and 320,000, plus the training schedule\'s usual intermediate checkpoints'),
        primary=dict(
            outcome='the weights agent\'s ideal-referenced hold ratio rho at the world\'s required median lag (latch.py '
                    '--anchors all, ideal_ratio.py), at 80,000 (the parents\' ckpt_80000), 160,000 and 320,000, per network',
            instrument=dict(latch_py_sha256=sha(W / 'latch.py'), ideal_ratio_py_sha256=sha(W / 'ideal_ratio.py'),
                            note='the hashes of the files on cpu-angad at writing; the parent named latch.py 3a0e2186 '
                                 'and "ideal_ratio.py fixed version"; a different ideal_ratio.py at scoring time needs an '
                                 'amendment before any continued network is scored'),
            baseline='the parent\'s values at 80,000: rho 0.262 (wall), 0.034 (odour), recomputed on these 6 networks',
            test='per network, delta = rho(320k) - rho(80k); the mean over the 6 networks with a 95% t-interval (df 5); per '
                 'world the mean over 3 networks reported (df 2, wide)',
            readings=dict(
                finite_training_plateau='rho rises: the mean rho at 320,000 above 0.3 in a world, or the 6-network delta '
                                        'interval above 0 with rho(80k) <= rho(160k) <= rho(320k) in the world means '
                                        '(value sets the speed of learning, the endpoint is not reached at 80,000)',
                equilibrium_floor='rho flat: the delta interval contains 0 and neither world mean exceeds 0.3 at 320,000',
                falling='the delta interval below 0: reported as observed (continued training erodes the hold)')),
        theory=dict(
            source='theory/minimal/NOTES.md 3.5-3.8',
            closed_form='with b frozen and a = c, u(t) = S e^(2St) / (S/u0 - G + G e^(2St)), S = s b^D: logit(u/u_inf) is '
                        'linear in training time with slope 2S, and the asymptote S/G does not depend on the value (3.6)',
            quantitative_4x='not derived: S (cue-payoff correlation times b^D) is not mapped onto the Y3 networks, and with '
                            'b free at D >= 3 the flow has an escape plateau whose approximation failed (3.8, fitted slope '
                            '0.09 against the predicted 2)',
            secondary_extrapolation='if the weights agent computes rho at checkpoints 31,063, 49,850 and 80,000 before the '
                                    '160,000 checkpoint is scored: fit logit(rho) linear in updates over those checkpoints '
                                    'per network and extrapolate to 160,000 and 320,000; reported beside the measured values; '
                                    'a descriptive check of the logistic speed law, not a test'),
        compute=dict(cap_usd=2.0, launch_by_utc='2026-11-22T22:00:00Z',
                     estimate='from the resume files\' recorded times (80,000 steps: S 5 840 s, S 10 1,358 s, S 20 2,194 s; '
                              'about 6.5 + 1.0 S ms per ensemble step): two S = 3 ensembles x 240,000 steps = 1.3 GPU h alone, '
                              'up to 2.5 h on a shared GPU; the full 20-network ensembles would take 3.6 GPU h alone',
                     quote='the trainer\'s, sent with the hash'),
        code=dict(writer=sha(a.repo / 'project7_retention/analysis/audit/write_extended_training.py')))
    doc = dict(experiment='T_extended_training', registration=block,
               content_sha256_rule="sha256 of json.dumps(registration, sort_keys=True, separators=(',', ':'))")
    doc['content_sha256'] = hashlib.sha256(json.dumps(block, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    with open(a.out, 'x') as f:
        json.dump(doc, f, indent=1)
        f.write('\n')
    os.chmod(a.out, stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
    print(json.dumps(dict(written_utc=block['written_utc'], content_sha256=doc['content_sha256'], file_sha256=sha(a.out))))


if __name__ == '__main__':
    main()
