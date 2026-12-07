#!/usr/bin/env python3
"""Workstream Q, post hoc reading of score_q3.json (no rescoring of any network). score.stage_q3 took its list of metrics from one clean-only row, so the
paired differences of the 'trained' (dropout and noise) evaluation were not written; this script computes them from the saved rows. Also: the
five-view loss at matched steps (round 3 checkpoints), and what the room memory is worth in the training loss (post hoc, stated as such)."""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from project7_retention.analysis.objective_or_search import stats as q  # noqa: E402

Q = Path('~/symm/results/project7/coverage_20261124/Q').expanduser()


def main():
    d = json.loads((Q / 'score_q3.json').read_text())
    rows = d['rows']
    out, MET = {}, ('l5.roll', 'l5.roll_gt10', 'l5.rest_roll', 'l5.pol', 'l5.rest_pol', 'l5.known', 'l5.unknown', 'l5.outside', 'l5.all', 'train_loss.all', 'G.all', 'C.all', 'C.gt10', 'lroom.all', 'lorth.all')
    for run, arms in (('r3', ('roomaux', 't600')), ('r5', ('room_p008', 'room_p040', 'room_p200', 'roomaux'))):
        for step in ('2000', '8000', '32000', 'final'):
            for mode in ('clean', 'trained'):
                for m in MET:
                    v = {(r['arm'], r['seed']): r[f'{mode}.{m}'] for r in rows if r['run'] == run and r['step'] == step and f'{mode}.{m}' in r}
                    if not v or (mode == 'clean' and step == 'final'):
                        continue
                    for arm in arms:
                        sd = sorted({s for a, s in v if a == arm})
                        if not sd:
                            continue
                        df = [v[(arm, s)] - v[('base_tr', s)] for s in sd]
                        out[f'{run}|{step}|{mode}.{m}|{arm}'] = dict(base=q.t_int([v[('base_tr', s)] for s in sd]), arm=q.t_int([v[(arm, s)] for s in sd]), diff=q.t_int(df))
    # value of the memory in the training loss: the exact observer's gain over the forgetful one per known step, weighted by the share of known steps
    share = d['counts']['known'] / d['counts']['all_anchor_steps']
    V = d['observer']['known']['V']
    b = [r['clean.l5.all'] for r in rows if r['run'] == 'r5' and r['arm'] == 'base_tr' and r['step'] == 'final']
    tr = [r['trained.train_loss.all'] for r in rows if r['run'] == 'r5' and r['arm'] == 'base_tr' and r['step'] == 'final']
    worth = dict(share_known=share, V_per_known_step=V, gain_all_steps_l5=share * V, frac_of_clean_l5=share * V / np.mean(b), clean_l5=float(np.mean(b)),
                 trained_train_loss=float(np.mean(tr)), frac_of_trained_train_loss=share * V * 5 / 6 / np.mean(tr))
    (Q / 'score_q3_post.json').write_text(json.dumps(dict(comparisons=out, worth=worth), indent=1, default=float))
    print(json.dumps(worth))
    for k in out:
        x = out[k]
        if any(s in k for s in ('trained.l5.roll|', 'trained.l5.all', 'trained.train_loss', 'trained.G.all', 'trained.l5.rest_roll')) or ('|clean.' in k and any(s in k for s in ('l5.roll|', 'l5.rest_roll', 'G.all', 'train_loss'))):
            print(k, f"base {x['base']['mean']:.3e} arm {x['arm']['mean']:.3e} diff {x['diff']['mean']:.2e} [{x['diff']['lo']:.2e},{x['diff']['hi']:.2e}] n {x['diff']['n']}")


if __name__ == '__main__':
    main()
