"""Replay identical twin histories at each numbered checkpoint and save pose means."""
import argparse
import csv
import hashlib
from pathlib import Path

import numpy as np
import rh
import torch
from pose_atlas import KEY, REPEATS, bank, inputs
from project7_retention.analysis.symmetry_part1 import load_network


def record(row, w, poses, states, actions, out, selected=None, motion=None):
    parent = Path(row['checkpoint']).parent
    files = sorted((int(p.stem[5:]), p) for p in parent.glob('ckpt_*.pt') if p.stem[5:].isdigit())
    assert len(files) == 24
    assert hashlib.sha256(files[-1][1].read_bytes()).hexdigest() == row['checkpoint_sha256']
    if selected:
        files = [(t, f) for t, f in files if t in selected]
        assert len(files) == len(selected)
    width = int(row['hidden'])
    use = (np.arange(len(poses))[:, None] * REPEATS + [0, 1, 2, 7, 8, 9]).ravel()
    target = np.repeat(poses, 6)
    sequence = [(np.full(len(use), s), a) for s, a in [(79, 0), (78, 2), (74, 2)]]
    sequence += list(zip(states[:, use], actions[:, use])) + [(target, 3)]
    pose = target
    delays = (0, 4, 8, 12, 16, 24, 32) if motion else (0, 16)
    for _ in range(max(delays)):
        if motion == 'stay':
            sequence.append((target, 3))
        else:
            pose = w.nxt[1, pose]
            sequence.append((pose, 1))
    assert np.array_equal(pose, target)
    xs = []
    for s, a in sequence:
        x = inputs(w, s, a)
        assert torch.equal(x, inputs(w, w.perm[s], a))
        xs.append(x.repeat(2, 1))
    cue = inputs(w, np.array([76, w.perm[76]]), 3)
    centers, hashes = [], []
    for t, file in files:
        hashes.append(hashlib.sha256(file.read_bytes()).hexdigest())
        core, _ = load_network(parent, t)
        step, _ = rh.fns(core)
        h = torch.zeros(2, width)
        for _ in range(8):
            h = step(cue, h)
        h = h.repeat_interleave(len(use), 0)
        stages = []
        for k, x in enumerate(xs, 1):
            h = step(x, h)
            if k - 20 in delays:
                if selected or t in (0, 2000, 80000):
                    trial = torch.cat((cue[:, None].expand(2, 8, -1),
                                       torch.stack([v[[0, len(use)]] for v in xs[:k]], 1)), 1)
                    native = core._forward_main_trajectory(trial[:, :, :147], trial[:, :, 147:],
                                                            state=torch.zeros(2, width))
                    assert (native[:, -1] - h[[0, len(use)]]).abs().max() < 6e-5
                stages.append(h.reshape(2, len(poses), 2, 3, width).mean(3).numpy())
        centers.append(stages)
    np.savez(out / (row['run'] + '.npz'), centers=centers, step=[t for t, _ in files], sha=hashes,
             delays=delays, motion=motion or 'turn', xyz=w.world.pose[poses], views=w.view[poses], seed=int(row['seed']), room=int(float(row['room_weight'])))
    print(row['run'], flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('weight', type=int)
    parser.add_argument('--width', type=int, default=500)
    parser.add_argument('--steps', type=int, nargs='+')
    parser.add_argument('--key', type=int, default=KEY)
    parser.add_argument('--out', type=Path, default=Path('development_maps'))
    parser.add_argument('--motion', choices=['turn', 'stay'])
    args = parser.parse_args()
    out = args.out
    out.mkdir(exist_ok=True)
    torch.set_num_threads(2)
    w = rh.W()
    poses, states, actions = bank(w, key=args.key)
    with torch.inference_mode(), open('m7_door_width.csv') as f:
        for row in csv.DictReader(f):
            if (row['door_lag'] == 'door_gt50' and int(row['hidden']) == args.width
                    and float(row['room_weight']) == args.weight):
                record(row, w, poses, states, actions, out, args.steps, args.motion)
