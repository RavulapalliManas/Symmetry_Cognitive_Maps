"""Fresh individual histories through the native recurrent trajectory and room head."""
import csv
from pathlib import Path

import numpy as np
import torch
from scipy.spatial.distance import pdist
from scipy.stats import spearmanr
import rh
from pose_atlas import bank, inputs, REPEATS
from project7_retention.analysis.symmetry_part1 import load_network


def replay(row, world, poses, states, actions):
    parent = Path(row['checkpoint']).parent
    core, _ = load_network(parent, 49850)
    head = torch.load(parent / 'ckpt_49850.pt', map_location='cpu', weights_only=False)['room_readout']
    target = np.repeat(poses, REPEATS)
    ids = np.tile(np.arange(len(target)), 2)
    room_id = np.repeat(np.arange(2), len(target))
    reports, means = [], []
    for start in range(0, len(ids), 64):
        sl = slice(start, start + 64)
        pos, room = ids[sl], room_id[sl]
        seq = []
        def add(s, a):
            s = np.broadcast_to(s, room.shape)
            seq.append(inputs(world, np.where(room == 0, s, world.perm[s]), a))
        for _ in range(8):
            add(76, 3)
        for s, a in ((79, 0), (78, 2), (74, 2)):
            add(s, a)
        for s, a in zip(states[:, pos], actions[:, pos]):
            add(s, a)
        s = target[pos]
        add(s, 3)
        for _ in range(32):
            s = world.nxt[1, s]
            add(s, 1)
        x = torch.stack(seq, 1)
        assert x.shape[1] == 60
        traj = core._forward_main_trajectory(x[:, :, :147], x[:, :, 147:], state=torch.zeros(len(room), 1000))
        y = traj[:, [31, 59]]
        means.append(y.numpy())
        reports.append(torch.nn.functional.linear(y, head['weight'], head['bias']).argmax(-1).numpy())
    labels = np.concatenate(reports).reshape(2, len(poses), REPEATS, 2)
    data = np.concatenate(means).reshape(2, len(poses), 2, REPEATS // 2, 2, 1000).mean(3, dtype=float)
    raw = Path('development_native')
    raw.mkdir(exist_ok=True)
    np.savez_compressed(raw / (row['run'] + '.npz'), labels=labels, centers=data.astype(np.float32),
                        xyz=world.world.pose[poses], key=20261125119, delays=[4, 32])
    out = []
    for r in range(2):
        vals, ceilings = [], []
        for heading in range(4):
            idx = world.world.pose[poses, 2] == heading
            for fold in (0, 1):
                earlier = pdist(data[r, idx, fold, 0])
                later = pdist(data[r, idx, 1 - fold, 1])
                vals.append(spearmanr(earlier, later).statistic)
                ceilings.append(spearmanr(pdist(data[r, idx, fold, 1]), later).statistic)
        correct = (labels[r] == r).sum((0, 1))
        out.append(dict(seed=row['seed'], cue_room=r, n=labels.shape[1] * labels.shape[2],
                        correct4=correct[0], correct32=correct[1], shape=np.mean(vals), repeat32=np.mean(ceilings)))
    return out


if __name__ == '__main__':
    torch.set_num_threads(3)
    world = rh.W()
    poses, states, actions = bank(world, key=20261125119)
    out = []
    with torch.inference_mode(), open('m7_door_width.csv') as f:
        for row in csv.DictReader(f):
            if row['door_lag'] == 'door_gt50' and int(row['hidden']) == 1000 and float(row['room_weight']) == 1:
                out.extend(replay(row, world, poses, states, actions))
    with open('development_native.csv', 'w') as f:
        writer = csv.DictWriter(f, fieldnames=out[0])
        writer.writeheader()
        writer.writerows(out)
