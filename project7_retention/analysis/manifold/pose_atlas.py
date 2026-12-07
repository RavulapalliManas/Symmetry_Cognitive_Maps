"""Record matched room maps on legal endpoint-conditioned walks. Run with RH/R2/code on PYTHONPATH."""
import argparse
import csv
import hashlib
from pathlib import Path

import numpy as np
import torch
import rh
from project7_retention.analysis.symmetry_part1 import load_network

KEY = 2026112517
LENGTH = 16
REPEATS = 12
STAGES = ("arrival", "stay8", "stay32", "turn32")


def bank(w, key=KEY, start=70):
    poses = np.flatnonzero((w.tab["ctype"] == 0) & (w.tab["label"] == 0))
    assert len(poses) == 144 and w.tab["silent"][poses].all()
    eligible = np.zeros(len(w.perm), bool)
    eligible[poses] = True
    target = np.repeat(poses, REPEATS)
    nxt = w.nxt
    probs = np.asarray(w.probs)
    # Backward endpoint probability with a killed transition whenever the walk leaves the room.
    reach = np.zeros((LENGTH + 1, len(w.perm), len(poses)))
    reach[0, poses, np.arange(len(poses))] = 1
    for t in range(1, LENGTH + 1):
        reach[t, poses] = sum(p * reach[t-1, nxt[a, poses]] for a, p in enumerate(probs))
    start_index = poses if start is None else np.full(len(poses), start)
    assert np.min(reach[-1, start_index, np.arange(len(poses))]) > 0
    rng = np.random.default_rng(key)
    idx = np.repeat(np.arange(len(poses)), REPEATS)
    s = np.repeat(start_index, REPEATS)
    states, actions = [], []
    for t in reversed(range(LENGTH)):
        weight = probs[:, None] * reach[t, nxt[:, s], idx]
        weight /= weight.sum(axis=0)
        a = (rng.random(len(s)) > weight.cumsum(axis=0)[:-1]).sum(axis=0)
        states.append(s)
        actions.append(a)
        s = nxt[a, s]
        assert eligible[s].all() and np.array_equal(nxt[a, w.perm[states[-1]]], w.perm[s])
    assert np.array_equal(s, target)
    return poses, np.stack(states), np.stack(actions)


def inputs(w, s, a):
    return torch.from_numpy(np.concatenate([w.view[s], w.act(s, np.broadcast_to(np.asarray(a) == 2, s.shape))], -1))


def run(w, row, poses, states, actions, out, checkpoint_step=80000):
    ck = Path(row["checkpoint"])
    assert hashlib.sha256(ck.read_bytes()).hexdigest() == row["checkpoint_sha256"]
    actual = ck.parent / f"ckpt_{checkpoint_step}.pt"
    actual_sha = hashlib.sha256(actual.read_bytes()).hexdigest()
    core, _ = load_network(ck.parent, checkpoint_step)
    step, _ = rh.fns(core)
    width = int(row["hidden"])
    # Same deterministic initial state. Two matched histories first differ at the room cue.
    h = torch.zeros(2, width)
    for s, a in [(76, 3)] * 7 + [(76, 0), (79, 0), (78, 2), (74, 2)]:
        twin = np.array([s, w.perm[s]])
        if s != 76:
            assert torch.equal(*inputs(w, twin, a))
        h = step(inputs(w, twin, a), h)
    n = states.shape[1]
    target = np.repeat(poses, REPEATS)
    h = h[:, None].expand(2, n, width).reshape(2*n, width).contiguous()

    def advance(h, s, a):
        x = inputs(w, s, a)
        assert torch.equal(x, inputs(w, w.perm[s], a))
        return step(x.repeat(2, 1), h)

    for s, a in zip(states, actions):
        h = advance(h, s, a)
    h = advance(h, target, 3)
    maps, scatter = [], []

    def record(state):
        z = state.reshape(2, len(poses), 2, REPEATS//2, width)
        means = z.mean(3)
        maps.append(means.permute(2, 0, 1, 3).numpy())
        scatter.append((z-means.unsqueeze(3)).square().sum(-1).mean(3).numpy())

    record(h)
    z = h
    for k in range(1, 33):
        z = advance(z, target, 3)
        if k in (8,32):
            record(z)
    # A stay and a turn have identical efference input (speed zero). Use a
    # right turn on the arrival view, so the extra 32 views end at target.
    z = h
    s = target.copy()
    for _ in range(32):
        s = w.nxt[1, s]
        z = advance(z, s, 1)
    record(z)
    with (out/(row["run"]+".npz")).open("xb") as f:
        np.savez_compressed(f, centers=np.stack(maps), within_ss=np.stack(scatter),
                            stages=STAGES, sha=actual_sha)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("index", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("width", type=int)
    p.add_argument("--step", type=int, default=80000)
    args = p.parse_args()
    torch.set_num_threads(3)
    w = rh.W()
    poses, states, actions = bank(w)
    args.out.mkdir(exist_ok=True)
    if args.width == 500:
        np.savez_compressed(args.out/"paths.npz", poses=poses, xyz=w.world.pose[poses],
                            twins=w.perm[poses], views=w.view[poses], states=states,
                            actions=actions, key=KEY)
    with torch.inference_mode(), args.index.open() as f:
        for row in csv.DictReader(f):
            if row["door_lag"]=="door_gt50" and int(row["hidden"])==args.width:
                run(w, row, poses, states, actions, args.out, args.step)
                print(row["run"], flush=True)
