"""Transport mirrored-room displacements along the archived R2 silent interior walks.

Run with the R2/code directory and project root on PYTHONPATH.
"""
import argparse
import csv
from pathlib import Path

import numpy as np
import torch
import rh
import r2_core

from project7_retention.analysis.symmetry_part1 import load_network


def lengths(x):
    return torch.linalg.vector_norm(x, dim=1)


def shared_energy(d):
    """Signed projection energy in a room axis fitted to disjoint paths."""
    axis = d[::2].mean(0)
    test = d[1::2]
    projection = test @ torch.nn.functional.normalize(axis, dim=0)
    return float(projection.mean().square() / test.square().sum(1).mean().clamp_min(1e-20))


def cross_room_pose(a, b, pose):
    even = np.arange(len(pose)) % 2 == 0
    labels = [s for s in np.unique(pose) if ((pose == s) & even).sum() >= 2
              and ((pose == s) & ~even).sum() >= 2]
    if len(labels) < 2:
        return float('nan'), len(labels)
    centroids = torch.stack([a[(pose == s) & even].mean(0) for s in labels])
    predicted = np.array(labels)[torch.cdist(b, centroids).argmin(1).numpy()]
    return np.mean([np.mean(predicted[(pose == s) & ~even] == s) for s in labels]), len(labels)


def interpolate(step, a, b, drive, row):
    fractions = [0, .10, .25, .40, .50, .60, .75, .90, 1]
    d = b-a
    # Fixed physical length from the A endpoint along the observed room direction.
    unit = torch.nn.functional.normalize(d, dim=1)
    gen = torch.Generator().manual_seed(4711)
    random = torch.nn.functional.normalize(torch.randn(d.shape, generator=gen), dim=1)
    h = torch.cat([a + f*d for f in fractions] + [a+.1*unit, a+.1*random])
    for k in range(41):
        if k:
            h = step(drive[:,k-1].repeat(len(fractions)+2,1),h)
        if k in (0,4,8,16,40):
            states = h.chunk(len(fractions)+2)
            delta = states[len(fractions)-1] - states[0]
            ok = lengths(delta) > 1e-4 * lengths(d)
            for i,f in enumerate(fractions):
                displacement = states[i]-states[0]
                coord = (displacement[ok]*delta[ok]).sum(1)/delta[ok].square().sum(1)
                nearest = torch.minimum(lengths(displacement[ok]), lengths((states[i]-states[len(fractions)-1])[ok]))
                near = nearest < .1*lengths(delta[ok])
                yield dict(run=row['run'],step=k,fraction=f,n_resolved=int(ok.sum()),
                           near_full_state=float(near.float().mean()) if len(near) else None,
                           median_coordinate=float(coord.median()) if len(coord) else None,
                           near_endpoint=float(((coord<.1)|(coord>.9)).float().mean()) if len(coord) else None,
                           fixed_direction_gain=float(lengths(states[-2]-states[0]).mean()/.1),
                           fixed_random_gain=float(lengths(states[-1]-states[0]).mean()/.1))


def run(row, w, bank, mix):
    ck = Path(row['checkpoint'])
    assert rh.sha(ck) == row['checkpoint_sha256']
    core, cfg = load_network(ck.parent, 80000)
    assert cfg['hidden'] == 500
    step, _ = rh.fns(core)
    states = bank['mir_int4_S'].astype(int)
    actions = np.pad(bank['mir_int4_A'], ((0, 0), (0, 1)), constant_values=3)
    t = bank['mir_int4_t']
    generator = torch.Generator().manual_seed(int(row['seed']) + 70007)
    init = torch.rand(len(t), 500, generator=generator) * float(core.rnn.hidden_init_sigma)
    hs = []
    for poses in [states, np.where(w.tab['label'][states] == 0, w.tab['twin'][states], states)]:
        obs = torch.from_numpy(w.view[poses])
        act = torch.from_numpy(w.act(poses, actions == 2))
        path = core._forward_main_trajectory(obs, act, state=init)
        h = path[np.arange(len(t)), t]
        prev = path[np.arange(len(t)), t-1]
        idx = np.arange(len(t))
        assert (step(torch.cat((obs[idx,t], act[idx,t]), 1), prev) - h).abs().max() < 1e-5
        hs.append(h)
    a, b = hs
    d0 = b-a
    n0 = lengths(d0)
    random = torch.randn(d0.shape, generator=generator)
    control = a + torch.nn.functional.normalize(random, dim=1) * n0[:, None]
    assert torch.allclose(lengths(control-a), n0, atol=1e-5)
    drive = torch.from_numpy(r2_core.inputs(w, bank, 'int4', 'walk_int'))
    poses = bank['drv_int4_walk_int_s'].astype(int)
    assert np.array_equal(w.view[poses], w.view[w.tab['twin'][poses]])
    if mix:
        yield from interpolate(step, a, b, drive, row)
        return
    h = torch.cat((a,b,control))
    for k in range(61):
        if k:
            h = step(drive[:,k-1].repeat(3,1), h)
        if k in [0,1,2,4,8,16,32,40,60]:
            a,b,control = h.chunk(3)
            d = b-a
            mag = lengths(d)
            pose = states[np.arange(len(t)), t] if k == 0 else poses[:,k-1]
            accuracy, classes = cross_room_pose(a,b,pose)
            resolved = mag > 1e-4 * n0
            direction = torch.nn.functional.cosine_similarity(d[resolved],d0[resolved],dim=1)
            yield dict(run=row['run'], seed=row['seed'], report=row['room_weight'], step=k,
                       n=len(t), distance=float(mag.mean()), fraction=float(mag.mean()/n0.mean()),
                       random_fraction=float(lengths(control-a).mean()/n0.mean()),
                       cosine=float(direction.median()) if len(direction) else None,
                       n_resolved=int(resolved.sum()), shared_energy=shared_energy(d),
                       pose_accuracy=accuracy, pose_classes=classes)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoints', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--interpolate', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(4)
    bank = np.load(rh.RH/'R2/bank.npz')
    w = rh.W()
    with args.checkpoints.open() as f:
        rows = [r for r in csv.DictReader(f) if r['hidden']=='500' and r['door_lag']=='door_gt50']
    assert len(rows) == len({r['run'] for r in rows}) == 10
    with args.output.open('x') as out, torch.inference_mode():
        writer = None
        for r in rows:
            for record in run(r,w,bank,args.interpolate):
                if writer is None:
                    writer = csv.DictWriter(out, fieldnames=list(record))
                    writer.writeheader()
                writer.writerow(record)
            out.flush()
