"""Section 151: paired local training with aligned or reflected predictive targets."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import resource
from time import perf_counter

import numpy as np
import torch
from torch import nn

from goal_transfer_checkpoint import DIRECTIONS, N, SIDE, XY, audit_renderer, cell_id, exact_inputs, images
from utils.thetaRNN import LayerNormRNNCellEager

WIDTH = 128
BATCH = 24
STEPS = 24
BURN = 4
STAGES = (0, 250, 1000)
ARMS = ("sensory", "shared", "reflected")
SEEDS = tuple(range(951, 959))
WORLDS = ("s4", "s2")
HORIZON = 3


def correspondence(world):
    order = int(world[1])
    height = 9 if order == 4 else 18
    coordinates = XY[(XY[:,0] <= 9) & (XY[:,1] <= height)]
    ids = cell_id(images(coordinates, f"c{order}"))
    flipped = coordinates.copy()
    flipped[:,0] = 10 - flipped[:,0]
    mirror = np.searchsorted(ids[:,0], cell_id(flipped))
    np.testing.assert_array_equal(np.sort(ids.ravel()), np.arange(N))
    np.testing.assert_array_equal(mirror[mirror], np.arange(len(ids)))
    return ids, coordinates, mirror, height


def target_tables(world):
    ids, coords, mirror, height = correspondence(world)
    x, y = ((coords - .5) / [9, height]).T * np.pi
    values = np.column_stack([np.cos(x), np.cos(y), np.cos(2*x), np.cos(2*y)])
    values = (values - values.mean(0)) / values.std(0)
    shared, reflected = (np.empty((N, 4), dtype=np.float32) for _ in range(2))
    shared[ids] = values[:,None,:]
    reflected[ids[:,::2]] = values[:,None,:]
    reflected[ids[:,1::2]] = values[mirror,None,:]
    np.testing.assert_array_equal(shared[ids[:,::2]], reflected[ids[:,::2]])
    for p in range(ids.shape[1]):
        np.testing.assert_array_equal(np.sort(shared[ids[:,p]], axis=0),
                                      np.sort(reflected[ids[:,p]], axis=0))
        np.testing.assert_allclose(
            np.linalg.norm(values[:,None]-values, axis=-1),
            np.linalg.norm(values[mirror,None]-values[mirror], axis=-1), atol=3e-15)
    return {"sensory": shared, "shared": shared, "reflected": reflected}


def paths(views, rng, length=STEPS, batch=BATCH):
    pos = rng.integers(1, SIDE+1, size=(batch,2))
    hd = rng.integers(0, 4, size=batch)
    acts = rng.choice(4, (length,batch), p=[.15,.15,.6,.1])
    x = np.empty((length,batch,152), np.float32)
    labels = np.empty((length,batch), np.int32)
    compass = np.eye(4, dtype=np.float32)
    for t, action in enumerate(acts):
        labels[t] = cell_id(pos)
        x[t,:,:147] = views[labels[t],hd]
        x[t,:,147] = action==2
        x[t,:,148:] = compass[hd]
        pos = np.clip(pos + (action==2)[:,None]*DIRECTIONS[hd], 1, SIDE)
        hd = (hd + (action==1) - (action==0)) % 4
    return x, labels


class Predictor(nn.Module):
    def __init__(self):
        super().__init__()
        self.cell = LayerNormRNNCellEager(152, WIDTH)
        self.head = nn.Linear(WIDTH, 151)

    def states(self, x):
        projects = self.cell.project_input(x)
        h = x.new_zeros(x.shape[1], WIDTH)
        blank = torch.zeros_like(h)
        result = []
        for project in projects:
            h = self.cell.forward_projected(project, blank, h)
            result.append(h)
        return torch.stack(result)


def tensors(batch, lookup):
    x, cell = batch
    return torch.from_numpy(x[:-HORIZON]), torch.from_numpy(x[BURN+1:-HORIZON+1,:,:147]),         torch.from_numpy(lookup[cell[BURN+HORIZON:]])


def losses(model, batch):
    x, view, future = batch
    pred = model.head(model.states(x)[BURN:])
    return (pred[:,:,:147] - view).square().mean(), (pred[:,:,147:] - future).square().mean()


def model_hash(model):
    h = sha256()
    for k,t in model.state_dict().items():
        h.update(k.encode())
        h.update(t.detach().cpu().numpy().tobytes())
    return h.hexdigest()


def train(out, world, seed, arm, views, table, evaluation, end):
    torch.manual_seed(seed)
    rng = np.random.default_rng(151_300_000 + 100_000*int(world[1]) + seed)
    model = Predictor()
    model.train()
    initial = model_hash(model)
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=.002)
    strength = 0. if arm == "sensory" else .10
    tape = sha256()
    rows = []
    started = perf_counter()
    partial = np.zeros(2)
    for step in range(end+1):
        if step in STAGES or step == end:
            with torch.inference_mode():
                val = [float(l) for l in losses(model, evaluation)]
            rows.append({"step":step, "view_diagnostic":val[0], "aux_diagnostic":val[1],
                         "train_view_recent":float(partial[0]), "train_aux_recent":float(partial[1]),
                         "input_tape":tape.hexdigest(), "weights":model_hash(model)})
            path = out / f"{world}_{seed}_{arm}_{step}.pt"
            torch.save({"model":model.state_dict(),"world":world,"seed":seed,"step":step,"arm":arm,
                        "input_tape":tape.hexdigest(),"initial":initial}, path)
        if step == end:
            break
        batch = paths(views,rng)
        tape.update(batch[0].tobytes())
        opt.zero_grad(set_to_none=True)
        view, aux = losses(model, tensors(batch,table))
        loss = view + strength*aux
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        partial = .98*partial+.02*np.array([view.item(),aux.item()])
    data = dict(world=world, seed=seed, arm=arm, init=initial, elapsed_s=perf_counter()-started,
                max_rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss, history=rows)
    (out/f"{world}_{seed}_{arm}.json").write_text(json.dumps(data, indent=2, allow_nan=False))
    print(f"{world} {seed} {arm} {data['elapsed_s']:.2f}s view {rows[-1]['view_diagnostic']:.5f} aux {rows[-1]['aux_diagnostic']:.5f}",
          flush=True)


def run(args):
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    args.out.mkdir(exist_ok=True)
    for world in WORLDS:
        views, env = exact_inputs(world)
        audit_renderer(views, env, None)
        table = target_tables(world)
        val = paths(views,np.random.default_rng(151_245_774 + int(world[1])), batch=128)
        repeat = paths(views,np.random.default_rng(1579), batch=1)
        expected = tensors(repeat,table["shared"])
        np.testing.assert_array_equal(expected[2].numpy(), table["shared"][repeat[1][7:]])
        for seed in args.seeds:
            for arm in ARMS:
                if (args.out / f"{world}_{seed}_{arm}.json").exists():
                    continue
                train(args.out,world,seed,arm,views,table[arm],tensors(val,table[arm]),args.steps)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out",type=Path)
    parser.add_argument("--seeds",type=int,nargs="+",default=SEEDS)
    parser.add_argument("--steps",type=int,default=STAGES[-1])
    parser.add_argument("--threads",type=int,default=2)
    run(parser.parse_args())
