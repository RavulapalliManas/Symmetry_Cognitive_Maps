#!/usr/bin/env python3
"""Throughput benchmark: network-updates per second per (sampler, S, TF32), one GPU.

    python -m project7_retention.training.bench_throughput --predictions <file> --tags <tag> [<tag> ...] \\
        --S 25 50 100 --sampler cpu gpu --tf32 on off --out <new dir>

One child process per (S, TF32) setting, so each gets a fresh CUDA context, its own compile and its
own memory peak. In it, one ensemble of S networks (the tags cycled, seeds 0 .. S - 1) is built as
train.py builds it (train.build_net, make_grad_fn, ens.stacked_rmsprop; --compile, default
reduce-overhead as launch.py runs) and trained for --warmup then --steps updates with each sampler
in --sampler order, the same compiled graph:
  cpu  sampler.OnlineSource (forkserver workers, --workers, --prefetch, page-locked copies), as now
  gpu  gpu_sampler.GpuSource (--chunk updates of paths per draw)
The timed window is synchronised at both ends; network-updates/s = S x steps / seconds. Then the
sampler alone: --steps batches drawn and moved to the device with no training (synchronised), which
says whether the sampler could keep up. TF32 'on' is train.py's setting (_enable_tf32: TF32 matmuls,
float32 matmul precision 'high'); 'off' is full fp32 ('highest').

Output (nothing outside --out, which must not exist): one JSON per setting and summary.json, rows of
dict(S, tf32, sampler, network_updates_per_s, ms_per_step, sampler_only_ms_per_batch, peak_gb
(torch.cuda.max_memory_allocated), first_step_s (compile included), mean_pred_loss over the timed
steps, gpu, torch). The loss is recorded, not compared: run-to-run fp32 noise needs repeated seeds.
Memory: GPU as train.py at that S (packing.device_gb predicts it); host one ensemble's worlds plus
the CPU sampler's workers.
"""
from __future__ import annotations

import argparse
import copy
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch


def set_tf32(on: bool):
    torch.backends.cuda.matmul.allow_tf32 = on
    torch.backends.cudnn.allow_tf32 = on
    torch.set_float32_matmul_precision('high' if on else 'highest')


def run_setting(a, S, tf32):
    from torch.func import stack_module_state

    from project5_symmetry.experiments import run_round3_train as r3
    from project5_symmetry.training import ensemble as ens
    from project7_retention.training import bridge, train

    tags = list(a.tags)
    nets = [(tags[i % len(tags)], i) for i in range(S)]
    worlds = bridge.worlds_from_predictions(a.predictions, sorted(set(tags)))
    lay = bridge.layout(worlds[tags[0]])
    B, PT, A, k, H = a.batch_size, a.path_len, a.anchors, a.k, a.hidden
    blocks = bridge.training_blocks(a.predictions, sorted(set(tags)))
    policies = {t: (blocks[t] or {}).get('policy') or 'random_walk' for t in set(tags)}
    sources = {}
    if 'cpu' in a.sampler:            # forkserver workers: safe to build before or after CUDA starts
        bad = sorted(t for t, p in policies.items() if not isinstance(p, str))
        if bad:
            raise ValueError(f'the CPU sampler has no table policies (shuttle, turning bias): {bad}')
        from project7_retention.training.sampler import OnlineSource
        sources['cpu'] = lambda: OnlineSource(worlds, nets, B, PT, a.workers, a.prefetch, pin=a.device == 'cuda',
                                              policies=policies)
    device = torch.device(a.device)
    cuda = device.type == 'cuda'
    sync = torch.cuda.synchronize if cuda else (lambda: None)
    set_tf32(tf32)
    if 'gpu' in a.sampler:
        from project7_retention.training.gpu_sampler import GpuSource
        sources['gpu'] = lambda: GpuSource(worlds, nets, B, PT, device, policies=policies, chunk=a.chunk,
                                           workers=a.workers)
    cols_np = lay.loss_mask
    cols = None if cols_np is None else ens.loss_columns(torch.as_tensor(cols_np)).to(device)
    models = [train.build_net(lay.obs_dim, lay.act_dim, k, H, s, device, 2, PT) for _, s in nets]
    torch.manual_seed(r3.TRAIN_STREAM)
    weights = torch.zeros(S, device=device)
    first = sources[a.sampler[0]]()
    obs, act, room = first.get(0, device)
    Tlen = act.shape[2]
    state, nm, nr, aidx = train.draw_noise(S, B, Tlen, A, k, H, device)
    for i, m in enumerate(models):
        m.eval()
        with torch.no_grad():
            m(obs[i], act[i], aidx, state[i], nm[i], nr[i])
        m.train()
    params, _ = stack_module_state(models)
    buffers = dict(models[0].named_buffers())
    base = copy.deepcopy(models[0]).train()
    leaves = {kk: v.detach().requires_grad_(kk in r3.TRAINABLE) for kk, v in params.items()}
    core = {kk.removeprefix('core.'): v for kk, v in leaves.items() if kk.startswith('core.')}
    opt = ens.stacked_rmsprop(core, batch_size=B)
    opt.add_param_group(dict(params=[leaves['head.weight'], leaves['head.bias']],
                             lr=ens.GLOBAL_LR * H ** -0.5, weight_decay=0.0))
    gfn = train.make_grad_fn(base, buffers, cols, None)
    if a.compile != 'none':
        gfn = torch.compile(gfn, mode=a.compile)

    def step(src, b):
        obs, act, room = src.get(b, device)
        state, nm, nr, aidx = train.draw_noise(S, B, Tlen, A, k, H, device)
        if a.compile == 'reduce-overhead':
            torch.compiler.cudagraph_mark_step_begin()
        grads, (tot, (pl, rl, acc)) = gfn(leaves, obs, act, room, weights, state, nm, nr, aidx)
        grads = {kk: grads[kk].clone() for kk in r3.TRAINABLE}
        ens.clip_per_slice(grads, max_norm=1.0, keys=r3.TRAINABLE)
        opt.zero_grad(set_to_none=True)
        ens.apply_grads(leaves, grads, keys=r3.TRAINABLE)
        opt.step()
        return pl

    rows, first_step_s = [], None
    for name in a.sampler:
        src = first if name == a.sampler[0] else sources[name]()
        t0 = time.perf_counter()
        b = 1
        for _ in range(a.warmup):
            step(src, b)
            b += 1
        sync()
        if first_step_s is None:
            first_step_s = time.perf_counter() - t0
        losses = []
        t0 = time.perf_counter()
        for _ in range(a.steps):
            losses.append(step(src, b))
            b += 1
        sync()
        sec = time.perf_counter() - t0
        t1 = time.perf_counter()
        for _ in range(a.steps):
            src.get(b, device)
            b += 1
        sync()
        sec_src = time.perf_counter() - t1
        src.close()
        rows.append(dict(S=S, tf32=tf32, sampler=name, compile=a.compile, steps=a.steps,
                         network_updates_per_s=round(S * a.steps / sec, 2), ms_per_step=round(sec / a.steps * 1000, 3),
                         sampler_only_ms_per_batch=round(sec_src / a.steps * 1000, 3),
                         peak_gb=round(torch.cuda.max_memory_allocated() / 1e9, 3) if cuda else None,
                         first_step_s=round(first_step_s, 1),
                         mean_pred_loss=float(torch.stack(losses).detach().mean()),
                         gpu=torch.cuda.get_device_name(0) if cuda else 'cpu', torch=torch.__version__, tags=tags))
        print(json.dumps(rows[-1]), flush=True)
    return rows


def parser():
    ap = argparse.ArgumentParser()
    ap.add_argument('--predictions', required=True)
    ap.add_argument('--tags', nargs='+', required=True, help='worlds of one input shape, cycled over the networks')
    ap.add_argument('--S', type=int, nargs='+', default=[25, 50, 100])
    ap.add_argument('--sampler', nargs='+', default=['cpu', 'gpu'], choices=['cpu', 'gpu'])
    ap.add_argument('--tf32', nargs='+', default=['on', 'off'], choices=['on', 'off'])
    ap.add_argument('--steps', type=int, default=300)
    ap.add_argument('--warmup', type=int, default=50)
    ap.add_argument('--compile', default='reduce-overhead', choices=['none', 'default', 'reduce-overhead'])
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--prefetch', type=int, default=4)
    ap.add_argument('--chunk', type=int, default=16)
    ap.add_argument('--k', type=int, default=5)
    ap.add_argument('--hidden', type=int, default=500)
    ap.add_argument('--batch-size', type=int, default=8)
    ap.add_argument('--path-len', type=int, default=200)
    ap.add_argument('--anchors', type=int, default=32)
    ap.add_argument('--device', default='cuda', help='cuda; cpu only for a smoke test of this script')
    ap.add_argument('--out', required=True)
    ap.add_argument('--one', default=None, help=argparse.SUPPRESS)       # child: "S,tf32"
    return ap


def main():
    a = parser().parse_args()
    out = Path(a.out)
    if a.one:
        S, tf = a.one.split(',')
        rows = run_setting(a, int(S), tf == 'on')
        json.dump(rows, open(out / f'S{S}_tf32{tf}.json', 'w'), indent=1)
        return
    out.mkdir(parents=True, exist_ok=False)
    rows = []
    for S in a.S:
        for tf in a.tf32:
            cmd = [sys.executable, '-m', 'project7_retention.training.bench_throughput', *sys.argv[1:], '--one', f'{S},{tf}']
            with open(out / f'S{S}_tf32{tf}.log', 'w') as log:
                rc = subprocess.call(cmd, stdout=log, stderr=subprocess.STDOUT)
            f = out / f'S{S}_tf32{tf}.json'
            if rc == 0 and f.exists():
                rows += json.load(open(f))
            else:
                rows.append(dict(S=S, tf32=tf == 'on', error=f'exit {rc}; see S{S}_tf32{tf}.log'))
            print(json.dumps(rows[-1]), flush=True)
            json.dump(rows, open(out / 'summary.json', 'w'), indent=1)
    print('DONE', out / 'summary.json', flush=True)


if __name__ == '__main__':
    main()
