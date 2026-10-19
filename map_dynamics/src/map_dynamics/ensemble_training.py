"""Train many torus_study jobs as one batched ensemble on one GPU.

Separate processes share an L4 by time slicing; measured aggregate throughput
was 4.54 epochs/s with one process and 10.86 with six (fidelity_v4b profile).
Here K models with the same rollout mode are stacked with torch.func and run
through the legacy cell code in the same kernels (vmap of functional_call), so
the pinned pRNN_th and LayerNormRNNCellEager code is unchanged.

Equivalence to run_job, per model: same initialization (PriorPredictor seeded by
the job seed), one trajectory per state per epoch under the legacy policy, a
random permutation into batches of batch_size, forecast_loss, gradient clipping
at norm 1 over that model's trainable parameters, and Adam. Adam is elementwise,
so one Adam over stacked parameters equals one Adam per model. Echo models train
only the readout: frozen parameters receive zero gradient, so Adam leaves them
unchanged. Trajectories come from a torch generator on the device, not the numpy
stream of make_bank; the distribution is the same, the draws differ.
tests/test_ensemble_training.py checks the update against independent training.

Memory: states K x S x T x 8 bytes (24 x 1296 x 64: 16 MB); one batch of views
K x batch x T x 147 x 4 bytes (24 x 256 x 64 x 147: 231 MB); activations for
backward about K x batch x 89 steps x width x 4 x ~6 tensors (24 x 256 x 89 x 500
x 24 bytes: 6.6 GB at K = 24). Use K <= 24 on a 24 GB L4.
"""
from __future__ import annotations

import copy

import numpy as np
import torch
from torch import nn
from torch.func import functional_call, stack_module_state, vmap

from map_dynamics.torus_study import forecast_loss


class TrajectorySampler:
    """Device-resident worlds (one per model, equal state counts) and make_bank-equivalent sampling."""

    def __init__(self, worlds, probabilities, device, withhold_heading=None):
        sizes = {len(w.states) for w in worlds}
        if len(sizes) != 1:
            raise ValueError('Ensemble worlds must have equal state counts')
        self.S = sizes.pop()
        as_tensor = lambda name, dtype: torch.stack([torch.as_tensor(getattr(w, name), dtype=dtype) for w in worlds]).to(device)
        self.next = as_tensor('next', torch.long)                              # (K, S, 4)
        self.views = as_tensor('views', torch.float32)                         # (K, S, 147)
        self.xy = torch.stack([torch.as_tensor(w.states[:, :2]) for w in worlds]).to(device)
        self.heading = torch.stack([torch.as_tensor(w.states[:, 2]) for w in worlds]).to(device)
        self.probabilities = torch.as_tensor(probabilities, dtype=torch.float32, device=device)
        withheld = [False] * len(worlds) if withhold_heading is None else list(withhold_heading)
        self.heading_shown = torch.tensor([0.0 if w else 1.0 for w in withheld], device=device).view(-1, 1, 1, 1)
        self.device = device

    def sample(self, frames, generator, mask=0.0):
        """States (K, S, T), motion (K, S, T, 10), visible (K, S, T); one trajectory starts at each state."""
        K, S = self.next.shape[:2]
        actions = torch.multinomial(self.probabilities, K * S * (frames - 1), replacement=True,
                                    generator=generator).view(K, S, frames - 1)
        states = torch.empty(K, S, frames, dtype=torch.long, device=self.device)
        states[:, :, 0] = torch.arange(S, device=self.device)
        motion = torch.zeros(K, S, frames, 10, device=self.device)
        rows = torch.arange(K, device=self.device)[:, None]
        for t in range(1, frames):
            states[:, :, t] = self.next[rows, states[:, :, t - 1], actions[:, :, t - 1]]
            step = self.xy[rows, states[:, :, t]] - self.xy[rows, states[:, :, t - 1]]
            motion[:, :, t, 0] = step.abs().sum(-1).float()
            motion[:, :, t, 5:9] = nn.functional.one_hot(actions[:, :, t - 1], 4).float()
        heading = self.heading[rows[:, :, None], states]
        motion[..., 1:5] = nn.functional.one_hot(heading, 4).float() * self.heading_shown
        visible = torch.rand(K, S, frames, generator=generator, device=self.device) >= mask
        visible[:, :, 0] = True
        return states, motion, visible

    def views_of(self, states):
        """Views (K, B, T, 147) of states (K, B, T)."""
        K = states.shape[0]
        return self.views[torch.arange(K, device=self.device)[:, None, None], states]


class _Loss(nn.Module):
    def __init__(self, model, anchors):
        super().__init__()
        self.model, self.anchors = model, tuple(anchors)

    def forward(self, obs, motion, visible):
        return forecast_loss(self.model, obs, motion, self.anchors, visible)


class Ensemble:
    """K PriorPredictor models stacked for one batched forward and backward.

    trainable[k] is 'full' (every parameter with requires_grad in the base model)
    or 'echo' (readout only, native.outlayer). The legacy model aliases parameters
    (native.W_out is outlayer[0].weight), so the readout is found by identity, as
    in run_job, and state dicts are rebuilt through a template model.
    """

    def __init__(self, models, trainable, anchors, learning_rate, max_norm=1.0):
        futures = {m.future for m in models}
        if len(futures) != 1:
            raise ValueError('Ensemble models must share the rollout mode')
        self.K = len(models)
        wrappers = [_Loss(m, anchors) for m in models]
        params, buffers = stack_module_state(wrappers)
        # A real copy, not 'meta': Module.to breaks the legacy parameter aliases, and
        # functional_call needs them tied to substitute every alias name.
        self.base = copy.deepcopy(wrappers[0])
        names = [n for n, p in wrappers[0].named_parameters() if p.requires_grad]
        readout = {id(p) for p in models[0].native.outlayer.parameters()}
        is_readout = {n: id(p) in readout for n, p in wrappers[0].named_parameters()}
        self.params = {n: params[n].detach().clone().requires_grad_(n in names) for n in params}
        self.buffers = buffers
        self.train_mask = {}
        for n in names:
            keep = torch.tensor([mode == 'full' or is_readout[n] for mode in trainable],
                                device=self.params[n].device, dtype=self.params[n].dtype)
            self.train_mask[n] = keep.view(-1, *[1] * (self.params[n].dim() - 1))
        self.optimizer = torch.optim.Adam([self.params[n] for n in names], lr=learning_rate)
        self.names, self.max_norm = names, max_norm

        def loss(params, buffers, obs, motion, visible):
            return functional_call(self.base, (params, buffers), (obs, motion, visible))
        self._losses = vmap(loss, in_dims=(0, 0, 0, 0, 0))

    def step(self, obs, motion, visible):
        """One update of every model; returns the (K,) batch losses."""
        self.optimizer.zero_grad(set_to_none=True)
        losses = self._losses(self.params, self.buffers, obs, motion, visible.float())
        losses.sum().backward()
        squared = torch.zeros(self.K, device=losses.device)
        for n in self.names:
            p = self.params[n]
            if p.grad is None:
                p.grad = torch.zeros_like(p)
            p.grad.mul_(self.train_mask[n])
            squared += p.grad.pow(2).flatten(1).sum(1)
        norm = squared.sqrt()
        if not torch.isfinite(norm).all():
            raise FloatingPointError('Nonfinite gradient norm')
        coefficient = (self.max_norm / (norm + 1e-6)).clamp(max=1.0)          # clip_grad_norm_ rule
        for n in self.names:
            self.params[n].grad.mul_(coefficient.view(-1, *[1] * (self.params[n].dim() - 1)))
        self.optimizer.step()
        return losses.detach()

    @torch.no_grad()
    def load_into(self, model, k):
        """Copy model k's parameters and buffers into a PriorPredictor of the same shape; return it."""
        for n, p in model.named_parameters():
            p.copy_(self.params['model.' + n][k])
        for n, b in model.named_buffers():
            if 'model.' + n in self.buffers:                 # skips index caches the legacy model builds lazily
                b.copy_(self.buffers['model.' + n][k])
        return model

    def state_dict(self, k, template):
        """Model k's full state dict (every aliased key), built through `template`."""
        return {n: v.detach().clone() for n, v in self.load_into(template, k).state_dict().items()}

    def optimizer_state(self, k):
        """Model k's Adam moments, keyed by PriorPredictor parameter name."""
        out = {}
        for n, p in zip(self.names, self.optimizer.param_groups[0]['params']):
            state = self.optimizer.state.get(p, {})
            out[n[len('model.'):]] = {key: (v[k].detach().clone() if torch.is_tensor(v) and v.dim() else v)
                                      for key, v in state.items()}
        return out


def train_epoch(ensemble, sampler, frames, batch_size, generator, mask=0.0):
    """One epoch for every model: fresh trajectories, own permutation, equal batch sizes."""
    states, motion, visible = sampler.sample(frames, generator, mask)
    K, S = states.shape[:2]
    order = torch.argsort(torch.rand(K, S, generator=generator, device=states.device), dim=1)
    rows = torch.arange(K, device=states.device)[:, None]
    total = torch.zeros(K, device=states.device)
    for index in order.split(batch_size, dim=1):
        batch_states = states[rows, index]
        obs = sampler.views_of(batch_states)
        losses = ensemble.step(obs, motion[rows, index], visible[rows, index])
        total += losses * index.shape[1]
    values = (total / S).cpu().numpy()
    if not np.isfinite(values).all():
        raise FloatingPointError('Nonfinite training loss')
    return values


def run_group(legacy, config, group, worlds, output, device, deadline, seed):
    """Train jobs of one rollout mode as an ensemble; write run_job's files for each job.

    Files per job: job.json, checkpoint_XXX.npz (evaluation recording), weights_XXX.pt
    when config['save_weights'], final.pt (model, that model's Adam moments, the shared
    generator state) and learning.json. Returns one status row per job. A deadline
    censors the whole group.
    """
    import json
    import time
    from pathlib import Path

    from map_dynamics.torus_study import PriorPredictor, evaluation_bank, policy, record, world_key

    probabilities = policy(legacy)
    training = config['training']
    anchors = tuple(config['anchors'])
    phases = {job['phase'] for job in group}
    masks = {job.get('mask', 0.0) for job in group}
    if len(phases) != 1 or len(masks) != 1:
        raise ValueError('An ensemble group needs one phase and one mask')
    mask = masks.pop()
    epochs = training['source_epochs'] if phases.pop() == 'source' else training['target_epochs']
    models, folders = [], []
    for job in group:
        model = PriorPredictor(legacy, job['prior'], config['width'], job['seed'], config['horizon'],
                               future=job.get('future', 'withheld'))
        if job['parent'] is not None:
            parent = torch.load(Path(output) / 'jobs' / job['parent'] / 'final.pt', map_location='cpu')
            model.load_state_dict(parent['model'])
        models.append(model.to(device))
        folder = Path(output) / 'jobs' / job['id']
        folder.mkdir(parents=True, exist_ok=False)
        written = {**job, 'future': model.future, 'train': job.get('train', 'full'), 'heading': job.get('heading', 'given'),
                   'trainer': 'ensemble', 'ensemble_size': len(group), 'ensemble_seed': seed}
        (folder / 'job.json').write_text(json.dumps(written, indent=2) + '\n')
        folders.append(folder)
    ensemble = Ensemble(models, [job.get('train', 'full') for job in group], anchors, training['learning_rate'])
    sampler = TrajectorySampler([worlds[world_key(job)] for job in group], probabilities, device,
                                [job.get('heading', 'given') == 'withheld' for job in group])
    generator = torch.Generator(device=device).manual_seed(seed)
    banks = {}
    eval_key = lambda job: (world_key(job), job.get('heading', 'given'))
    for job in group:
        if eval_key(job) not in banks:
            banks[eval_key(job)] = evaluation_bank(worlds[world_key(job)], probabilities, config, mask,
                                                   job.get('heading', 'given'))
    templates = [PriorPredictor(legacy, job['prior'], config['width'], job['seed'], config['horizon'],
                                future=job.get('future', 'withheld')).to(device) for job in group]
    checkpoints = set(config['checkpoint_epochs'])
    losses = []
    start = time.monotonic()
    for epoch in range(epochs + 1):
        if epoch in checkpoints:
            for k, job in enumerate(group):
                model = ensemble.load_into(templates[k], k)
                recording = record(model, banks[eval_key(job)], anchors)
                np.savez_compressed(folders[k] / f'checkpoint_{epoch:03d}.npz', activity=recording['activity'],
                                    phase=np.zeros(0) if recording['phase'] is None else recording['phase'],
                                    states=recording['states'], loss=recording['loss'])
                if config.get('save_weights', False):
                    torch.save(model.state_dict(), folders[k] / f'weights_{epoch:03d}.pt')
        if epoch == epochs:
            break
        if time.time() >= deadline - 120:
            raise TimeoutError('Allocation deadline; group censored')
        losses.append(train_epoch(ensemble, sampler, config['frames'], training['batch_size'], generator, mask))
    seconds = time.monotonic() - start
    rows = []
    for k, job in enumerate(group):
        model = ensemble.load_into(templates[k], k)
        if job['phase'] == 'transfer':
            source_key = (job.get('objects', 's1'), config['source'])
            recording = record(model, evaluation_bank(worlds[source_key], probabilities, config, mask,
                                                      job.get('heading', 'given')), anchors)
            np.savez_compressed(folders[k] / 'return_source.npz', activity=recording['activity'],
                                phase=np.zeros(0) if recording['phase'] is None else recording['phase'],
                                states=recording['states'], loss=recording['loss'])
        torch.save({'model': model.state_dict(), 'optimizer': ensemble.optimizer_state(k),
                    'generator': generator.get_state(), 'job': job}, folders[k] / 'final.pt')
        curve = [float(epoch_losses[k]) for epoch_losses in losses]
        (folders[k] / 'learning.json').write_text(json.dumps({'loss': curve, 'seconds': seconds}, indent=2) + '\n')
        rows.append({'id': job['id'], 'status': 'completed', 'seconds': seconds,
                     'final_loss': curve[-1] if curve else None, 'trainer': 'ensemble', 'ensemble_size': len(group)})
    return rows


def groups(jobs, size):
    """Ready jobs split by rollout mode, phase and mask into groups of at most `size`, in job order."""
    keyed = {}
    for job in jobs:
        keyed.setdefault((job.get('future', 'withheld'), job['phase'], job.get('mask', 0.0)), []).append(job)
    return [members[i:i + size] for members in keyed.values() for i in range(0, len(members), size)]
