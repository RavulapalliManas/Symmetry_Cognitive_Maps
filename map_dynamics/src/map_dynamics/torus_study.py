"""Torus-prior predictive learners moved between topology arenas.

Protocol: configs/protocols/torus_anchoring_A10G.yaml. The pinned pRNN_th cell
receives 8 extra input channels. They carry the prior state: zero (none), an
unbounded plane, one torus or two tori, each built from the first view and the
integrated self-motion signal. Future inputs, prior channels included, are zero
during rollout. Analysis uses place_criteria.py and torus_anchoring.py.

Peak memory: one bank of n_states x 64 x (147 + 10) x 4 bytes (open: 52 MB);
one model of width 500; one evaluation recording of 256 x 64 x 500 x 2 bytes
(16 MB) per checkpoint. Analysis maps are n_cells x width x 8 bytes (1.3 MB).
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn

from map_dynamics.topology_arenas import GROUPS, TopologyArena, sham_mask

PRIORS = ('none', 'plane', 'torus', 'torus2')
PRIOR_CHANNELS = 8
UNIT = np.array([[1., 0.], [0., 1.], [-1., 0.], [0., -1.]], dtype=np.float32)  # MiniGrid E, S, W, N
MODULE_RATIO = 1.42


def build_world(legacy, layout, group='topology', objects='s1'):
    """States (x, y, heading), legal transitions for actions 0-3, and views in [0, 1]."""
    env = legacy.arenas.PixelObsWrapper(TopologyArena(layout, objects, group), tile_size=1)
    env.reset(seed=0)
    inner = env.unwrapped
    cells = [tuple(c) for c in np.argwhere(inner.passable)]
    states = np.array([(x, y, h) for x, y in cells for h in range(4)], dtype=np.int64)
    index = {tuple(s): i for i, s in enumerate(states)}
    transition = np.empty((len(states), 4), dtype=np.int64)
    views = np.empty((len(states), 147), dtype=np.float32)
    try:
        for i, (x, y, h) in enumerate(states):
            inner.agent_pos, inner.agent_dir = np.array([x, y]), int(h)
            views[i] = env.observation(inner.gen_obs())['image'].reshape(-1).astype(np.float32) / 255
            for action in range(4):
                inner.agent_pos, inner.agent_dir = np.array([x, y]), int(h)
                inner.step(action)
                transition[i, action] = index[(int(inner.agent_pos[0]), int(inner.agent_pos[1]), int(inner.agent_dir))]
    finally:
        env.close()
    cell_index = {c: i for i, c in enumerate(cells)}
    return SimpleNamespace(layout=layout, objects=objects, states=states, next=transition, views=views, cells=cells,
                           cell_of_state=np.array([cell_index[(x, y)] for x, y, _ in states]),
                           sham=sham_mask(layout))


def policy(legacy):
    p = np.asarray(legacy.arenas.PAPER_ACTION_PROBS[:4], dtype=float)
    return p / p.sum()


def make_bank(world, probabilities, seed, *, frames=64, starts=None, mask=0.0):
    """Independent trajectories under the fixed action policy; motion holds agent-visible signals.

    `visible` marks input frames whose view is shown; hidden frames enter the model
    as a zero view. Frame 0 is always visible. Targets always use the true views.
    """
    rng = np.random.default_rng(seed)
    starts = np.arange(len(world.states)) if starts is None else np.asarray(starts)
    n = len(starts)
    states = np.empty((n, frames), dtype=np.int64)
    states[:, 0] = starts
    actions = rng.choice(4, size=(n, frames - 1), p=probabilities)
    motion = np.zeros((n, frames, 10), dtype=np.float32)
    for t in range(1, frames):
        states[:, t] = world.next[states[:, t - 1], actions[:, t - 1]]
        step = world.states[states[:, t], :2] - world.states[states[:, t - 1], :2]
        motion[:, t, 0] = np.abs(step).sum(1)
        motion[np.arange(n), t, 5 + actions[:, t - 1]] = 1
    motion[:, :, 1:5] = np.eye(4, dtype=np.float32)[world.states[states, 2]]
    visible = np.random.default_rng(seed + 9_000_000).random((n, frames)) >= mask
    visible[:, 0] = True
    return {'states': states, 'obs': world.views[states], 'motion': motion, 'visible': visible}


def withhold_heading(bank):
    """Zero the allocentric heading channels (motion 1-4). Turns stay known through the action
    one-hot (motion 5-8), so heading must be integrated; observer_bounds heading=False matches."""
    motion = bank['motion'].copy()
    motion[..., 1:5] = 0
    return {**bank, 'motion': motion}


class PriorPredictor(nn.Module):
    """pRNN_th with a prior state appended to the motion input."""

    def __init__(self, legacy, prior, width, seed, horizon=5, future='withheld'):
        super().__init__()
        if prior not in PRIORS:
            raise ValueError(f'Unknown prior {prior}')
        if future not in ('withheld', 'given'):
            raise ValueError("future must be 'withheld' or 'given'")
        self.future = future
        torch.manual_seed(seed)
        self.prior, self.width, self.horizon = prior, width, horizon
        self.native = legacy.architectures.pRNN_th(
            obs_size=147, act_size=10 + PRIOR_CHANNELS, hidden_size=width, k=horizon, trunc=200,
            dropp=0, cell=legacy.cells.LayerNormRNNCellEager)
        self.encoder = nn.Linear(147, 8)
        angle = torch.rand(()) * 2 * np.pi
        rotation = torch.tensor([[torch.cos(angle), -torch.sin(angle)], [torch.sin(angle), torch.cos(angle)]])
        base = rotation / 6.0
        self.velocity = nn.Parameter(torch.stack([base, base / MODULE_RATIO]))

    def prior_state(self, obs, motion):
        """Prior channels (B, T, 8) and the explicit phases (B, T, 2 * modules) or None."""
        heading = motion[..., 1:5] @ torch.as_tensor(UNIT, device=motion.device)
        displacement = torch.cumsum(motion[..., :1] * heading, dim=1)
        displacement = displacement - displacement[:, :1]
        code = self.encoder(obs[:, 0])
        batch, frames = obs.shape[:2]
        channels = obs.new_zeros(batch, frames, PRIOR_CHANNELS)
        if self.prior == 'none':
            return channels, None
        if self.prior == 'plane':
            position = code[:, None, :2] + displacement @ self.velocity[0].T
            channels[..., :2] = position
            return channels, position
        modules = 1 if self.prior == 'torus' else 2
        phases = []
        for m in range(modules):
            pair = code[:, 4 * m:4 * m + 4].reshape(batch, 2, 2)
            start = torch.atan2(pair[..., 1], pair[..., 0]) / (2 * np.pi)
            phases.append(torch.remainder(start[:, None, :] + displacement @ self.velocity[m].T, 1.0))
        phase = torch.cat(phases, dim=-1)
        angle = 2 * np.pi * phase
        channels[..., :4 * modules] = torch.cat([torch.cos(angle), torch.sin(angle)], dim=-1)
        return channels, phase

    def forward_states(self, obs, motion):
        prior, phase = self.prior_state(obs, motion)
        signals = torch.cat([motion, prior], dim=-1)
        zeros = obs.new_zeros(len(obs), obs.shape[1], self.width)
        start = obs.new_zeros(len(obs), self.width)
        activity = self.native._forward_main_trajectory(obs, signals, state=start, noise_main=zeros)
        return activity, phase

    def forecast(self, obs, motion, anchors):
        """Predictions (B, anchors, horizon, 147) of the views at anchor + 1 .. anchor + horizon.

        withheld: rollout inputs are zero (v1, v2). given: the legacy pRNN_th rollout
        (_rollout_from_anchors), whose step k receives a zero view and the movement
        signals of frame anchor + k, as in Levenstein et al. (2024).
        """
        if self.future == 'given':
            frames = max(anchors) + self.horizon + 1
            prior, _ = self.prior_state(obs[:, :frames], motion[:, :frames])
            signals = torch.cat([motion[:, :frames], prior], dim=-1)
            activity, _ = self.forward_states(obs[:, :frames], motion[:, :frames])
            index = torch.as_tensor(list(anchors), device=obs.device)
            rollout = self.native._rollout_from_anchors(activity, signals, index)
            return rollout[:, 1:].permute(0, 2, 1, 3)
        activity, _ = self.forward_states(obs[:, :max(anchors) + 1], motion[:, :max(anchors) + 1])
        hidden = activity[:, list(anchors)].reshape(-1, self.width)
        blank = obs.new_zeros(len(hidden), 147 + 10 + PRIOR_CHANNELS)
        predictions = []
        for _ in range(self.horizon):
            hidden, _ = self.native.rnn.cell(blank, torch.zeros_like(hidden), (hidden, 0))
            predictions.append(self.native.outlayer(hidden).reshape(len(obs), len(anchors), 147))
        return torch.stack(predictions, dim=2)


def forecast_loss(model, obs, motion, anchors, visible=None):
    shown = obs if visible is None else obs * visible[..., None]
    prediction = model.forecast(shown, motion, anchors)
    target = torch.stack([obs[:, a + 1:a + model.horizon + 1] for a in anchors], dim=1)
    return (prediction - target).square().mean()


def train_epoch(model, optimizer, bank, batch_size, anchors, seed):
    model.train()
    device = next(model.parameters()).device
    obs = torch.from_numpy(bank['obs']).to(device)
    motion = torch.from_numpy(bank['motion']).to(device)
    visible = torch.from_numpy(bank['visible'].astype(np.float32)).to(device)
    order = torch.randperm(len(obs), generator=torch.Generator().manual_seed(seed)).to(device)
    total = 0.0
    for index in order.split(batch_size):
        optimizer.zero_grad(set_to_none=True)
        loss = forecast_loss(model, obs[index], motion[index], anchors, visible[index])
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
        total += float(loss.detach()) * len(index)
    value = total / len(obs)
    if not np.isfinite(value):
        raise FloatingPointError('Nonfinite training loss')
    return value


@torch.no_grad()
def record(model, bank, anchors):
    """Evaluation loss, activity at every frame (float16), and explicit phases."""
    model.eval()
    device = next(model.parameters()).device
    obs = torch.from_numpy(bank['obs']).to(device)
    motion = torch.from_numpy(bank['motion']).to(device)
    visible = torch.from_numpy(bank['visible'].astype(np.float32)).to(device)
    activity, phase = model.forward_states(obs * visible[..., None], motion)
    loss = float(forecast_loss(model, obs, motion, anchors, visible))
    return {'loss': loss, 'activity': activity.cpu().numpy().astype(np.float16),
            'phase': None if phase is None else phase.cpu().numpy().astype(np.float32),
            'states': bank['states']}


def ring_loop_cells(world):
    """Passable cells on the corridor centre loop of the ring layouts, in angular order."""
    loop = [(x, y) for x, y in world.cells if max(abs(x - 9.5), abs(y - 9.5)) == 6.5]
    return sorted(loop, key=lambda c: np.arctan2(c[1] - 9.5, c[0] - 9.5))


def analyze(world, recording, rng, *, place_shuffles=100, min_shift=16):
    """Checkpoint summary: loss, place units, rate maps, anchoring fit and winding."""
    from map_dynamics.place_criteria import classify_place_units
    from map_dynamics.torus_anchoring import fit_anchoring, winding
    states = recording['states']
    activity = recording['activity'].astype(np.float32)
    n_traj, frames, width = activity.shape
    cells = world.cell_of_state[states].ravel()
    flat = activity.reshape(-1, width)
    trajectory = np.repeat(np.arange(n_traj), frames)
    place = classify_place_units(cells, flat, trajectory, len(world.cells), rng,
                                 n_shuffles=place_shuffles, min_shift=min_shift)
    counts = np.bincount(cells, minlength=len(world.cells))
    maps = np.zeros((len(world.cells), width))
    np.add.at(maps, cells, flat)
    maps /= np.maximum(counts, 1)[:, None]
    summary = {'loss': recording['loss'], 'place_fraction': float(place['place'].mean()),
               'place_units': int(place['place'].sum()), 'min_visits': place['min_visits'],
               'visited_cells': place['visited_cells'],
               'median_information': float(np.median(place['information']))}
    if recording['phase'] is not None and recording['phase'].shape[-1] >= 2 and np.all(recording['phase'] >= 0):
        phase = recording['phase'].reshape(-1, recording['phase'].shape[-1])
        position = world.states[states.ravel(), :2].astype(float)
        fits = []
        for m in range(phase.shape[1] // 2):
            L, offset, residual = fit_anchoring(position, phase[:, 2 * m:2 * m + 2] % 1.0, rng)
            fit = {'L': L.tolist(), 'offset': offset.tolist(), 'residual': residual}
            if world.layout in ('ring', 'sham_ring'):
                loop = ring_loop_cells(world)
                cell_phase = np.full((len(world.cells), 2), np.nan)
                index = world.cell_of_state[states.ravel()]
                for c in np.unique(index):
                    angles = 2 * np.pi * phase[index == c, 2 * m:2 * m + 2]
                    cell_phase[c] = (np.angle(np.exp(1j * angles).mean(0)) / (2 * np.pi)) % 1.0
                order = [world.cells.index(c) for c in loop]
                path = cell_phase[order + order[:1]]
                fit['winding'] = None if np.isnan(path).any() else winding(path).tolist()
            fits.append(fit)
        summary['anchoring'] = fits
    return summary, maps.astype(np.float32)


def jobs(config):
    """Every job with its parent, in the protocol's priority order."""
    if 'conditions' in config:
        return conditioned_jobs(config)
    out = []
    targets = config['targets']

    def family(prior, seed):
        source = f'{prior}-s{seed}-source'
        out.append({'id': source, 'prior': prior, 'seed': seed, 'phase': 'source',
                    'layout': config['source'], 'parent': None})
        for target in targets:
            out.append({'id': f'{prior}-s{seed}-transfer-{target}', 'prior': prior, 'seed': seed,
                        'phase': 'transfer', 'layout': target, 'parent': source})

    for seed in config['seeds']:
        for prior in ('none', 'torus'):
            family(prior, seed)
    for seed in config['seeds']:
        family('plane', seed)
    for seed in config['seeds']:
        for prior in ('none', 'torus'):
            for target in ('ring', 'sham_ring', 'cut_ring'):
                out.append({'id': f'{prior}-s{seed}-scratch-{target}', 'prior': prior, 'seed': seed,
                            'phase': 'scratch', 'layout': target, 'parent': None})
    for seed in config['seeds']:
        family('torus2', seed)
    return out


def condition_tag(condition):
    """objects-mNN, then -given or -withheld and -echo when the condition sets them."""
    tag = f"{condition['objects']}-m{int(round(100 * condition['mask'])):02d}"
    if 'future' in condition:
        tag += f"-{condition['future']}"
    if condition.get('train', 'full') != 'full':
        tag += f"-{condition['train']}"
    if condition.get('heading', 'given') != 'given':
        tag += '-nohd'
    return tag


def conditioned_jobs(config):
    """Version 2: for each condition, prior and seed, one source job then its transfers.

    A condition may also set `future` (withheld or given; default withheld),
    `train` (full, or echo: the cell is frozen and only the readout trains) and
    `heading` (given, or withheld: motion channels 1-4 are zero).
    """
    out = []
    for condition in config['conditions']:
        for seed in config['seeds']:
            for prior in config['priors']:
                tag = condition_tag(condition)
                source = f'{prior}-{tag}-s{seed}-source'
                common = {'prior': prior, 'seed': seed, 'objects': condition['objects'], 'mask': condition['mask'],
                          'future': condition.get('future', 'withheld'), 'train': condition.get('train', 'full'),
                          'heading': condition.get('heading', 'given'), 'tag': tag}
                out.append({'id': source, **common, 'phase': 'source', 'layout': config['source'], 'parent': None})
                for target in config['targets']:
                    out.append({'id': f'{prior}-{tag}-s{seed}-transfer-{target}', **common, 'phase': 'transfer',
                                'layout': target, 'parent': source})
    return out


def world_key(job):
    return (job.get('objects', 's1'), job['layout'])


def evaluation_bank(world, probabilities, config, mask=0.0, heading='given'):
    """Fixed evaluation trajectories per layout; the seed depends on the layout name only."""
    layout_index = GROUPS[config['group']].index(world.layout)
    seed = config['evaluation']['bank_seed'] + 1000 * layout_index
    n = config['evaluation']['trajectories']
    starts = np.random.default_rng(seed).choice(len(world.states), n, replace=len(world.states) < n)
    bank = make_bank(world, probabilities, seed + 1, frames=config['frames'], starts=starts, mask=mask)
    return withhold_heading(bank) if heading == 'withheld' else bank


def run_job(legacy, config, job, worlds, output, device, deadline):
    """Train one job with checkpoint recordings; save complete state at the end.

    job['future'] (default withheld) selects the rollout and is written to job.json
    from the built model, so the record cannot disagree with what trained.
    job['train'] = 'echo' freezes every parameter except the readout: an echo-state
    baseline whose random cell supplies the only memory. Weights are saved at every
    checkpoint when config['save_weights'] is true (about 1.4 MB each at width 500).
    """
    destination = Path(output) / 'jobs' / job['id']
    destination.mkdir(parents=True, exist_ok=False)
    world = worlds[world_key(job)]
    mask = job.get('mask', 0.0)
    probabilities = policy(legacy)
    training = config['training']
    anchors = tuple(config['anchors'])
    model = PriorPredictor(legacy, job['prior'], config['width'], job['seed'], config['horizon'],
                           future=job.get('future', 'withheld')).to(device)
    job = {**job, 'future': model.future, 'train': job.get('train', 'full'), 'heading': job.get('heading', 'given')}
    if job['heading'] not in ('given', 'withheld'):
        raise ValueError(f"Unknown heading mode {job['heading']}")
    (destination / 'job.json').write_text(json.dumps(job, indent=2) + '\n')
    if job['parent'] is not None:
        parent = torch.load(Path(output) / 'jobs' / job['parent'] / 'final.pt', map_location=device)
        model.load_state_dict(parent['model'])
    if job['train'] == 'echo':
        trained = list(model.native.outlayer.parameters())
        for parameter in model.parameters():
            parameter.requires_grad_(any(parameter is p for p in trained))
    elif job['train'] != 'full':
        raise ValueError(f"Unknown train mode {job['train']}")
    optimizer = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=training['learning_rate'])
    epochs = training['source_epochs'] if job['phase'] == 'source' else training['target_epochs']
    eval_bank = evaluation_bank(world, probabilities, config, mask, job['heading'])
    checkpoints = set(config['checkpoint_epochs'])
    losses = []
    start = time.monotonic()
    for epoch in range(epochs + 1):
        if epoch in checkpoints:
            recording = record(model, eval_bank, anchors)
            np.savez_compressed(destination / f'checkpoint_{epoch:03d}.npz', activity=recording['activity'],
                                phase=np.zeros(0) if recording['phase'] is None else recording['phase'],
                                states=recording['states'], loss=recording['loss'])
            if config.get('save_weights', False):
                torch.save(model.state_dict(), destination / f'weights_{epoch:03d}.pt')
        if epoch == epochs:
            break
        if time.time() >= deadline - 120:
            raise TimeoutError('Allocation deadline; job censored')
        bank = make_bank(world, probabilities, training['bank_seed'] + 1000 * job['seed'] + epoch,
                         frames=config['frames'], mask=mask)
        if job['heading'] == 'withheld':
            bank = withhold_heading(bank)
        losses.append(train_epoch(model, optimizer, bank, training['batch_size'], anchors,
                                  training['minibatch_seed'] + epoch))
        del bank
    if job['phase'] == 'transfer':
        source_world = worlds[(job.get('objects', 's1'), config['source'])]
        recording = record(model, evaluation_bank(source_world, probabilities, config, mask, job['heading']), anchors)
        np.savez_compressed(destination / 'return_source.npz', activity=recording['activity'],
                            phase=np.zeros(0) if recording['phase'] is None else recording['phase'],
                            states=recording['states'], loss=recording['loss'])
    torch.save({'model': model.state_dict(), 'optimizer': optimizer.state_dict(),
                'torch_rng': torch.get_rng_state(), 'job': job}, destination / 'final.pt')
    (destination / 'learning.json').write_text(json.dumps(
        {'loss': losses, 'seconds': time.monotonic() - start}, indent=2) + '\n')
    return {'id': job['id'], 'status': 'completed', 'seconds': time.monotonic() - start,
            'final_loss': losses[-1] if losses else None}


def smooth_field_population(world, n_units, sigma, rng, metric, keep_cells=None):
    """Random smooth fields on the layout's cells: (n_cells, n_units), optionally restricted.

    Distances use all of the layout's cells; `keep_cells` then selects the rows, so
    layouts can be compared on an identical cell set (the cut ring's cells).

    metric='geodesic' smooths along legal paths, so a cut separates the fields on
    its two sides; metric='euclidean' smooths across walls and cuts alike. A code
    that tracks connectivity should resemble the geodesic population; a code that
    tracks visual or Euclidean similarity should resemble the Euclidean one.
    Memory: n_cells^2 x 8 bytes (at most 839,808) plus n_cells x n_units x 8.
    """
    from map_dynamics.topology_arenas import SIZE, geodesic_distances
    cells = np.asarray(world.cells, dtype=float)
    if metric == 'euclidean':
        # Euclidean smoothing ignores walls, so it is computed on the kept cells only:
        # layouts compared on one cell set then receive identical null fields.
        points = cells if keep_cells is None else np.asarray(keep_cells, dtype=float)
        distance = np.sqrt(((points[:, None] - points[None]) ** 2).sum(-1))
        return np.exp(-distance ** 2 / (2 * sigma ** 2)) @ rng.standard_normal((len(points), n_units))
    elif metric == 'geodesic':
        mask = np.zeros((SIZE, SIZE), bool)
        mask[tuple(np.asarray(world.cells).T)] = True
        order, distance = geodesic_distances(mask)
        if order != list(world.cells):
            raise ValueError('Cell order differs between the world and the geodesic table')
        distance = distance.astype(float)
    else:
        raise ValueError(f'Unknown metric {metric}')
    kernel = np.exp(-distance ** 2 / (2 * sigma ** 2))
    fields = kernel @ rng.standard_normal((len(cells), n_units))
    if keep_cells is None:
        return fields
    index = {tuple(c): i for i, c in enumerate(world.cells)}
    return fields[[index[tuple(c)] for c in keep_cells]]
