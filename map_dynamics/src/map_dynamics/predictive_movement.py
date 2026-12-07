"""Pure sensory prediction under exposure-matched legal movement statistics.

Peak plan: 1GiB reserve + 64*32*32*(500+157)*4 graph bytes + 32*P
parameter/Adam bytes. Host cap8GiB; CUDA cap4GiB. Full epoch input bank is
N*32*(147+10)*4 bytes; only minibatches enter autograd. One network and one
evaluation bank are live at a time. Pairwise geometry uses at most128 examples.
"""
from datetime import datetime, timezone
import gc
import json
from pathlib import Path
import signal
import time

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import min_weight_full_bipartite_matching
from scipy.spatial.distance import pdist
from scipy.stats import rankdata
import torch

from map_dynamics.diagnostics import C2World
from map_dynamics.legacy import LegacyModules
from map_dynamics.preparation import file_hash
from map_dynamics.replay import write_json
from map_dynamics.s3_archive import archive_directory


def movement_maps(world, seed):
    """Two permutation policies on actual primitive transitions, with turn biases."""
    rng = np.random.default_rng(seed)
    n = len(world.states)
    tie = rng.uniform(0, .01, size=(n, 4))
    maps = []
    for preferred_turn in (0, 1):
        rows, cols, weights = [], [], []
        for source in range(n):
            candidates = {}
            for action, target in enumerate(world.next[source]):
                moving = np.any(world.states[source, :2] != world.states[target, :2])
                weight = 1+3*int(moving)+int(action == preferred_turn)+tie[source, action]
                candidates[int(target)] = max(candidates.get(int(target), 0), weight)
            for target, weight in candidates.items():
                rows.append(source)
                cols.append(target)
                weights.append(weight)
        matrix = csr_matrix((weights, (rows, cols)), shape=(n, n))
        row, destination = min_weight_full_bipartite_matching(matrix, maximize=True)
        if not np.array_equal(row, np.arange(n)) or not np.array_equal(np.sort(destination), np.arange(n)):
            raise ValueError('Movement policy is not a complete permutation')
        if not np.any(destination[:, None] == world.next, axis=1).all():
            raise ValueError('Movement map contains an illegal primitive transition')
        if not np.any(world.states[destination, :2] != world.states[:, :2]):
            raise ValueError('Movement map contains no spatial movement')
        maps.append(destination)
    if np.mean(maps[0] != maps[1]) <= .1:
        raise ValueError('Declared movement regimes do not change enough transitions')
    return np.stack(maps)


def trajectory_bank(world, maps, regime, seed, *, frames):
    """All states once at every frame; global permutation choices preserve counts."""
    if regime not in ('A', 'B'):
        raise ValueError('Unknown movement regime')
    rng = np.random.default_rng(seed)
    n = len(world.states)
    states = np.empty((n, frames), dtype=np.int64)
    states[:, 0] = np.arange(n)
    signals = np.zeros((n, frames, 10), dtype=np.float32)
    for t in range(1, frames):
        chosen = int(rng.random() >= (.9 if regime == 'A' else .1))
        states[:, t] = maps[chosen, states[:, t-1]]
        source, target = states[:, t-1], states[:, t]
        actions = np.argmax(world.next[source] == target[:, None], axis=1)
        actions[source == target] = 3
        signals[:, t, 0] = np.linalg.norm(world.states[target, :2]-world.states[source, :2], axis=1)
        signals[:, t, 5:9] = np.eye(4, dtype=np.float32)[actions]
    # Ten input values: speed, four heading values, four previous-action values,
    # and one permanently zero spare. No phase marker, query, reward or label.
    signals[:, :, 1:5] = world.legacy.headings._matrix('axis').T[world.states[states, 2]]
    return states, world.views[states].copy(), signals


def shuffle_bank(bank, seed):
    """Nonphysical temporal null; preserve complete observation-motion pairs."""
    rng = np.random.default_rng(seed)
    order = np.stack([rng.permutation(bank[0].shape[1]) for _ in bank[0]])
    return tuple(np.take_along_axis(a, order[(...,)+(None,)*(a.ndim-2)], axis=1) for a in bank)


def make_model(legacy, *, hidden, horizon, seed, device):
    torch.manual_seed(seed)
    model = legacy.architectures.pRNN_th(obs_size=147, act_size=10,
        hidden_size=hidden, k=horizon, trunc=200, dropp=0, cell=legacy.cells.LayerNormRNNCellEager)
    return model.to(device)


def forecast(model, obs, signals, initial, noise, *, anchors=None):
    """Advance live state on current inputs; branch with future inputs withheld."""
    activity = model._forward_main_trajectory(obs, signals, state=initial, noise_main=noise)
    count = obs.shape[1]-model.k
    anchors = torch.arange(count, device=obs.device) if anchors is None else anchors.to(obs.device)
    future_signals = torch.zeros_like(signals)
    rollout_noise = torch.zeros(len(obs), model.k, len(anchors), activity.shape[-1], device=obs.device)
    prediction = model._rollout_from_anchors(activity, future_signals, anchors, noise_roll=rollout_noise)[:, 1:]
    target = torch.stack([obs[:, anchors+offset] for offset in range(1, model.k+1)], dim=1)
    return prediction, target.detach(), activity


def noise_state(model, batch, frames, seed):
    generator = torch.Generator().manual_seed(seed)
    h = model.rnn.cell.hidden_size
    device = next(model.parameters()).device
    initial = torch.rand(batch, h, generator=generator)*.1
    noise = torch.randn(batch, frames, h, generator=generator)*.03
    return initial.to(device), noise.to(device)


def train_batch(model, optimizer, bank, *, seed):
    model.train()
    device = next(model.parameters()).device
    obs, signals = (torch.from_numpy(a).to(device) for a in bank[1:])
    initial, noise = noise_state(model, len(obs), obs.shape[1], seed)
    optimizer.zero_grad(set_to_none=True)
    prediction, target, _ = forecast(model, obs, signals, initial, noise)
    loss = torch.square(prediction-target).mean()
    if not torch.isfinite(loss):
        raise FloatingPointError('Nonfinite prediction loss')
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
    optimizer.step()
    return {'loss':float(loss.detach()), 'gradient_norm':float(norm)}


def save_checkpoint(path, model, optimizer, protocol, *, epoch):
    path = Path(path)
    if path.exists():
        raise FileExistsError(path)
    device = next(model.parameters()).device
    torch.save({'schema_version':1, 'protocol':protocol, 'epoch':epoch,
        'device':str(device), 'torch_version':str(torch.__version__),
        'model':model.state_dict(), 'optimizer':optimizer.state_dict(), 'torch_rng':torch.get_rng_state(),
        'cuda_rng':torch.cuda.get_rng_state(device) if device.type=='cuda' else None}, path)


def load_checkpoint(path, model, optimizer, protocol):
    d = torch.load(path, weights_only=True, map_location='cpu')
    device = next(model.parameters()).device
    if d['schema_version']!=1 or d['protocol']!=protocol or d['device']!=str(device) or d['torch_version']!=str(torch.__version__):
        raise ValueError('Checkpoint contract differs')
    model.load_state_dict(d['model'], strict=True)
    optimizer.load_state_dict(d['optimizer'])
    torch.set_rng_state(d['torch_rng'])
    if device.type=='cuda':
        torch.cuda.set_rng_state(d['cuda_rng'], device)
    return d['epoch']


def geometry_metrics(activity, future, current):
    """Descriptive rank RSA, controlling current visual distances; no pairwise p-value."""
    neural, upcoming, visible = [rankdata(pdist(np.asarray(x, dtype=np.float64), 'sqeuclidean'))
                                for x in (activity, future, current)]
    def residual(vector, control):
        centred_control = control-control.mean()
        variance = np.dot(centred_control, centred_control)
        centred_vector = vector-vector.mean()
        if variance == 0:
            return centred_vector
        return centred_vector-(np.dot(centred_control, centred_vector)/variance)*centred_control
    def correlation(x, y):
        x, y = x-x.mean(), y-y.mean()
        norm_x, norm_y = np.linalg.norm(x), np.linalg.norm(y)
        if norm_x < 1e-8 or norm_y < 1e-8 or norm_x*norm_y < 1e-8:
            return None
        return float(np.dot(x, y)/(norm_x*norm_y))
    neural_residual = residual(neural, visible)
    future_residual = residual(upcoming, visible)
    return {'n_trajectories':len(activity), 'n_correlated_pairs':len(neural),
        'future_rank_correlation':correlation(neural, upcoming),
        'current_view_rank_correlation':correlation(neural, visible),
        'future_partial_rank_correlation_given_current_view':correlation(neural_residual, future_residual),
        'boundary':'Descriptive RSA of realized futures, not causal mediation; pairs are not independent replicates.'}


def evaluation_bank(world, maps, regime, seed, frames, trajectories, batch_size):
    chunks = []
    for start in range(0, trajectories, batch_size):
        bank = trajectory_bank(world, maps, regime, seed+start, frames=frames)
        indices = np.random.default_rng(seed+start+701).choice(len(world.states), min(batch_size, trajectories-start), replace=False)
        chunks.append(tuple(a[indices] for a in bank))
    return tuple(np.concatenate([part[i] for part in chunks]) for i in range(3))


@torch.no_grad()
def evaluate(model, bank, destination, *, batch_size, seed):
    """Stream predictions; retain raw errors for independent recount."""
    destination.mkdir(parents=True, exist_ok=False)
    model.eval()
    rows, features, future, current = [], [], [], []
    anchor = bank[0].shape[1]-model.k-1
    device = next(model.parameters()).device
    for start in range(0, len(bank[0]), batch_size):
        obs, signals = [torch.from_numpy(a[start:start+batch_size]).to(device) for a in bank[1:]]
        initial, noise = noise_state(model, len(obs), obs.shape[1], seed+start)
        prediction, target, activity = forecast(model, obs, signals, initial, noise)
        repeat = obs[:, :obs.shape[1]-model.k].unsqueeze(1).expand_as(target)
        errors = torch.square(prediction-target).mean((-1, -2)).cpu().numpy()
        repeat_errors = torch.square(repeat-target).mean((-1, -2)).cpu().numpy()
        np.savez_compressed(destination/f'batch_{start:04d}.npz', prediction=prediction.cpu().numpy(),
            target=target.cpu().numpy(), repeat=repeat.cpu().numpy(), initial=initial.cpu().numpy(), noise=noise.cpu().numpy())
        for i in range(len(obs)):
            rows.append({'trajectory':start+i, 'MSE_by_offset':errors[i].tolist(), 'repeat_MSE_by_offset':repeat_errors[i].tolist()})
        features.append(activity[:, anchor].cpu().numpy())
        future.append(target[:, :, -1].cpu().numpy().reshape(len(obs), -1))
        current.append(obs[:, anchor].cpu().numpy())
    features, future, current = map(np.concatenate, (features, future, current))
    np.savez_compressed(destination/'geometry.npz', activity=features, future=future, current=current, state_ids=bank[0][:, anchor])
    summary = {'n_trajectories':len(rows), 'n_movement_draws':int(np.ceil(len(rows)/batch_size)),
        'future_RGB_MSE':float(np.mean([r['MSE_by_offset'] for r in rows])),
        'repeat_RGB_MSE':float(np.mean([r['repeat_MSE_by_offset'] for r in rows])),
        'geometry':geometry_metrics(features, future, current), 'rows':rows}
    write_json(destination/'summary.json', summary)
    return {k:v for k,v in summary.items() if k!='rows'}


def run(root, config, output, *, device, deadline, archive, profile=False):
    root, output = Path(root), Path(output)
    if (config['experiment_id']!='predictive-movement'
            or config['design']['arms']!=['A','B','A_shuffled','B_shuffled']
            or config['design']['seeds']!=[31,32,33]
            or config['design']['regime_A_probability_map0']!=.9
            or config['design']['regime_B_probability_map0']!=.1
            or config['model']['noise_std']!=.03 or config['model']['hidden_init_sigma']!=.1
            or config['model']['rollout_noise_std']!=0
            or config['learning']['gradient_clip']!=1.
            or not 1 <= config['learning']['epochs'] <= 20
            or config['learning']['batch_size']>32 or config['learning']['frames']>32
            or config['model']['hidden_size']>500 or config['model']['prediction_horizon']>5
            or not 3 <= config['evaluation']['trajectories'] <= 128
            or config['resources']['AWS_spending_cap_USD']!=20
            or config['resources']['output_cap_GiB']>2
            or deadline-time.time()>10800):
        raise ValueError('Configuration exceeds or changes the declared predictive-only pilot')
    if device=='cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable')
    torch.set_num_threads(2)
    if device=='cuda':
        torch.cuda.set_per_process_memory_fraction(4*2**30/torch.cuda.get_device_properties(0).total_memory)
    def expired(signum, frame):
        raise TimeoutError('Original allocation deadline reached')
    remaining = deadline-time.time()-180
    if remaining <= 0:
        raise TimeoutError('No allocation time remains')
    signal.signal(signal.SIGALRM, expired)
    signal.setitimer(signal.ITIMER_REAL, remaining)
    output.mkdir(parents=True, exist_ok=False)
    legacy = LegacyModules(root/'legacy_reference')
    world = C2World(legacy)
    maps = movement_maps(world, config['design']['movement_map_seed'])
    n, frames = len(world.states), config['learning']['frames']
    hidden, horizon = config['model']['hidden_size'], config['model']['prediction_horizon']
    np.savez_compressed(output/'movement.npz', maps=maps, world_states=world.states, next=world.next, views=world.views)
    source = {str(p.relative_to(root)):file_hash(p) for folder in ('src','legacy_reference')
              for p in sorted((root/folder).rglob('*.py'))}
    write_json(output/'source_manifest.json', {'source_hashes':source, 'lock_sha256':file_hash(root/'uv.lock'),
        'torch_version':str(torch.__version__), 'device':device,
        'legacy_runtime_hoist':bool(legacy.architectures._HOIST_INPUT_PROJ)})
    write_json(output/'config.json', config)
    audit = {'n_states':n, 'permutation_maps_valid':True, 'fraction_different_destinations':float(np.mean(maps[0]!=maps[1])),
        'spatial_movement_fraction':[float(np.mean(np.any(world.states[m,:2]!=world.states[:,:2], axis=1))) for m in maps],
        'exposure':'Each full-state epoch has every state exactly once at every frame before temporal shuffling.',
        'queries':False, 'future_inputs_on_prediction_branch':False}
    write_json(output/'movement_audit.json', audit)
    eval_banks = {}
    for role in (('validation',) if profile else ('validation', 'testing')):
        for regime in ('A', 'B'):
            bank = evaluation_bank(world, maps, regime, config['evaluation'][role+'_seed'], frames,
                config['evaluation']['trajectories'], config['evaluation']['batch_size'])
            np.savez_compressed(output/f'{role}_{regime}_bank.npz', states=bank[0], observations=bank[1], signals=bank[2])
            eval_banks[role, regime] = bank
    rows = []
    seeds = config['design']['seeds'][:1] if profile else config['design']['seeds']
    arms = config['design']['arms'][:1] if profile else config['design']['arms']
    for seed in seeds:
        for arm in ['initial']+arms:
            name = f'{arm}__seed{seed}'
            destination = output/name
            destination.mkdir()
            model = make_model(legacy, hidden=hidden, horizon=horizon, seed=seed, device=device)
            optimizer = torch.optim.Adam(model.parameters(), lr=config['learning']['learning_rate'])
            protocol = {'config':config, 'arm':arm, 'seed':seed, 'source_hashes':source}
            save_checkpoint(destination/'checkpoint_000.pt', model, optimizer, protocol, epoch=0)
            epochs = 1 if profile else config['learning']['epochs']
            if arm!='initial':
                with (destination/'training.jsonl').open('x') as log:
                    for epoch in range(epochs):
                        bank = trajectory_bank(world, maps, arm[0], 100000+epoch, frames=frames)
                        if arm.endswith('_shuffled'):
                            bank = shuffle_bank(bank, 200000+epoch)
                        order = np.random.default_rng(300000+epoch).permutation(n)
                        weighted_loss, count = 0., 0
                        for start in range(0, n, config['learning']['batch_size']):
                            index = order[start:start+config['learning']['batch_size']]
                            result = train_batch(model, optimizer, tuple(a[index] for a in bank), seed=seed*100000+epoch*1000+start)
                            weighted_loss += result['loss']*len(index)
                            count += len(index)
                        record = {'epoch':epoch+1, 'n_training_trajectories':count, 'loss':weighted_loss/count,
                                  'last_gradient_norm':result['gradient_norm']}
                        log.write(json.dumps(record)+'\n')
                        log.flush()
                        print(json.dumps({'job':name, **record}), flush=True)
                        if (epoch+1)%config['learning']['checkpoint_every_epochs']==0 or epoch+1==epochs:
                            save_checkpoint(destination/f'checkpoint_{epoch+1:03d}.pt', model, optimizer, protocol, epoch=epoch+1)
                            if archive:
                                archive_directory(output, archive, timeout=120)
                        if sum(p.stat().st_size for p in output.rglob('*') if p.is_file()) > config['resources']['output_cap_GiB']*2**30:
                            raise MemoryError('Durable output cap reached')
                        del bank
            row = {'job':name, 'seed':seed, 'arm':arm, 'epoch':0 if arm=='initial' else epochs, 'evaluation':{}}
            evaluation_role = 'validation' if profile else 'testing'
            for regime in ('A', 'B'):
                row['evaluation'][regime] = evaluate(model, eval_banks[evaluation_role,regime], destination/f'{evaluation_role}_{regime}',
                    batch_size=config['evaluation']['batch_size'], seed=510000+seed)
            write_json(destination/'summary.json', row)
            rows.append(row)
            write_json(output/'progress.json', {'status':'running', 'completed':rows})
            if archive:
                archive_directory(output, archive, timeout=120)
            del optimizer, model
            gc.collect()
            if device=='cuda':
                torch.cuda.empty_cache()
    final = {'status':'profile_complete' if profile else 'complete', 'config':config, 'rows':rows,
             'movement_audit':audit, 'completed_UTC':datetime.now(timezone.utc).isoformat()}
    write_json(output/'summary.json', final)
    if archive:
        archive_directory(output, archive, timeout=120)
    signal.setitimer(signal.ITIMER_REAL, 0)
    return final
