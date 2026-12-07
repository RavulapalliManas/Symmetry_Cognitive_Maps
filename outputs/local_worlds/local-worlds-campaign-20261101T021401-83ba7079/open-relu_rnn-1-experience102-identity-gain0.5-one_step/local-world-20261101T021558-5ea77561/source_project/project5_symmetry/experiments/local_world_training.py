#!/usr/bin/env python3
"""Bounded sequential local MLX pilot with complete fixed-probe recordings.

Use the existing Apple Silicon lab environment. --profile measures this model;
--campaign launches the frozen JSON protocol, preserving failed/stopped arms.
"""
from __future__ import annotations

import argparse
from functools import partial
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
LAB = Path('/Users/manasvenkatasairavulapalli/Projects/maclab')
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(LAB))
import maclab  # sets process precision before MLX
import mlx.core as mx
import mlx.nn as nn
from mlx.optimizers import clip_grad_norm
from mlx.utils import tree_flatten, tree_unflatten
import numpy as np
import psutil
from maclab.optimizers import memory_optimizer
from maclab.runtime import Run, set_limits
from project5_symmetry.environments.local_worlds import (
    ACTIONS, INPUT_DIM, NAMES, N_STATES, OBS_DIM, make_world, sample, common_probes,
)

CONFIG = Path(__file__).with_name('local_worlds_pilot.json')


def validate_config(config):
    limits={'batch':(1,64),'frames':(2,64),'horizon':(1,5),'hidden':(4,128),
            'updates':(1,2000),'probe_repeats':(1,8),'navigation_episodes':(4,64),'navigation_steps':(1,256)}
    for key,(low,high) in limits.items():
        if type(config[key]) is not int or not low<=config[key]<=high: raise ValueError(f'Invalid bounded {key}')
    start_step = config.get('start_step', 0)
    if type(start_step) is not int or not 0 <= start_step < config['updates']:
        raise ValueError('Invalid continuation start')
    if start_step and not ('resume_checkpoint' in config or 'parent_campaign' in config):
        raise ValueError('Continuation needs a saved parent')
    if config['checkpoints']!=sorted(set(config['checkpoints'])) or config['checkpoints'][0]!=start_step or config['checkpoints'][-1]!=config['updates']:
        raise ValueError('Checkpoints must be unique, ordered, and include initialization and endpoint')
    if not 0<=config['mask_rate']<1 or not 0<config['learning_rate']<=.1 or not config['ridge']>0:
        raise ValueError('Invalid learning parameters')
    worlds=[config['world']] if 'world' in config else config['worlds']
    models=[config['model']] if 'model' in config else config['models']
    if not set(worlds)<=set(NAMES) or not set(models)<={'gru','current_input','relu_rnn'}: raise ValueError('Unknown world/model')
    rules = config.get('learning_rules', [config.get('learning_rule', 'bptt')])
    if not rules or not set(rules) <= {'bptt', 'one_step', 'head_only'}:
        raise ValueError('Unknown learning rule')
    if set(rules) != {'bptt'} and models != ['relu_rnn']:
        raise ValueError('Learning-rule intervention requires the ReLU RNN')
    structures = config.get('initialization_structures', [config.get('initialization_structure', 'library')])
    gains = config.get('initialization_gains', [config.get('initialization_gain', 1.)])
    if 'initialization_structure' in config:
        structures = [*structures, config['initialization_structure']]
    if 'initialization_gain' in config:
        gains = [*gains, config['initialization_gain']]
    if not structures or not set(structures) <= {'library','iid','orthogonal','identity'}:
        raise ValueError('Unknown recurrent initialization')
    if any(not np.isfinite(g) or not 0 < g <= 1.5 for g in gains):
        raise ValueError('Invalid bounded recurrent gain')
    if set(structures) != {'library'} and models != ['relu_rnn']:
        raise ValueError('Controlled recurrent initializations require the ReLU RNN')
    if 'experience_seeds' in config and (not config['experience_seeds'] or
            any(type(s) is not int or s < 0 for s in config['experience_seeds'])):
        raise ValueError('Experience seeds must be nonnegative integers')


class Predictor(nn.Module):
    def __init__(self, kind, hidden, horizon, learning_rule='bptt'):
        super().__init__(); self.kind = kind; self.learning_rule = learning_rule
        if learning_rule not in {'bptt', 'one_step', 'head_only'}:
            raise ValueError('Unknown learning rule')
        if learning_rule != 'bptt' and kind != 'relu_rnn':
            raise ValueError('Learning-rule intervention requires relu_rnn')
        if kind not in {'gru','current_input','relu_rnn'}:
            raise ValueError('Unknown predictor kind')
        width = 2*hidden if kind == 'current_input' else hidden
        self.encoder = nn.Linear(INPUT_DIM, width)
        if kind == 'gru': self.core = nn.GRU(width, hidden)
        elif kind == 'relu_rnn': self.core = nn.RNN(width, hidden, nonlinearity=nn.relu)
        else:
            self.core = nn.Linear(width, width)
            self.project = nn.Linear(width, hidden)
        self.forecast = nn.Linear(hidden+horizon*ACTIONS, 64)
        self.output = nn.Linear(64, horizon*OBS_DIM)

    def encode(self, inputs, hidden=None):
        x = mx.tanh(self.encoder(inputs))
        if self.learning_rule == 'one_step':
            # Exactly the same forward recurrence; previous states carry no gradient.
            x = mx.addmm(self.core.bias, x, self.core.Wxh.T)
            states = []
            for t in range(x.shape[-2]):
                hidden = (x[..., t, :] if hidden is None else
                          mx.addmm(x[..., t, :], mx.stop_gradient(hidden), self.core.Whh.T))
                hidden = nn.relu(hidden); states.append(hidden)
            return mx.stack(states, axis=-2)
        if self.kind != 'current_input': return self.core(x, hidden)
        return mx.tanh(self.project(mx.tanh(self.core(x))))

    def __call__(self, inputs, plans):
        hidden = self.encode(inputs)
        return self.output(mx.tanh(self.forecast(mx.concatenate([hidden, plans], axis=-1))))


def restore_parent(model, optimizer, rng, config):
    """Restore weights, Adam moments, update clock and both saved random states."""
    cp = Path(config['resume_checkpoint'])
    state = json.loads((cp/'state.json').read_text())
    if state['step'] != config['start_step']:
        raise ValueError('Parent update clock mismatch')
    for key in ('world', 'model', 'hidden', 'horizon', 'batch', 'frames', 'mask_rate', 'learning_rate',
                'seed', 'experience_seed', 'fit_probe_seed', 'test_probe_seed', 'probe_repeats'):
        if state['config'][key] != config[key]:
            raise ValueError(f'Parent protocol mismatch: {key}')
    model.load_weights(str(cp/'model.safetensors'))
    flat = mx.load(str(cp/'optimizer_and_rng.safetensors'))
    random_state = flat.pop('mlx_random_state')
    optimizer.state = tree_unflatten(list(flat.items()))
    mx.random.state = [random_state]
    rng.bit_generator.state = state['numpy_rng']
    if int(optimizer.step.item()) != config['start_step']:
        raise ValueError('Parent optimizer clock mismatch')
    mx.eval(model.parameters(), optimizer.state)
    return {'parent_checkpoint': str(cp), 'parent_model_sha256': hashlib.sha256(
        (cp/'model.safetensors').read_bytes()).hexdigest(), 'optimizer_and_rng_restored': True}


def initialize_recurrence(model, config):
    """Change only Whh; match its Frobenius norm exactly within each gain.

    This is an intervention on recurrent structure and gain, not simultaneous
    matching of singular values, spectral radius, or driven memory timescales.
    """
    structure = config.get('initialization_structure', 'library')
    if structure == 'library':
        return {'structure': 'library'}
    if model.kind != 'relu_rnn':
        raise ValueError('Controlled initialization requires relu_rnn')
    hidden = config['hidden']; gain = config['initialization_gain']
    raw = np.random.default_rng(1729+config['seed']).normal(size=(hidden, hidden))
    if structure == 'iid':
        recurrent = raw * (gain*np.sqrt(hidden)/np.linalg.norm(raw))
    elif structure == 'orthogonal':
        q, r = np.linalg.qr(raw)
        recurrent = gain*q*np.where(np.diag(r) >= 0, 1., -1.)
    elif structure == 'identity':
        recurrent = gain*np.eye(hidden)
    else:
        raise ValueError('Unknown recurrent initialization')
    model.core.Whh = mx.array(recurrent.astype(np.float32))
    singular = np.linalg.svd(recurrent, compute_uv=False)
    hashes = {key: hashlib.sha256(np.asarray(value).tobytes()).hexdigest()
              for key, value in tree_flatten(model.parameters()) if key != 'core.Whh'}
    return {'structure': structure, 'gain': gain,
            'frobenius_norm': float(np.linalg.norm(recurrent)),
            'spectral_radius': float(np.abs(np.linalg.eigvals(recurrent)).max()),
            'largest_singular_value': float(singular[0]),
            'smallest_singular_value': float(singular[-1]),
            'other_parameter_hashes': hashes,
            'initial_activity': 'zero state at each sampled sequence; no prior training'}


def resources(config, initial_swap):
    values = {'available_bytes': psutil.virtual_memory().available,
              'swap_growth_bytes': max(0, psutil.swap_memory().used-initial_swap),
              'mlx_active_bytes': mx.get_active_memory(), 'mlx_peak_bytes': mx.get_peak_memory()}
    if values['available_bytes'] < config['minimum_available_gib']*2**30:
        raise RuntimeError('Available-RAM guard stopped this run')
    if values['swap_growth_bytes'] > config['maximum_new_swap_mib']*2**20:
        raise RuntimeError('New-swap guard stopped this run')
    return values


def distances(world):
    result = np.full((N_STATES, N_STATES), 10000., dtype=np.float64)
    np.fill_diagonal(result, 0.)
    for i in range(N_STATES): result[i, world.next_state[i, :4]] = 1.; result[i, i] = 0.
    for k in range(N_STATES): result = np.minimum(result, result[:, k, None]+result[None, k, :])
    assert np.isfinite(result).all() and result.max() < 10000
    return result


def ridge_fit(x, y, penalty):
    mean, scale = x.mean(0), x.std(0)
    scale = np.maximum(scale, .01)
    z = (x-mean)/scale; center = y.mean(0)
    weights = np.linalg.solve(z.T@z/len(z)+penalty*np.eye(z.shape[1]), z.T@(y-center)/len(z))
    return {'mean': mean, 'scale': scale, 'weights': weights, 'center': center}


def ridge_predict(fit, x):
    return (x-fit['mean'])/fit['scale'] @ fit['weights']+fit['center']


def encode(model, inputs):
    h = model.encode(mx.array(inputs)); mx.eval(h)
    return np.asarray(h)


def navigation(model, world, fit, config, record=False):
    rng = np.random.default_rng(61000)
    goals = np.array([0, 8, 72, 80])
    goal_ids = np.arange(config['navigation_episodes']) % len(goals)
    d = distances(world)
    starts = np.array([rng.choice(np.flatnonzero(d[:, goals[g]] >= 6)) for g in goal_ids])
    states, done = starts.copy(), np.zeros(len(starts), dtype=bool)
    hidden = None; last_action = np.full(len(states), 4); last_move = np.zeros(len(states))
    reached_at = np.full(len(states), -1)
    trace={'states':[],'hidden':[],'actions':[],'active':[],'q':[]} if record else None
    for t in range(config['navigation_steps']):
        x = np.zeros((len(states), 1, INPUT_DIM), dtype=np.float32)
        x[:, 0, :OBS_DIM] = world.observation[states]
        x[np.arange(len(states)), 0, OBS_DIM+last_action] = 1.
        x[:, 0, -1] = last_move
        h = model.encode(mx.array(x), hidden); mx.eval(h)
        hidden = h[:, -1] if model.kind != 'current_input' else None
        q = ridge_predict(fit, np.asarray(h[:, -1])).reshape(len(states), len(goals), ACTIONS)
        action = q[np.arange(len(states)), goal_ids].argmax(-1)
        action[done] = 4
        if record:
            trace['states'].append(states.copy());trace['hidden'].append(np.asarray(h[:, -1]).copy())
            trace['actions'].append(action.copy());trace['active'].append((~done).copy())
            trace['q'].append(q[np.arange(len(states)),goal_ids].copy())
        following = world.next_state[states, action]
        now = following == goals[goal_ids]
        reached_at[now & ~done] = t+1
        done |= now
        last_move = (following != states).astype(np.float32); last_action = action; states = following
    result={'success': float(done.mean()), 'n': len(done), 'successful': int(done.sum()),
            'steps_to_goal': reached_at.tolist(), 'starts': starts.tolist(), 'goals': goals[goal_ids].tolist()}
    if record:result['trace']={key:np.stack(value,axis=1) for key,value in trace.items()}
    return result


def diagnostics(model, world, probes, config, nav=False):
    fit_h, test_h = [encode(model, bank['inputs']) for bank in probes]
    a, b = fit_h[:, -1].astype(float), test_h[:, -1].astype(float)
    labels = [world.coordinates[bank['endpoints']].astype(float) for bank in probes]
    position = ridge_fit(a, labels[0], config['ridge'])
    pred = ridge_predict(position, b)
    r2 = 1.-float(np.sum((pred-labels[1])**2)/np.sum((labels[1]-labels[1].mean(0))**2))
    goals = np.array([0, 8, 72, 80]); d = distances(world)
    target_q = -d[world.next_state[probes[0]['endpoints']], :][:, :, goals].transpose(0,2,1).reshape(len(a), -1)
    controller = ridge_fit(a, target_q, config['ridge'])
    means = np.stack([b[probes[1]['endpoints'] == s].mean(0) for s in range(N_STATES)])
    result = {'coordinate_r2': r2}
    if nav: result['navigation'] = navigation(model, world, controller, config)
    return result, fit_h, test_h, means, controller


def snapshot(run, model, optimizer, rng, step, probes, world, config, evaluate_nav):
    path = run.path/f'checkpoint_{step:04d}'; path.mkdir()
    model.save_weights(str(path/'model.safetensors'))
    result, fit_h, test_h, means, controller = diagnostics(model, world, probes, config, nav=evaluate_nav)
    np.savez_compressed(path/'population.npz', fit_hidden=fit_h, test_hidden=test_h, position_means=means)
    np.savez_compressed(path/'controller.npz', **controller)
    (path/'metrics.json').write_text(json.dumps(result, indent=2)+'\n')
    # Round-trip the saved model on a fixed subset; no test-set model selection.
    reloaded = Predictor(model.kind, config['hidden'], config['horizon'])
    reloaded.load_weights(str(path/'model.safetensors'))
    reconstructed = encode(reloaded, probes[1]['inputs'][:4])
    assert np.allclose(reconstructed, test_h[:4], atol=1e-6, rtol=1e-6)
    flat = {key: value if isinstance(value, mx.array) else mx.array(value)
            for key, value in tree_flatten(optimizer.state)}
    flat['mlx_random_state'] = mx.random.state[0]
    mx.save_safetensors(str(path/'optimizer_and_rng.safetensors'), flat)
    restored = mx.load(str(path/'optimizer_and_rng.safetensors'))
    assert set(restored) == set(flat)
    assert all(np.array_equal(np.asarray(restored[key]), np.asarray(value)) for key, value in flat.items())
    (path/'state.json').write_text(json.dumps({'step': step, 'numpy_rng': rng.bit_generator.state,
                                               'config': config, 'optimizer_state_keys': list(flat)}, indent=2)+'\n')
    result['checkpoint_roundtrip_passed'] = True
    result['model_sha256'] = hashlib.sha256((path/'model.safetensors').read_bytes()).hexdigest()
    return result


def worker(config, destination, profile=False):
    set_limits(config['mlx_memory_gib'])
    run = Run('local-world-profile' if profile else 'local-world', config, root=destination)
    try:
        protocol_source = Path(config.get('source_protocol', CONFIG))
        for source in (Path(__file__), protocol_source, ROOT/'project5_symmetry/environments/local_worlds.py'):
            relative = source.relative_to(ROOT) if source.is_relative_to(ROOT) else Path('external_protocol')/source.name
            target = run.path/'source_project'/relative; target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)
        world = make_world(config['world']); mx.random.seed(config['seed'])
        experience_seed = config.get('experience_seed', config['seed'])
        rng = np.random.default_rng(1000+experience_seed)
        rule = config.get('learning_rule', 'bptt')
        model = Predictor(config['model'], config['hidden'], config['horizon'], rule)
        initialization = ({'structure': 'restored_parent'} if config.get('resume_checkpoint') else
                          initialize_recurrence(model, config))
        (run.path/'initialization.json').write_text(json.dumps(initialization, indent=2)+'\n')
        optimizer = memory_optimizer('adamw', config['learning_rate'], weight_decay=0.)
        optimizer.init(model.trainable_parameters())
        if config.get('resume_checkpoint'):
            initialization.update(restore_parent(model, optimizer, rng, config))
            (run.path/'initialization.json').write_text(json.dumps(initialization, indent=2)+'\n')
        if rule == 'head_only':
            model.encoder.freeze(); model.core.freeze()
        mx.eval(model.parameters(), optimizer.state)
        count = sum(v.size for _, v in tree_flatten(model.parameters()))
        trainable_count = sum(v.size for _, v in tree_flatten(model.trainable_parameters()))
        initial_swap = psutil.swap_memory().used
        resources(config, initial_swap)
        probes = [common_probes(world, config['probe_repeats'], config['frames'], seed)
                  for seed in (config['fit_probe_seed'], config['test_probe_seed'])]
        for role, bank in zip(('fitting','testing'), probes): np.savez_compressed(run.path/f'{role}_probes.npz', **bank)
        np.savez_compressed(run.path/'world.npz', coordinates=world.coordinates, next_state=world.next_state,
                            observations=world.observation, backbone=world.backbone)
        (run.path/'world_contract.json').write_text(json.dumps(world.contract(), indent=2)+'\n')
        validation = sample(world, 96, config['frames'], config['horizon'], np.random.default_rng(31000), config['mask_rate'])
        np.savez_compressed(run.path/'validation.npz', **validation)
        def loss_fn(net, x, plan, target): return mx.mean((net(x, plan)-target)**2)
        gradients = nn.value_and_grad(model, loss_fn)
        @partial(mx.compile, inputs=[model.state, optimizer.state], outputs=[model.state, optimizer.state])
        def update(x, plan, target):
            loss, grad = gradients(model, x, plan, target)
            grad, norm = clip_grad_norm(grad, 1.)
            optimizer.update(model, grad)
            return loss, norm
        val_arrays = [mx.array(validation[k]) for k in ('inputs','plan','targets')]
        def val_loss():
            value = loss_fn(model, *val_arrays); mx.eval(value); return float(value.item())
        initial_loss = val_loss(); checkpoints = {}; start_step = config.get('start_step', 0)
        if config.get('resume_checkpoint'):
            parent = Path(config['resume_checkpoint'])
            expected_loss = next(r['validation_loss'] for r in
                json.loads((parent.parent/'trace.json').read_text()) if r['step'] == start_step)
            if not np.isclose(initial_loss, expected_loss, rtol=1e-6, atol=1e-7):
                raise AssertionError('Parent validation replay failed')
            with np.load(parent/'population.npz') as saved:
                replay = np.asarray(model.encode(mx.array(probes[1]['inputs'])))
                if not np.array_equal(replay, saved['test_hidden']):
                    raise AssertionError('Parent recurrent trajectory replay failed')
        trace = [{'step': start_step, 'training_loss': None, 'gradient_norm': None, 'validation_loss': initial_loss}]
        monitor = []
        evaluate_navigation = config.get('evaluate_navigation', True)
        if not profile: checkpoints[str(start_step)] = snapshot(run, model, optimizer, rng, start_step, probes, world, config, evaluate_navigation)
        start = time.perf_counter(); durations = []
        for step in range(start_step+1, (start_step+25 if profile else config['updates'])+1):
            tick = time.perf_counter()
            batch = sample(world, config['batch'], config['frames'], config['horizon'], rng, config['mask_rate'])
            loss, norm = update(*[mx.array(batch[k]) for k in ('inputs','plan','targets')])
            mx.eval(model.parameters(), optimizer.state, loss, norm)
            value, gradient_norm = float(loss.item()), float(norm.item())
            if not np.isfinite([value, gradient_norm]).all(): raise FloatingPointError('Nonfinite loss or gradient')
            durations.append(time.perf_counter()-tick)
            if step % 20 == 0:
                monitor.append({'step': step, **resources(config, initial_swap)})
                trace.append({'step': step, 'training_loss': value, 'gradient_norm': gradient_norm, 'validation_loss': val_loss()})
                (run.path/'trace.json').write_text(json.dumps(trace, indent=2)+'\n')
            if not profile and step in config['checkpoints']:
                checkpoints[str(step)] = snapshot(run, model, optimizer, rng, step, probes, world, config,
                                                 evaluate_navigation and step == config['updates'])
            if time.perf_counter()-start > config['worker_seconds']-10: raise TimeoutError('Worker soft deadline')
        result = {'world': config['world'], 'model': config['model'], 'seed': config['seed'],
                  'parameters': int(count), 'trainable_parameters': int(trainable_count),
                  'initial_validation_mse': initial_loss, 'final_validation_mse': val_loss(),
                  'wall_training_seconds': time.perf_counter()-start,
                  'median_update_seconds_after_warmup': float(np.median(durations[5:] or durations)),
                  'resources': resources(config, initial_swap), 'checkpoints': checkpoints,
                  'updates': start_step+25 if profile else config['updates'],
                  'updates_executed': 25 if profile else config['updates']-start_step,
                  'initialization': initialization, 'experience_seed': experience_seed, 'learning_rule': rule}
        (run.path/'monitor.json').write_text(json.dumps(monitor, indent=2)+'\n')
        (run.path/'checkpoints.json').write_text(json.dumps(checkpoints, indent=2)+'\n')
        run.finish(result)
    except BaseException as exc:
        run.record['result'] = None
        run.fail(exc); raise


def campaign(config, output):
    run = Run('local-worlds-campaign', config, root=output)
    (run.path/'protocol.json').write_text(json.dumps(config, indent=2)+'\n')
    statuses=[]; start=time.perf_counter(); initial_swap=psutil.swap_memory().used
    try:
        from itertools import product
        arms = [(world, seed, kind, experience, structure, gain, 'bptt', None)
                for world, seed, kind in product(config['worlds'], config['seeds'], config['models'])
                for experience, structure, gain in product(config.get('experience_seeds', [seed]),
                    config.get('initialization_structures', ['library']), config.get('initialization_gains', [1.]))]
        if config.get('parent_campaign'):
            parent = ROOT/config['parent_campaign']
            parents = json.loads((parent/'arms.json').read_text())
            if len(parents) != config['expected_parents'] or any(a['returncode'] for a in parents):
                raise ValueError('Incomplete parent campaign')
            arms = []
            for a in parents:
                child = next(Path(a['path']).glob('local-world-*/record.json')).parent
                cp = child/f"checkpoint_{config['start_step']:04d}"
                for rule in config['learning_rules']:
                    arms.append((a['world'],a['seed'],a['model'],a['experience_seed'],
                        a['initialization_structure'],a['initialization_gain'],rule,str(cp)))
        for world, seed, kind, experience, structure, gain, rule, parent_cp in arms:
            if time.perf_counter()-start > config['campaign_seconds']: raise TimeoutError('Campaign deadline')
            arm={**config,'world':world,'seed':seed,'model':kind,
                 'experience_seed':experience,'initialization_structure':structure,'initialization_gain':gain,
                 'learning_rule':rule}
            if parent_cp: arm['resume_checkpoint'] = parent_cp
            tag=f'{world}-{kind}-{seed}'
            if 'initialization_structures' in config:
                tag += f'-experience{experience}-{structure}-gain{gain:g}'
            if parent_cp: tag += f'-{rule}'
            folder=run.path/tag; folder.mkdir()
            cfg=folder/'config.json'; cfg.write_text(json.dumps(arm,indent=2)+'\n')
            with (folder/'worker.log').open('w') as log:
                proc=subprocess.Popen([sys.executable,str(Path(__file__)),'--worker','--config',str(cfg),'--out',str(folder)],stdout=log,stderr=subprocess.STDOUT)
                arm_start=time.perf_counter()
                try:
                    while proc.poll() is None:
                        if time.perf_counter()-arm_start>config['worker_seconds']: raise TimeoutError('Parent worker timeout')
                        if psutil.virtual_memory().available < 512*2**20 or psutil.swap_memory().used-initial_swap > 512*2**20:
                            raise MemoryError('Parent resource stop')
                        time.sleep(.25)
                except BaseException:
                    proc.kill(); proc.wait(); raise
            statuses.append({'world':world,'model':kind,'seed':seed,'returncode':proc.returncode,'path':str(folder),
                             'experience_seed':experience,'initialization_structure':structure,'initialization_gain':gain,
                             'learning_rule':rule,'parent_checkpoint':parent_cp})
            (run.path/'arms.json').write_text(json.dumps(statuses,indent=2)+'\n')
            print(json.dumps(statuses[-1]),flush=True)
            if proc.returncode != 0: raise RuntimeError(f'Worker failed; preserved log at {folder}')
        run.finish({'arms':statuses,'n_completed':len(statuses)})
    except BaseException as exc:
        run.fail(exc); raise


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    group=parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--profile',action='store_true');group.add_argument('--worker',action='store_true');group.add_argument('--campaign',action='store_true')
    parser.add_argument('--config',type=Path,default=CONFIG)
    parser.add_argument('--out',type=Path,default=ROOT/'outputs/local_worlds')
    args=parser.parse_args(); config=json.loads(args.config.read_text())
    config['source_protocol'] = str(args.config.resolve())
    validate_config(config)
    if args.campaign: campaign(config,args.out)
    else: worker({**config,'world':config.get('world','one_door'),'model':config.get('model','gru'),'seed':config.get('seed',0)},args.out,args.profile)


if __name__=='__main__': main()
