"""Fixed-geometry cue relocation, separate from the frozen expansion.

Peak host bank: 1296 states x 64 frames x (451 float32 + 1 int64),
about 151 MB. One training bank and one model are resident at a time.
Minibatch activity: 256 x 48 x 128 x 4 bytes before autograd. The managed
worker caps host memory at 12GiB and CUDA allocation at 8GiB. No pair matrix.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime
import hashlib
import json
from pathlib import Path
import time
from types import SimpleNamespace

import numpy as np
import torch
import yaml

from map_dynamics.legacy import LegacyModules
from map_dynamics.predictive_arenas import PredictiveArena
from map_dynamics.predictive_expansion import Predictor, loss_for, targets
from map_dynamics.predictive_expansion import make_bank as original_bank
from map_dynamics.predictive_movement import movement_maps, save_checkpoint
from map_dynamics.replay import write_json
from map_dynamics.s3_archive import archive_directory

ANCHORS = (15, 23, 31, 39, 47)


def build_world(legacy, cues):
    if cues not in ('distinct', 'relocated'):
        raise ValueError('Only the declared source and relocated target are allowed')
    states = np.array([(x, y, h) for x in range(1, 19) for y in range(1, 19) for h in range(4)])
    index = {tuple(s): i for i, s in enumerate(states)}
    transition = np.empty((len(states), 4), dtype=np.int64)
    tables = {}
    for condition in ('distinct', 'relocated', 'none'):
        env = legacy.arenas.PixelObsWrapper(PredictiveArena('square', condition), tile_size=1)
        env.reset(seed=0)
        inner = env.unwrapped
        views = np.empty((len(states), 147), dtype=np.float32)
        try:
            for i, (x, y, h) in enumerate(states):
                inner.agent_pos, inner.agent_dir = np.array([x, y]), int(h)
                views[i] = env.observation(inner.gen_obs())['image'].reshape(-1).astype(np.float32)/255
                if condition == cues:
                    for action in range(4):
                        inner.agent_pos, inner.agent_dir = np.array([x, y]), int(h)
                        inner.step(action)
                        transition[i, action] = index[(*inner.agent_pos, inner.agent_dir)]
            tables[condition] = views
            if condition == cues:
                markers = dict(inner.markers)
        finally:
            env.close()
    changed = np.any((tables['distinct'] != tables['relocated']).reshape(-1, 49, 3), axis=-1)
    visible = np.any((tables[cues] != tables['none']).reshape(-1, 49, 3), axis=-1)
    return SimpleNamespace(legacy=legacy, states=states, next=transition, views=tables[cues], markers=markers,
        stable_mask=np.repeat(~changed, 3, axis=-1).astype(np.float32),
        cue_pixels=visible.sum(axis=-1), cues=cues)


def make_bank(world, maps, regime, seed):
    bank = original_bank(world, maps, regime, seed, frames=64)
    bank['stable_mask'] = world.stable_mask[bank['states']]
    return bank


def evaluation_bank(world, maps, seed):
    chunks = []
    for draw in range(8):
        bank = make_bank(world, maps, 'A', seed+draw)
        keep = np.random.default_rng(seed+1000+draw).choice(len(world.states), 16, replace=False)
        chunks.append({k: v[keep] for k, v in bank.items()})
    result = {k: np.concatenate([b[k] for b in chunks]) for k in chunks[0]}
    result['draw'] = np.repeat(np.arange(8), 16)
    return result


def score_arrays(prediction, target, stable_mask):
    if prediction.shape != target.shape or target.shape != stable_mask.shape or not np.isfinite(prediction).all():
        raise ValueError('Invalid forecast arrays')
    squared = np.square(prediction.astype(np.float64)-target.astype(np.float64))
    axes = (0, 1, 3)
    by_offset = squared.mean(axis=axes)
    count = stable_mask.sum(axis=axes)
    stable = np.divide((squared*stable_mask).sum(axis=axes), count,
                       out=np.full(len(count), np.nan), where=count > 0)
    return {'future_RGB_MSE': float(by_offset.mean()), 'future_RGB_MSE_by_offset': by_offset.tolist(),
            'stable_scene_MSE': None if not (count > 0).all() else float(stable.mean()),
            'stable_scene_MSE_by_offset': [None if not np.isfinite(v) else float(v) for v in stable],
            'stable_scene_values': int(count.sum()), 'trajectories': len(target)}


def evaluate(model, bank, path, batch_size=256):
    device = next(model.parameters()).device
    model.eval()
    predictions = []
    with torch.inference_mode():
        for start in range(0, len(bank['obs']), batch_size):
            obs = torch.from_numpy(bank['obs'][start:start+batch_size]).to(device)
            motion = torch.from_numpy(bank['motion'][start:start+batch_size]).to(device)
            prediction, _ = model.forecast(obs, motion, ANCHORS, 5)
            predictions.append(prediction.cpu().numpy())
    prediction = np.concatenate(predictions)
    target = targets(torch.from_numpy(bank['obs']), ANCHORS, 5).numpy()
    mask = targets(torch.from_numpy(bank['stable_mask']), ANCHORS, 5).numpy()
    repeat = np.repeat(bank['obs'][:, ANCHORS, None], 5, axis=2)
    np.savez_compressed(path, prediction=prediction, target=target, stable_mask=mask,
                        repeat=repeat, draw=bank['draw'], states=bank['states'])
    score = score_arrays(prediction, target, mask)
    score['repeat'] = score_arrays(repeat, target, mask)
    score['raw'] = path.name
    return score


def matrix(config):
    parents = [dict(id=f'source__{family}__s{seed}', family=family, seed=seed,
                    cues='distinct', mode='source', epochs=config['training']['source_epochs'], parent=None)
               for family in config['families'] for seed in config['seeds']]
    children = [dict(id=f'{cues}__{mode}__{family}__s{seed}', family=family, seed=seed, cues=cues,
                     mode=mode, epochs=0 if mode == 'frozen' else config['training']['adaptation_epochs'],
                     parent=None if mode == 'scratch' else f'source__{family}__s{seed}')
                for cues in config['target_cues'] for mode in config['transfer_modes']
                for family in config['families'] for seed in config['seeds']]
    return parents+children


def train_epoch(model, optimizer, world, maps, case, config, epoch, deadline):
    if time.time() >= deadline-300:
        raise TimeoutError('Original allocation deadline; no extension')
    model.train()
    seed_base = config['training']['source_seed' if case['mode']=='source' else 'adaptation_seed']
    bank = make_bank(world, maps, 'A', seed_base+epoch)
    generator = torch.Generator().manual_seed(config['training']['minibatch_seed']+epoch)
    order = torch.randperm(len(bank['obs']), generator=generator)
    device = next(model.parameters()).device
    total = 0.
    for indices in order.split(config['training']['batch_size']):
        batch = {k: torch.from_numpy(bank[k][indices.numpy()]).to(device) for k in ('obs','motion','mask')}
        optimizer.zero_grad(set_to_none=True)
        loss = loss_for(model, batch, 5, 'prediction')
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
        total += float(loss.detach())*len(indices)
    value = total/len(order)
    if not np.isfinite(value):
        raise FloatingPointError('Nonfinite training loss')
    return value


def prepare(root, output, config):
    """Render actual worlds and validation-only engineering metadata on AWS."""
    from PIL import Image, ImageDraw
    legacy = LegacyModules(root/'legacy_reference')
    worlds = {c: build_world(legacy, c) for c in config['target_cues']}
    source, relocated = worlds['distinct'], worlds['relocated']
    if not np.array_equal(source.states, relocated.states) or not np.array_equal(source.next, relocated.next):
        raise ValueError('Landmark manipulation changes physical transitions')
    output.mkdir(parents=True, exist_ok=False)
    maps = movement_maps(source, 8101)
    canvas = Image.new('RGB', (660, 390), 'white')
    draw = ImageDraw.Draw(canvas)
    records = {}
    for i, (condition, world) in enumerate(worlds.items()):
        env = PredictiveArena('square', condition)
        env.reset(seed=0)
        try:
            canvas.paste(Image.fromarray(env.get_frame(highlight=False, tile_size=15)), (i*330+10, 30))
        finally:
            env.close()
        draw.text((i*330+10, 10), condition+' cues / fixed geometry', fill='black')
        draw.text((i*330+10, 340), 'Same walls, transitions and movement', fill='black')
        records[condition] = {'markers':[{'xy':[int(v) for v in xy],'color':color} for xy,color in world.markers.items()],
            'states':len(world.states), 'view_sha256':hashlib.sha256(world.views.tobytes()).hexdigest(),
            'transition_sha256':hashlib.sha256(world.next.tobytes()).hexdigest()}
        np.savez_compressed(output/f'world_{condition}.npz', states=world.states, next=world.next,
                            views=world.views, maps=maps, stable_mask=world.stable_mask, cue_pixels=world.cue_pixels)
        bank = evaluation_bank(world, maps, config['evaluation']['validation_seed'])
        records[condition]['validation_exposure'] = {'visible_cue_frame_fraction':float((world.cue_pixels[bank['states']]>0).mean()),
            'visible_cue_pixel_fraction':float(world.cue_pixels[bank['states']].mean()/49)}
    canvas.save(output/'arenas.png')
    write_json(output/'preparation.json', {'status':'prepared_validation_only','testing_opened':False,
        'worlds':records, 'cases':matrix(config), 'config':config})


def run(root, output, preparation, config, deadline, archive):
    if config['experiment_id']!='cue-relocation-A10G-v1' or config['resources']['AWS_total_cap_USD']!=20:
        raise ValueError('Wrong authorized study')
    prepared = json.loads((preparation/'preparation.json').read_text())
    if prepared['config'] != config or tuple(config['anchors']) != ANCHORS or time.time() >= deadline-300:
        raise ValueError('Protocol changed after preparation or allocation expired')
    if not torch.cuda.is_available():
        raise RuntimeError('The dedicated A10G is required')
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(8*2**30/torch.cuda.get_device_properties(0).total_memory)
    output.mkdir(parents=True, exist_ok=False)
    legacy = LegacyModules(root/'legacy_reference')
    worlds = {}
    banks = {}
    for cues in config['target_cues']:
        with np.load(preparation/f'world_{cues}.npz', allow_pickle=False) as raw:
            worlds[cues] = SimpleNamespace(legacy=legacy, cues=cues,
                **{key:raw[key].copy() for key in ('states','next','views','stable_mask','cue_pixels')})
            maps = raw['maps'].copy()
        banks[cues] = evaluation_bank(worlds[cues], maps, config['evaluation']['testing_seed'])
        np.savez_compressed(output/f'bank_{cues}.npz', **banks[cues])
    cases = matrix(config)
    rows = {case['id']:dict(case=case, status='not_started') for case in cases}
    write_json(output/'config.json', config)
    write_json(output/'matrix.json', cases)
    source_files = [p for folder in ('src','scripts','configs','tests','legacy_reference')
                    for p in (root/folder).rglob('*') if p.is_file() and p.suffix in ('.py','.yaml','.sh')]
    source_files.append(root/'uv.lock')
    manifest = {str(p.relative_to(root)):hashlib.sha256(p.read_bytes()).hexdigest() for p in source_files}
    write_json(output/'source_manifest.json', manifest)
    source_hash = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()
    protocol_hash = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    def sync():
        used = sum(p.stat().st_size for p in output.rglob('*') if p.is_file())
        if used > config['resources']['output_GiB']*2**30:
            raise MemoryError('Original output cap reached')
        write_json(output/'progress.json', {'rows':list(rows.values()),'bytes':used,'deadline_epoch':deadline})
        archive_directory(output, archive, timeout=120)
    for case in cases:
        row = rows[case['id']]
        if time.time() >= deadline-300:
            row.update(status='deadline_censored', error='Original allocation deadline')
            continue
        directory = output/case['id']
        directory.mkdir()
        contract = dict(case=case, protocol_sha256=protocol_hash, source_sha256=source_hash)
        write_json(directory/'case.json', contract)
        row.update(status='started', protocol_sha256=protocol_hash, source_sha256=source_hash)
        model = optimizer = None
        try:
            if case['parent'] and rows[case['parent']]['status'] != 'complete':
                row.update(status='blocked_parent', parent=case['parent'])
                continue
            model = Predictor(legacy, case['family'], config['width'], case['seed']).to('cuda')
            if case['parent']:
                checkpoint = output/case['parent']/'final.pt'
                model.load_state_dict(torch.load(checkpoint, weights_only=True, map_location='cuda')['model'], strict=True)
                row['parent_checkpoint_sha256'] = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
            optimizer = torch.optim.Adam(model.parameters(), lr=config['training']['learning_rate'])
            save_checkpoint(directory/'initial.pt', model, optimizer, contract, epoch=0)
            curve = []
            def sample(epoch):
                score = evaluate(model, banks[case['cues']], directory/f'epoch_{epoch:03d}.npz')
                curve.append(dict(epoch=epoch, score=score))
                write_json(directory/'curve.json', curve)
            sample(0)
            losses = []
            for epoch in range(case['epochs']):
                losses.append(train_epoch(model, optimizer, worlds[case['cues']], maps, case, config, epoch, deadline))
                write_json(directory/'learning.json', {'epochs':epoch+1,'loss':losses})
                if epoch+1 in config['evaluation']['curve_epochs'] or epoch+1 == case['epochs']:
                    sample(epoch+1)
                if (epoch+1)%5 == 0:
                    print(json.dumps({'id':case['id'],'epoch':epoch+1,'loss':losses[-1]}), flush=True)
            save_checkpoint(directory/'final.pt', model, optimizer, contract, epoch=case['epochs'])
            row.update(status='complete', endpoint=curve[-1]['score'], curve=curve,
                       parameters=sum(p.numel() for p in model.parameters()))
        except TimeoutError as exc:
            row.update(status='deadline_censored', error=str(exc))
        except Exception as exc:
            row.update(status='failed', error=repr(exc))
        finally:
            write_json(directory/'result.json', row)
            del model, optimizer
            torch.cuda.empty_cache()
            sync()
    write_json(output/'completion.json', {'status_counts':dict(Counter(r['status'] for r in rows.values())),
        'declared_jobs':len(cases),'complete_coverage':all(r['status']=='complete' for r in rows.values())})
    sync()
    return all(r['status']=='complete' for r in rows.values())


def recount(output, preparation):
    """One raw recording at a time; no refitting or successful-case selection."""
    calibration = np.zeros((1,1,2,147), dtype=np.float32)
    assert score_arrays(calibration, calibration, np.ones_like(calibration))['future_RGB_MSE']==0
    assert score_arrays(calibration+1, calibration, np.ones_like(calibration))['future_RGB_MSE']==1
    x = np.array([0., 2., 5., 10.])
    assert np.trapezoid(np.ones_like(x), x)/(x[-1]-x[0]) == 1
    assert np.trapezoid(x, x)/(x[-1]-x[0]) == 5
    cases = json.loads((output/'matrix.json').read_text())
    rows = json.loads((output/'progress.json').read_text())['rows']
    errors = []
    source_trace = []
    if {r['case']['id'] for r in rows} != {c['id'] for c in cases}:
        errors.append('Matrix/progress case coverage differs')
    banks = {}
    for cues in ('distinct','relocated'):
        with np.load(output/f'bank_{cues}.npz', allow_pickle=False) as raw:
            banks[cues] = {key:raw[key].copy() for key in ('obs','states','stable_mask')}
        with np.load(preparation/f'world_{cues}.npz', allow_pickle=False) as world:
            bank = banks[cues]
            if (not np.array_equal(bank['obs'], world['views'][bank['states']])
                    or not np.array_equal(bank['stable_mask'], world['stable_mask'][bank['states']])):
                errors.append(f'World/bank trace differs: {cues}')
    for row in rows:
        if row['status'] != 'complete':
            continue
        directory = output/row['case']['id']
        if not (directory/'final.pt').is_file():
            errors.append(str(directory/'final.pt'))
        for point in row['curve']:
            path = directory/point['score']['raw']
            with np.load(path, allow_pickle=False) as raw:
                score = score_arrays(raw['prediction'], raw['target'], raw['stable_mask'])
                baseline = score_arrays(raw['repeat'], raw['target'], raw['stable_mask'])
                bank = banks[row['case']['cues']]
                expected = targets(torch.from_numpy(bank['obs']), ANCHORS, 5).numpy()
                mask = targets(torch.from_numpy(bank['stable_mask']), ANCHORS, 5).numpy()
                repeat = np.repeat(bank['obs'][:, ANCHORS, None], 5, axis=2)
                if (not np.array_equal(raw['target'], expected) or not np.array_equal(raw['stable_mask'], mask)
                        or not np.array_equal(raw['repeat'], repeat) or not np.array_equal(raw['states'], bank['states'])):
                    errors.append('Bank/score trace differs: '+str(path))
            if score != {k:point['score'][k] for k in score} or baseline != point['score']['repeat']:
                errors.append(str(path))
            source_trace.append(str(path.relative_to(output)))
    paired = []
    for cues in ('distinct','relocated'):
        for mode in ('frozen','full','scratch'):
            for seed in (71,72,73):
                pair = [next(r for r in rows if r['case']['id']==f'{cues}__{mode}__{family}__s{seed}')
                        for family in ('rnn','reset')]
                item = dict(cues=cues, mode=mode, seed=seed, sources=[r['case']['id'] for r in pair],
                            status=[r['status'] for r in pair])
                if all(r['status']=='complete' for r in pair):
                    item['endpoint_recurrent_minus_reset'] = pair[0]['endpoint']['future_RGB_MSE']-pair[1]['endpoint']['future_RGB_MSE']
                    item['initial_recurrent_minus_reset'] = pair[0]['curve'][0]['score']['future_RGB_MSE']-pair[1]['curve'][0]['score']['future_RGB_MSE']
                    item['initial_recurrent_minus_reset_by_offset'] = (
                        np.array(pair[0]['curve'][0]['score']['future_RGB_MSE_by_offset'])
                        -np.array(pair[1]['curve'][0]['score']['future_RGB_MSE_by_offset'])).tolist()
                    item['initial_stable_recurrent_minus_reset'] = pair[0]['curve'][0]['score']['stable_scene_MSE']-pair[1]['curve'][0]['score']['stable_scene_MSE']
                    for row in pair:
                        points = row['curve']
                        if len(points)>1:
                            x = np.array([p['epoch'] for p in points])
                            y = np.array([p['score']['future_RGB_MSE'] for p in points])
                            row['adaptation_average_RGB_MSE'] = float(np.trapezoid(y, x)/(x[-1]-x[0]))
                    if mode != 'frozen':
                        item['adaptation_average_recurrent_minus_reset'] = pair[0]['adaptation_average_RGB_MSE']-pair[1]['adaptation_average_RGB_MSE']
                paired.append(item)
    groups = []
    for cues in ('distinct','relocated'):
        for mode in ('frozen','full','scratch'):
            for family in ('rnn','reset'):
                selected = [r for r in rows if r['case']['cues']==cues and r['case']['mode']==mode
                            and r['case']['family']==family]
                complete = [r for r in selected if r['status']=='complete']
                group = dict(cues=cues, mode=mode, family=family, declared_seeds=[r['case']['seed'] for r in selected],
                             completed_seeds=[r['case']['seed'] for r in complete], sources=[r['case']['id'] for r in selected])
                fields = {'initial_RGB_MSE':[r['curve'][0]['score']['future_RGB_MSE'] for r in complete],
                    'initial_stable_scene_MSE':[r['curve'][0]['score']['stable_scene_MSE'] for r in complete],
                    'endpoint_RGB_MSE':[r['endpoint']['future_RGB_MSE'] for r in complete],
                    'endpoint_stable_scene_MSE':[r['endpoint']['stable_scene_MSE'] for r in complete],
                    'repeat_RGB_MSE':[r['endpoint']['repeat']['future_RGB_MSE'] for r in complete]}
                if mode != 'frozen':
                    fields['adaptation_average_RGB_MSE'] = [r['adaptation_average_RGB_MSE'] for r in complete]
                group['metrics'] = {key:None if not values or any(v is None for v in values) else
                    {'mean':float(np.mean(values)), 'min':min(values), 'max':max(values), 'n':len(values)}
                    for key,values in fields.items()}
                groups.append(group)
    report = {'declared_jobs':len(cases), 'status_counts':dict(Counter(r['status'] for r in rows)),
        'complete_coverage':len(rows)==len(cases) and all(r['status']=='complete' for r in rows),
        'score_mismatches':errors,'raw_source_trace':source_trace,'seed_ids':[71,72,73],
        'paired':paired,'groups':groups,'rows':rows,
        'exposure':json.loads((preparation/'preparation.json').read_text())['worlds'],
        'replicate_unit':'network seed; shared source parents; no pixel p-values'}
    write_json(output/'recount.json', report)
    print(json.dumps({k:report[k] for k in ('declared_jobs','status_counts','complete_coverage','score_mismatches','seed_ids')}), flush=True)
    return not errors and report['complete_coverage']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('prepare','run','recount'))
    parser.add_argument('--root', type=Path, default=Path('.'))
    parser.add_argument('--config', type=Path, default=Path('configs/protocols/cue_relocation_A10G.yaml'))
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--preparation', type=Path)
    parser.add_argument('--deadline-utc')
    parser.add_argument('--archive')
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text())
    if args.phase=='prepare':
        prepare(args.root, args.output, config)
    elif args.phase=='run':
        deadline = datetime.fromisoformat(args.deadline_utc.replace('Z','+00:00')).timestamp()
        if not run(args.root,args.output,args.preparation,config,deadline,args.archive):
            raise SystemExit(2)
    elif not recount(args.output, args.preparation):
        raise SystemExit(2)


if __name__=='__main__':
    main()
