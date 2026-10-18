"""Expanded predictive study, separate from every frozen pilot.

Peak bank: 1296 states x 64 frames x 157 values x 4 bytes = 52.1 MB.
One world and its two training banks are resident at once. A model and at most
256 x 5 x 16 x 500 x 4 bytes of window activity are live, before autograd.
The worker enforces 12 GiB host memory and 8 GiB CUDA memory. Raw recordings
stream per job; no ensemble of model states or quadratic population matrix.
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn

from map_dynamics.diagnostics import C2World
from map_dynamics.legacy import LegacyModules
from map_dynamics.predictive_movement import movement_maps, trajectory_bank, make_model
from map_dynamics.predictive_movement import save_checkpoint, load_checkpoint
from map_dynamics.replay import write_json
from map_dynamics.s3_archive import archive_directory

ANCHORS = (15, 23, 31, 39, 47)
MAX_HORIZON = 15


def block_order(name):
    return {'AB': ['A']*4+['B']*4, 'BA': ['B']*4+['A']*4,
            'interleaved': ['A','B']*4}[name]


def make_bank(world, maps, regime, seed, *, frames=64, cue=None, sampling='permutation'):
    if sampling == 'permutation':
        states, obs, motion = trajectory_bank(world, maps, regime, seed, frames=frames)
    elif sampling == 'primitive':
        # Hold action probabilities fixed across layouts. Regenerating a global
        # matching after adding a wall would change policy far from that wall.
        rng=np.random.default_rng(seed)
        probabilities=[.2,.05,.65,.1] if regime=='A' else [.05,.2,.65,.1]
        actions=rng.choice(4,size=frames-1,p=probabilities)
        states=np.empty((len(world.states),frames),dtype=np.int64)
        states[:,0]=np.arange(len(world.states))
        motion=np.zeros((len(states),frames,10),dtype=np.float32)
        for t,action in enumerate(actions,start=1):
            states[:,t]=world.next[states[:,t-1],action]
            motion[:,t,0]=np.linalg.norm(world.states[states[:,t],:2]-world.states[states[:,t-1],:2],axis=1)
            motion[:,t,5+action]=1
        motion[:,:,1:5]=world.legacy.headings._matrix('axis').T[world.states[states,2]]
        obs=world.views[states].copy()
    else:
        raise ValueError('Unknown trajectory sampling contract')
    mask = np.ones_like(obs, dtype=np.float32)
    if cue is not None:
        true, false = world.cue_views
        changes = (true != world.views) | (false != world.views)
        rng = np.random.default_rng(seed+700000)
        visible = changes[states].any(axis=-1)
        position = (world.states[states, 1]-1)/17
        field = position if cue.endswith('up') else 1-position
        if cue.startswith('visibility'):
            alpha = .1+.9*field
            reliability = np.ones_like(field)
        else:
            alpha = np.ones_like(field)
            reliability = .5+.5*field
        if cue == 'visibility_uniform':
            alpha[:] = .55
        if cue == 'reliability_uniform':
            reliability[:] = .75
        correct = np.ones(len(states), dtype=bool)
        for t in range(frames):
            entered = visible[:, t] & (True if t == 0 else ~visible[:, t-1])
            correct[entered] = rng.random(entered.sum()) < reliability[entered, t]
            chosen = np.where(correct[:, None], true[states[:, t]], false[states[:, t]])
            obs[:, t] += alpha[:, t, None]*(chosen-obs[:, t])
        # The fixed mask removes both possible marker colors from every target.
        mask[changes[states]] = 0
    return {'states':states, 'obs':obs, 'motion':motion, 'mask':mask}


def evaluation_bank(world, maps, regime, seed, *, cue=None, sampling='permutation'):
    """Eight independent map-sequence draws, each with eight spatial twin pairs."""
    chunks = []
    for draw in range(8):
        bank = make_bank(world, maps, regime, seed+draw, cue=cue,sampling=sampling)
        rng = np.random.default_rng(seed+1000+draw)
        candidates=np.flatnonzero(world.context == 0)
        if sampling=='primitive':
            # Shared physical starting pool excludes every planned barrier.
            blocked={(6+shift,y) for shift in (1,2,3) for y in range(4,9)}
            blocked|={(19-x,19-y) for x,y in list(blocked)}
            candidates=np.array([i for i in candidates if tuple(world.states[i,:2]) not in blocked])
        first = rng.choice(candidates, 8, replace=False)
        keep = np.concatenate([first, world.twin[first]])
        chunks.append({k:v[keep] for k,v in bank.items()})
    result = {k:np.concatenate([b[k] for b in chunks]) for k in chunks[0]}
    result['draw'] = np.repeat(np.arange(8), 16)
    return result


class Predictor(nn.Module):
    """Native cell/rollout controls plus explicitly different direct predictors."""
    def __init__(self, legacy, family, width, seed):
        super().__init__()
        self.family, self.width = family, width
        torch.manual_seed(seed)
        if family in ('linear', 'mlp'):
            self.head = (nn.Linear(157, 147*MAX_HORIZON) if family == 'linear' else
                         nn.Sequential(nn.Linear(157, 24), nn.ReLU(), nn.Linear(24,147*MAX_HORIZON)))
        elif family == 'gru':
            self.cell = nn.GRUCell(157, width)
            self.head = nn.Linear(width,147)
        else:
            self.native = make_model(legacy, hidden=width, horizon=MAX_HORIZON, seed=seed, device='cpu')

    def forecast(self, obs, motion, anchors=ANCHORS, horizon=5):
        if not 1 <= horizon <= MAX_HORIZON or min(anchors) < 15 or max(anchors)+horizon >= obs.shape[1]:
            raise ValueError('Forecast anchors/horizon violate the fixed bank contract')
        indices = torch.as_tensor(anchors, device=obs.device)
        x = torch.cat([obs, motion], dim=-1)
        if self.family in ('linear','mlp'):
            current = x[:, indices]
            activity = current if self.family == 'linear' else self.head[:2](current)
            return self.head(current).reshape(len(obs),len(anchors),MAX_HORIZON,147)[:,:,:horizon], activity
        window = {'reset':1,'window4':4,'window16':16}.get(self.family)
        if window is not None:
            prefix = torch.stack([x[:, a-window+1:a+1] for a in anchors], dim=1)
            prefix = prefix.reshape(len(obs)*len(anchors), window,157)
        else:
            prefix = x[:, :max(anchors)+1]
        hidden = prefix.new_zeros(len(prefix),self.width)
        if self.family == 'gru':
            history=[]
            for frame in prefix.unbind(1):
                hidden=self.cell(frame,hidden)
                history.append(hidden)
            states=torch.stack(history,dim=1)[:,indices]
        else:
            zeros=prefix.new_zeros(len(prefix),prefix.shape[1],self.width)
            history=self.native._forward_main_trajectory(prefix[:,:,:147],prefix[:,:,147:],
                        state=hidden,noise_main=zeros)
            states=(history[:,-1].reshape(len(obs),len(anchors),self.width)
                    if window is not None else history[:,indices])
        hidden=states.reshape(-1,self.width)
        zeros=x.new_zeros(len(hidden),157)
        predictions=[]
        for _ in range(horizon):
            if self.family == 'gru':
                hidden=self.cell(zeros,hidden)
                predicted=self.head(hidden)
            else:
                hidden,_=self.native.rnn.cell(zeros,torch.zeros_like(hidden),(hidden,0))
                predicted=self.native.outlayer(hidden)
            predictions.append(predicted.reshape(len(obs),len(anchors),147))
        return torch.stack(predictions,dim=2), states

    def freeze_core(self):
        for name,p in self.named_parameters():
            p.requires_grad_('outlayer' in name if hasattr(self,'native') else name.startswith('head'))


def expected_futures(views, maps, probability, horizon):
    futures=[]
    last=views.astype(np.float64)
    for _ in range(horizon):
        last=probability*last[maps[0]]+(1-probability)*last[maps[1]]
        futures.append(last)
    return np.stack(futures)


def observer_forecasts(world, maps, bank, regime, anchors, horizon):
    """Exact observer for actual transitions and complete arrival motion.

    The observer never reads bank['states']. Its prior is uniform over states,
    as guaranteed by the permutation generator. Future map choices are unknown.
    """
    probability=.9 if regime == 'A' else .1
    n=len(world.states)
    heading=world.legacy.headings._matrix('axis').T[world.states[:,2]].astype(np.float32)
    signatures={}
    for state in range(n):
        key=world.views[state].tobytes()+heading[state].tobytes()
        signatures.setdefault(key,[]).append(state)
    speed=np.stack([np.linalg.norm(world.states[dest,:2]-world.states[:,:2],axis=1) for dest in maps])
    actions=np.stack([np.argmax(world.next == dest[:,None],axis=1) for dest in maps])
    for j in range(2):
        actions[j,maps[j] == np.arange(n)]=3
    future=expected_futures(world.views,maps,probability,horizon)
    full=np.empty((len(bank['obs']),len(anchors),horizon,147),dtype=np.float64)
    current=np.empty_like(full)
    prior=np.full(n,1/n)
    for row,(obs,motion) in enumerate(zip(bank['obs'],bank['motion'])):
        belief=prior.copy()
        for t in range(max(anchors)+1):
            key=obs[t].tobytes()+motion[t,1:5].tobytes()
            candidates=signatures.get(key,[])
            likelihood=np.zeros(n)
            likelihood[candidates]=1
            if t:
                arriving_action=int(motion[t,5:9].argmax())
                weights=[p*((speed[j] == motion[t,0]) & (actions[j] == arriving_action))
                         for j,p in enumerate((probability,1-probability))]
                propagated=sum(np.bincount(maps[j],weights=belief*weights[j],minlength=n) for j in range(2))
                local=sum(np.bincount(maps[j],weights=prior*weights[j],minlength=n) for j in range(2))*likelihood
                belief=propagated*likelihood
            else:
                belief*=likelihood
                local=belief.copy()
            if belief.sum() == 0 or local.sum() == 0:
                raise ValueError('Observation has zero probability under the declared exact model')
            belief/=belief.sum()
            local/=local.sum()
            if t in anchors:
                a=anchors.index(t)
                for target,posterior in ((full,belief),(current,local)):
                    nonzero=np.flatnonzero(posterior)
                    target[row,a]=(future[:,nonzero]*posterior[nonzero][None,:,None]).sum(axis=1)
    return full,current


def build_world(legacy, name):
    barriers=[]
    if name.startswith('barrier'):
        shift=int(name[-1])
        first=[(6+shift,y) for y in range(4,9)]
        barriers=first+[(19-x,19-y) for x,y in first]
    world=C2World(legacy,barriers=barriers)
    if name in ('distinct','recolor','cues'):
        from minigrid.core.world_object import Floor
        env=legacy.arenas.PixelObsWrapper(legacy.arenas.SymmetryArena(
            shape='square',size=18,U=4,F=7,seed=0,symmetry_condition='s2'),tile_size=1)
        env.reset(seed=0)
        inner=env.unwrapped
        original=copy.deepcopy(inner.grid)
        def render(grid):
            inner.grid=grid
            out=np.empty_like(world.views)
            for i,(x,y,h) in enumerate(world.states):
                inner.agent_pos,inner.agent_dir=np.array([x,y]),int(h)
                out[i]=env.observation(inner.gen_obs())['image'].reshape(-1).astype(np.float32)/255
            return out
        if name == 'cues':
            tables=[]
            for truthful in (True,False):
                grid=copy.deepcopy(original)
                for x,y in [(x,y) for x in (4,5,14,15) for y in (4,5,14,15) if (x<9)==(y<9)]:
                    grid.set(x,y,Floor('red' if ((y<9)==truthful) else 'blue'))
                tables.append(render(grid))
            world.cue_views=tables
        else:
            grid=copy.deepcopy(original)
            for x in range(1,19):
                for y in range(1,19):
                    tile=grid.get(x,y)
                    if tile.color != 'grey' and (name == 'recolor' or y>9):
                        tile.color={'red':'blue','blue':'green','green':'yellow','yellow':'red'}.get(tile.color,'purple')
            world.views=render(grid)
        env.close()
    return world


def cases(config):
    """Freeze the full job denominator before testing; parents are explicit."""
    result=[]
    def add(experiment, family='rnn', regime='A', world='base', horizon=5, **extra):
        for seed in config['seeds']:
            item=dict(experiment=experiment,family=family,regime=regime,world=world,
                      horizon=horizon,width=128,seed=seed,epochs=40,objective='prediction',optimizer='Adam',**extra)
            if family == 'gru':
                item['width']=67
            if item.get('control') == 'rnn500':
                item['width']=500
            parts=[experiment,world,family,regime,'h'+str(horizon),extra.get('cue',''),
                   extra.get('schedule',''),extra.get('mode',''),extra.get('control',''),'s'+str(seed)]
            item['id']='__'.join(str(x) for x in parts if x)
            result.append(item)
    for regime in ('A','B'):
        for family in config['experiments']['P1']['families']:
            add('P1',family,regime)
        for horizon in (1,15):
            for family in ('rnn','window16'):
                add('P3',family,regime,horizon=horizon)
    for world in config['experiments']['P4']['worlds']:
        for family in ('rnn','window16','reset'):
            add('P4',family,world=world)
    for cue in config['experiments']['P5']['fields']:
        for family in ('rnn','window16','reset'):
            add('P5',family,world='cues',cue=cue)
    for schedule in ('AB','BA','interleaved'):
        add('P6',schedule=schedule,mode='parent')
        for mode in ('continued','reset'):
            add('P6',schedule=schedule,mode=mode)
    for world in config['experiments']['P7']['worlds']:
        for mode in ('frozen','head','full','scratch'):
            add('P7',world=world,mode=mode)
        add('P7','mlp',world=world,mode='local_scratch')
        add('P7','reset',world=world,mode='full')
    for control in ('gru67','rnn500','reconstruction','SGD','shuffle'):
        add('P8','gru' if control == 'gru67' else 'rnn',control=control)
    for item in result:
        item['sampling']='primitive' if item['experiment'] in ('P4','P7') else 'permutation'
        if item.get('mode') in ('continued','reset'):
            item['epochs']=config['training']['common_adaptation_epochs']
        if item['experiment'] == 'P7':
            item['epochs']=0 if item['mode'] == 'frozen' else config['training']['transfer_epochs']
        if item.get('control') == 'reconstruction':
            item['objective']='reconstruction'
        if item.get('control') == 'SGD':
            item['optimizer']='SGD'
    if len({item['id'] for item in result}) != len(result):
        raise ValueError('Duplicate output writers')
    return result


def tensors(bank, device):
    return {key:torch.from_numpy(bank[key]).to(device) for key in ('obs','motion','mask')}


def targets(obs, anchors, horizon):
    return torch.stack([obs[:,a+1:a+horizon+1] for a in anchors],dim=1)


def loss_for(model, bank, horizon, objective):
    forecast, activity=model.forecast(bank['obs'],bank['motion'],ANCHORS,horizon)
    if objective == 'reconstruction':
        forecast=model.native.outlayer(activity)[:,:,None]
        expected=bank['obs'][:,ANCHORS][:,:,None]
        weight=bank['mask'][:,ANCHORS][:,:,None]
    else:
        expected=targets(bank['obs'],ANCHORS,horizon)
        weight=targets(bank['mask'],ANCHORS,horizon)
    return ((forecast-expected).square()*weight).sum()/weight.sum()


def model_optimizer(legacy, case, device):
    model=Predictor(legacy,case['family'],case['width'],case['seed']).to(device)
    rate=.01 if case['optimizer'] == 'SGD' else .001
    optimizer=getattr(torch.optim,case['optimizer'])(model.parameters(),lr=rate)
    return model,optimizer


def train_epochs(model, optimizer, world, maps, case, batch_size, config, destination, deadline, callback=None):
    model.train()
    start=time.monotonic()
    losses=[]
    for epoch in range(case['epochs']):
        if time.time() >= deadline-300:
            raise TimeoutError('Original allocation deadline; no extension')
        if case['experiment'] == 'P6':
            regime=(block_order(case['schedule'])[epoch//5] if case['mode'] == 'parent'
                    else ('A' if epoch%2 == 0 else 'B'))
            bank_epoch=(epoch%5)+5*(epoch//5//4) if case['mode'] == 'parent' else epoch
            # Each schedule uses exactly the same five A and five B banks,
            # each four times; ordering changes while the block multiset stays fixed.
            if case['mode'] == 'parent':
                bank_epoch=epoch%5
        else:
            regime=case['regime']
            bank_epoch=epoch
        seed_base=(4000000 if case['experiment'] == 'P7' else 1000000)
        if case['experiment'] == 'P6' and case['mode'] != 'parent':
            seed_base=1500000
        bank=make_bank(world,maps,regime,seed_base+bank_epoch,cue=case.get('cue'),sampling=case['sampling'])
        if case.get('control')=='shuffle':
            rng=np.random.default_rng(44000000+bank_epoch)
            order=np.stack([rng.permutation(64) for _ in bank['obs']])
            bank={key:np.take_along_axis(value,order[(...,)+(None,)*(value.ndim-2)],axis=1) for key,value in bank.items()}
        if epoch==0:
            counts=np.bincount(bank['states'].ravel(),minlength=len(world.states))
            write_json(destination/'data_contract.json',{'sampling':case['sampling'],'first_epoch_seed':seed_base+bank_epoch,
                       'first_epoch_visits_min':int(counts.min()),'first_epoch_visits_max':int(counts.max()),
                       'uniform_exposure_claim':case['sampling']=='permutation' and case.get('control')!='shuffle',
                       'initial_states':'Every valid state once; evaluation primitive arms share a physical starting pool.'})
        data=tensors(bank,next(model.parameters()).device)
        generator=torch.Generator().manual_seed(6000000+bank_epoch)
        order=torch.randperm(len(data['obs']),generator=generator)
        total=data['obs'].new_zeros(())
        for index in order.split(batch_size):
            optimizer.zero_grad(set_to_none=True)
            index=index.to(data['obs'].device)
            batch={key:value[index] for key,value in data.items()}
            loss=loss_for(model,batch,case['horizon'],case['objective'])
            loss.backward()
            nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],1.,error_if_nonfinite=True)
            optimizer.step()
            total+=loss.detach()*len(index)
        value=float(total/len(order))
        if not np.isfinite(value):
            raise FloatingPointError('Nonfinite training loss')
        losses.append(value)
        if (epoch+1)%5 == 0 or epoch+1 == case['epochs']:
            write_json(destination/'learning.json',{'epochs':epoch+1,'loss':losses,'elapsed_seconds':time.monotonic()-start})
            print(json.dumps({'job':case['id'],'epoch':epoch+1,'loss':value}),flush=True)
        if callback is not None and epoch+1 in (2,5,10):
            callback(epoch+1)
            model.train()
        del data,bank
    return {'epochs':case['epochs'],'seconds':time.monotonic()-start,'loss':losses}


def evaluate(model, bank, horizon, output, *, batch_size, anchors=ANCHORS):
    model.eval()
    predicted=[]
    activity=[]
    device=next(model.parameters()).device
    with torch.inference_mode():
        for start in range(0,len(bank['obs']),batch_size):
            obs=torch.from_numpy(bank['obs'][start:start+batch_size]).to(device)
            motion=torch.from_numpy(bank['motion'][start:start+batch_size]).to(device)
            forecast,state=model.forecast(obs,motion,anchors,horizon)
            predicted.append(forecast.cpu().numpy())
            activity.append(state.cpu().numpy())
    prediction=np.concatenate(predicted)
    expected=targets(torch.from_numpy(bank['obs']),anchors,horizon).numpy()
    weight=targets(torch.from_numpy(bank['mask']),anchors,horizon).numpy()
    repeat=np.repeat(bank['obs'][:,anchors,None],horizon,axis=2)
    np.savez_compressed(output,prediction=prediction,target=expected,mask=weight,repeat=repeat,
                        activity=np.concatenate(activity),draw=bank['draw'])
    if not np.isfinite(prediction).all():
        raise FloatingPointError('Nonfinite forecasts')
    axes=(0,1,3)
    by_offset=(((prediction-expected)**2*weight).sum(axis=axes)/weight.sum(axis=axes)).tolist()
    return {'future_RGB_MSE_by_offset':by_offset,'future_RGB_MSE':float(np.mean(by_offset)),
            'complete_RGB_MSE':float(np.mean((prediction-expected)**2)),
            'repeat_RGB_MSE':float(np.mean(((repeat-expected)**2*weight).sum(axis=axes)/weight.sum(axis=axes))),
            'trajectories':len(prediction),'independent_movement_draws':len(np.unique(bank['draw'])),
            'raw':output.name}


def analyze_aliases(world, maps, bank, regime, output):
    """P2 tests natural aliases, not analyst-imposed latent labels."""
    full,local=observer_forecasts(world,maps,bank,regime,ANCHORS,5)
    future=expected_futures(world.views,maps,.9 if regime == 'A' else .1,5)
    groups={}
    histories={}
    for row in range(len(bank['obs'])):
        for a,t in enumerate(ANCHORS):
            key=bank['obs'][row,t].tobytes()+bank['motion'][row,t].tobytes()
            groups.setdefault(key,[]).append((row,a))
            prefix=bank['obs'][row,:t+1].tobytes()+bank['motion'][row,:t+1].tobytes()
            histories.setdefault(prefix,[]).append((row,a))
    positive=[]
    for group in groups.values():
        first=group[0]
        for second in group[1:]:
            if np.max(np.abs(full[first]-full[second])) > 1e-7:
                positive.append([*first,*second])
                break
    impossible=[]
    for group in histories.values():
        first=group[0]
        s0=bank['states'][first[0],ANCHORS[first[1]]]
        for second in group[1:]:
            s1=bank['states'][second[0],ANCHORS[second[1]]]
            if np.max(np.abs(future[:,s0]-future[:,s1])) > 1e-7:
                if not np.allclose(full[first],full[second],atol=1e-10):
                    raise ValueError('Identical histories yield unequal exact observer predictions')
                impossible.append([*first,*second])
                break
    target=targets(torch.from_numpy(bank['obs']),ANCHORS,5).numpy()
    np.savez_compressed(output/'observer.npz',history=full,current=local,target=target,
                        positive_pairs=np.asarray(positive,dtype=np.int64).reshape(-1,4),
                        impossible_pairs=np.asarray(impossible,dtype=np.int64).reshape(-1,4))
    result={'positive_input_twin_groups':len(positive),'impossible_history_groups':len(impossible),
            'history_MSE':float(np.mean((full-target)**2)), 'current_input_MSE':float(np.mean((local-target)**2)),
            'boundary':'Actual map policy and full arrival inputs; no true state supplied to the observer. Policy asymmetry can reveal hidden location.'}
    write_json(output/'observer.json',result)
    return result


def predictive_challenges(world,maps,regime,seed):
    """Prespecified challenge selection from inputs and exact future models.

    Positive histories occur under the actual permutation stream. Negative
    histories are an explicit legal no-op intervention through anchor47.
    Selection never uses a trained model or a realized future prediction error.
    At most eight pairs from each of eight independent draws are retained.
    """
    probability=.9 if regime=='A' else .1
    future=expected_futures(world.views,maps,probability,15)
    second=expected_futures(world.views.astype(np.float64)**2,maps,probability,15)
    heading=world.legacy.headings._matrix('axis').T[world.states[:,2]].astype(np.float32)
    groups={}
    for i in range(len(world.states)):
        groups.setdefault(world.views[i].tobytes()+heading[i].tobytes(),[]).append(i)
    pairs=[]
    for group in groups.values():
        for other in group[1:]:
            if np.max(np.abs(future[:5,group[0]]-future[:5,other]))>1e-7:
                pairs.append((group[0],other))
                break
        if len(pairs)==8:
            break
    if not np.array_equal(world.next[:,3],np.arange(len(world.states))):
        raise ValueError('The impossible-history control needs a legal no-op')
    chunks={'positive':[],'impossible':[]}
    truth={'positive':[],'current':[],'impossible':[],'risk':[]}
    for draw in range(8):
        bank=make_bank(world,maps,regime,seed+draw)
        signatures={}
        for row in range(len(bank['obs'])):
            key=bank['obs'][row,47].tobytes()+bank['motion'][row,47].tobytes()
            signatures.setdefault(key,[]).append(row)
        candidates=[]
        for group in signatures.values():
            first=group[0]
            for other in group[1:]:
                s0,s1=bank['states'][[first,other],47]
                if np.max(np.abs(future[:5,s0]-future[:5,s1]))>1e-7:
                    candidates.append((first,other))
                    break
            if len(candidates)==64:
                break
        if candidates:
            indices=np.array(candidates).ravel()
            subset={k:v[indices] for k,v in bank.items()}
            full,current=observer_forecasts(world,maps,subset,regime,(47,),15)
            keep=[]
            for pair in range(len(candidates)):
                if np.max(np.abs(full[2*pair,0,:5]-full[2*pair+1,0,:5]))>1e-7:
                    keep.extend([2*pair,2*pair+1])
                if len(keep)==16:
                    break
            if keep:
                selected={k:v[keep] for k,v in subset.items()}
                selected['draw']=np.full(len(keep),draw,dtype=np.int64)
                chunks['positive'].append(selected)
                truth['positive'].append(full[keep,0])
                truth['current'].append(current[keep,0])
        if pairs:
            starts=np.array(pairs).ravel()
            states=np.repeat(starts[:,None],64,axis=1)
            motion=np.zeros((len(starts),64,10),dtype=np.float32)
            motion[:,1:48,8]=1
            rng=np.random.default_rng(seed+10000+draw)
            for t in range(48,64):
                which=int(rng.random()>=probability)
                source=states[:,t-1]
                states[:,t]=maps[which,source]
                action=np.argmax(world.next[source] == states[:,t,None],axis=1)
                action[states[:,t] == source]=3
                motion[:,t,0]=np.linalg.norm(world.states[states[:,t],:2]-world.states[source,:2],axis=1)
                motion[:,t,5:9]=np.eye(4,dtype=np.float32)[action]
            motion[:,:,1:5]=heading[states]
            obs=world.views[states].copy()
            if not np.array_equal(obs[::2,:48],obs[1::2,:48]) or not np.array_equal(motion[::2,:48],motion[1::2,:48]):
                raise ValueError('Impossible-history pairs expose unequal histories')
            chunks['impossible'].append({'states':states,'obs':obs,'motion':motion,
                    'mask':np.ones_like(obs),'draw':np.full(len(starts),draw,dtype=np.int64)})
            means=[]
            risks=[]
            for s0,s1 in pairs:
                mean=(future[:,s0]+future[:,s1])/2
                risk=((second[:,s0]+second[:,s1])/2-mean**2).mean(axis=-1)
                if risk.min() < -1e-12:
                    raise ValueError('Negative analytic squared-error risk')
                means.extend([mean,mean])
                risks.append(np.maximum(risk,0))
            truth['impossible'].append(np.stack(means))
            truth['risk'].append(np.mean(risks,axis=0))
    banks={name:({k:np.concatenate([b[k] for b in parts]) for k in parts[0]} if parts else None)
           for name,parts in chunks.items()}
    oracles={'positive':{'mean':np.concatenate(truth['positive']),'current_mean':np.concatenate(truth['current'])}
             if truth['positive'] else None,
             'impossible':{'mean':np.concatenate(truth['impossible']),'risk':np.mean(truth['risk'],axis=0)}
             if truth['impossible'] else None}
    return banks,oracles


def render_designs(legacy, output):
    """Actual MiniGrid scenes and declared sensor fields, before training."""
    from PIL import Image, ImageDraw
    from minigrid.core.world_object import Wall,Floor
    names=['base','distinct','recolor','barrier1','barrier2','barrier3','visibility_up','reliability_up']
    canvas=Image.new('RGB',(4*280,2*320),'white')
    draw=ImageDraw.Draw(canvas)
    for k,name in enumerate(names):
        env=legacy.arenas.SymmetryArena(shape='square',size=18,U=4,F=7,seed=0,symmetry_condition='s2')
        env.reset(seed=0)
        if name.startswith('barrier'):
            shift=int(name[-1])
            first=[(6+shift,y) for y in range(4,9)]
            for x,y in first+[(19-x,19-y) for x,y in first]:
                env.grid.set(x,y,Wall())
        if name in ('distinct','recolor'):
            for x in range(1,19):
                for y in range(1,19):
                    tile=env.grid.get(x,y)
                    if tile.color != 'grey' and (name == 'recolor' or y>9):
                        tile.color={'red':'blue','blue':'green','green':'yellow','yellow':'red'}.get(tile.color,'purple')
        if name.endswith('_up'):
            for x,y in [(x,y) for x in (4,5,14,15) for y in (4,5,14,15) if (x<9)==(y<9)]:
                env.grid.set(x,y,Floor('red' if y<9 else 'blue'))
        frame=Image.fromarray(env.get_frame(highlight=False,tile_size=12,agent_pov=False))
        x,y=(k%4)*280,(k//4)*320
        canvas.paste(frame,(x+20,y+32))
        draw.text((x+20,y+12),name,fill='black')
        if name.endswith('_up'):
            draw.text((x+20,y+280),'Sensor field rises with row.',fill='black')
            draw.text((x+20,y+295),'Reflected control reverses the field.',fill='black')
        env.close()
    canvas.save(output/'arena_designs.png')
    world=build_world(legacy,'cues')
    maps=movement_maps(world,8101)
    fields=['visibility_uniform','visibility_up','visibility_down',
            'reliability_uniform','reliability_up','reliability_down']
    images=Image.new('RGB',(680,6*180),'white')
    labels=ImageDraw.Draw(images)
    # Stimulus examples use fixed extremes of visible physical row, before any
    # model result. Each column keeps identical state/history across fields.
    base=make_bank(world,maps,'A',2000200,cue=fields[0])
    visible=np.any(base['mask']==0,axis=-1)
    positions=np.argwhere(visible)
    order=np.argsort(world.states[base['states'][visible],1],kind='stable')
    selected=[positions[order[0]],positions[order[-1]]]
    for row,field in enumerate(fields):
        bank=make_bank(world,maps,'A',2000200,cue=field)
        labels.text((10,row*180+10),field,fill='black')
        for col,(trajectory,t) in enumerate(selected):
            state=bank['states'][trajectory,t]
            rgb=(bank['obs'][trajectory,t].reshape(7,7,3)*255).clip(0,255).astype(np.uint8)
            images.paste(Image.fromarray(rgb).resize((140,140),resample=Image.Resampling.NEAREST),
                         (300+col*185,row*180+10))
            labels.text((300+col*185,row*180+153),'state '+str(int(state))+'; t '+str(int(t)),fill='black')
    images.save(output/'actual_sensory_inputs.png')


def benchmark(legacy, output, device):
    world=build_world(legacy,'base')
    maps=movement_maps(world,8101)
    bank=evaluation_bank(world,maps,'A',2000000)
    rows=[]
    for batch in (128,256):
        for family in ('rnn','window16'):
            case={'family':family,'width':128,'seed':919,'optimizer':'Adam'}
            model,opt=model_optimizer(legacy,case,device)
            index=np.arange(batch)%len(bank['obs'])
            data=tensors({k:bank[k][index] for k in ('obs','motion','mask')},device)
            for _ in range(2):
                opt.zero_grad(set_to_none=True)
                loss_for(model,data,5,'prediction').backward()
                opt.step()
            torch.cuda.synchronize()
            start=time.monotonic()
            for _ in range(4):
                opt.zero_grad(set_to_none=True)
                loss_for(model,data,5,'prediction').backward()
                opt.step()
            torch.cuda.synchronize()
            rows.append({'batch':batch,'family':family,'seconds':time.monotonic()-start,
                         'examples':4*batch,'cuda_peak_bytes':torch.cuda.max_memory_allocated()})
            del model,opt,data
            torch.cuda.empty_cache()
    throughput={b:sum(r['examples'] for r in rows if r['batch']==b)/sum(r['seconds'] for r in rows if r['batch']==b) for b in (128,256)}
    result={'rows':rows,'aggregate_examples_per_second':throughput,'selected_batch':max(throughput,key=throughput.get),
            'selection':'Validation-only throughput; no test metric inspected; float32 and native cell preserved.'}
    write_json(output/'benchmark.json',result)
    return result['selected_batch']


def run(root, config, output, *, deadline, archive, preparation=None, prepare=False):
    root,output=Path(root),Path(output)
    if (config['experiment_id'] != 'predictive-expansion-A10G-v1'
            or config['seeds'] != [41,42,43] or tuple(config['anchors']) != ANCHORS
            or config['frames'] != 64 or config['training']['epochs'] != 40
            or config['resources']['AWS_total_cap_USD'] != 50
            or config['resources']['maximum_instance_seconds'] != 28800
            or config['resources']['output_GiB'] != 4
            or deadline-time.time() > 28800):
        raise ValueError('Expanded campaign differs from its authorized contract')
    if not torch.cuda.is_available():
        raise RuntimeError('The expanded campaign requires its approved A10G')
    device='cuda'
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(8*2**30/torch.cuda.get_device_properties(0).total_memory)
    output.mkdir(parents=True,exist_ok=False)
    legacy=LegacyModules(root/'legacy_reference')
    protocol_hash=hashlib.sha256(json.dumps(config,sort_keys=True).encode()).hexdigest()
    if prepare:
        render_designs(legacy,output)
        batch=benchmark(legacy,output,device)
        world=build_world(legacy,'base')
        maps=movement_maps(world,8101)
        coverage={}
        challenge_coverage={}
        for regime in ('A','B'):
            folder=output/('validation_alias_'+regime)
            folder.mkdir()
            bank=evaluation_bank(world,maps,regime,2000000+(0 if regime=='A' else 10000))
            coverage[regime]=analyze_aliases(world,maps,bank,regime,folder)
            challenge,oracle=predictive_challenges(world,maps,regime,2100000+(0 if regime=='A' else 10000))
            challenge_coverage[regime]={}
            for condition,selected in challenge.items():
                challenge_coverage[regime][condition]=0 if selected is None else len(selected['obs'])
                if selected is not None:
                    np.savez_compressed(folder/(condition+'_validation_bank.npz'),**selected)
                    np.savez_compressed(folder/(condition+'_validation_observer.npz'),**oracle[condition])
        write_json(output/'preparation.json',{'status':'prepared','batch':batch,'device':torch.cuda.get_device_name(),
                   'testing_opened':False,'original_deadline_epoch':deadline,'protocol_sha256':protocol_hash,
                   'P2_validation_coverage':coverage,'P2_challenge_validation_trajectories':challenge_coverage})
        (output/'profile_source.py').write_text(Path(__file__).read_text())
        archive_directory(output,archive,timeout=120)
        return
    preparation=Path(preparation)
    if json.loads((preparation/'preparation.json').read_text())['protocol_sha256']!=protocol_hash:
        raise ValueError('Protocol changed after validation-only preparation')
    batch=json.loads((preparation/'benchmark.json').read_text())['selected_batch']
    if batch not in config['training']['candidate_batches']:
        raise ValueError('Unregistered batch size')
    write_json(output/'config.json',config)
    write_json(output/'resolved.json',{'batch':batch,'deadline_epoch':deadline,'device':torch.cuda.get_device_name(),
               'torch':str(torch.__version__),'precision':'float32','initial_state':'zero','hidden_noise':0,
               'budget_USD':50,'output_cap_bytes':4*2**30})
    files=[p for folder in ('src','scripts','configs','tests','legacy_reference') for p in (root/folder).rglob('*')
           if p.is_file() and p.suffix in ('.py','.yaml','.sh') and '__pycache__' not in p.parts]
    files.append(root/'uv.lock')
    write_json(output/'source_manifest.json',{str(p.relative_to(root)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files})
    matrix=cases(config)
    source_hash=hashlib.sha256((output/'source_manifest.json').read_bytes()).hexdigest()
    for case in matrix:
        case['protocol_sha256']=protocol_hash
        case['source_manifest_sha256']=source_hash
    write_json(output/'matrix.json',matrix)
    rows={case['id']:{'case':case,'status':'not_started'} for case in matrix}
    worlds={}
    observers={}
    challenges={}
    def sync():
        used=sum(p.stat().st_size for p in output.rglob('*') if p.is_file())
        if used>4*2**30:
            raise MemoryError('Original output cap reached; no recording is silently removed')
        write_json(output/'progress.json',{'rows':list(rows.values()),'bytes':used,'timestamp_epoch':time.time()})
        archive_directory(output,archive,timeout=120)
    def world_and_maps(name):
        if name not in worlds:
            world=build_world(legacy,name)
            worlds[name]=(world,movement_maps(world,8101))
            folder=output/('world_'+name)
            folder.mkdir()
            np.savez_compressed(folder/'world.npz',states=world.states,next=world.next,views=world.views,
                                maps=worlds[name][1])
        return worlds[name]
    for case in matrix:
        if time.time()>=deadline-300:
            break
        destination=output/case['id']
        destination.mkdir()
        row=rows[case['id']]
        row['status']='started'
        write_json(destination/'case.json',case)
        world,maps=world_and_maps(case['world'])
        model=optimizer=None
        try:
            model,optimizer=model_optimizer(legacy,case,device)
            parent=None
            if case['experiment']=='P6' and case['mode']!='parent':
                parent=next(c for c in matrix if c['experiment']=='P6' and c['mode']=='parent'
                            and c['schedule']==case['schedule'] and c['seed']==case['seed'])
            elif case['experiment']=='P7' and case['mode'] not in ('scratch','local_scratch'):
                parent=next(c for c in matrix if c['experiment']=='P4' and c['family']==case['family']
                            and c['world']=='base' and c['regime']=='A' and c['seed']==case['seed'])
            if parent is not None:
                if rows[parent['id']]['status']!='complete':
                    row.update(status='blocked_parent',parent=parent['id'])
                    write_json(destination/'result.json',row)
                    continue
                load_checkpoint(output/parent['id']/'final.pt',model,optimizer,parent)
                row['parent']=parent['id']
                if case.get('mode') in ('reset','head','full','frozen'):
                    optimizer=torch.optim.Adam(model.parameters(),lr=.001)
                if case.get('mode')=='head':
                    model.freeze_core()
            row['parameters']=sum(p.numel() for p in model.parameters())
            row['state_scalars']=0 if case['family'] in ('linear','mlp') else case['width']
            save_checkpoint(destination/'initial.pt',model,optimizer,case,epoch=0)
            curve=[]
            eval_seed=5000000 if case['experiment']=='P7' else 3000000
            banks={regime:evaluation_bank(world,maps,regime,eval_seed+(0 if regime=='A' else 10000),cue=case.get('cue'),sampling=case['sampling'])
                   for regime in ('A','B')}
            def curve_sample(epoch):
                scores={regime:evaluate(model,bank,5,destination/f'curve_{epoch:03d}_{regime}.npz',batch_size=batch)
                        for regime,bank in banks.items()}
                curve.append({'epoch':epoch,'evaluation':scores})
                write_json(destination/'curve.json',curve)
            adaptation=(case['experiment']=='P7' or (case['experiment']=='P6' and case['mode']!='parent'))
            if adaptation:
                curve_sample(0)
            row['training']=train_epochs(model,optimizer,world,maps,case,batch,config,destination,deadline,
                                        callback=curve_sample if adaptation else None)
            save_checkpoint(destination/'final.pt',model,optimizer,case,epoch=case['epochs'])
            row['evaluation']={regime:evaluate(model,bank,case['horizon'],destination/f'testing_{regime}.npz',batch_size=batch)
                               for regime,bank in banks.items()}
            if case['experiment'] in ('P1','P3'):
                row['observer']={}
                for regime,bank in banks.items():
                    if regime not in observers:
                        folder=output/('P2_observer_'+regime)
                        folder.mkdir()
                        np.savez_compressed(folder/'bank.npz',**bank)
                        observers[regime]=analyze_aliases(world,maps,bank,regime,folder)
                    row['observer'][regime]=observers[regime]
            if case['experiment'] in ('P1','P3','P8'):
                row['P2_challenges']={}
                for regime in ('A','B'):
                    if regime not in challenges:
                        challenge,oracle=predictive_challenges(world,maps,regime,3100000+(0 if regime=='A' else 10000))
                        challenges[regime]=challenge
                        folder=output/('P2_challenge_'+regime)
                        folder.mkdir()
                        for condition,bank in challenge.items():
                            if bank is not None:
                                np.savez_compressed(folder/(condition+'_bank.npz'),**bank)
                                np.savez_compressed(folder/(condition+'_oracle.npz'),**oracle[condition])
                        write_json(folder/'contract.json',{'anchor':47,'selection':'Exact-model/input selection, never model score or realized future outcome.',
                                  'counts':{k:0 if b is None else len(b['obs']) for k,b in challenge.items()},
                                  'negative_intervention':'Legal no-op until anchor47; future map draws follow the declared regime.',
                                  'boundary':'Conditional challenge populations. Negative oracle knows the declared intervention and pair prior; its error is not an in-distribution competence criterion.'})
                    for condition,bank in challenges[regime].items():
                        key=regime+'_'+condition
                        row['P2_challenges'][key]=({'status':'unavailable_no_valid_pairs'} if bank is None else
                            evaluate(model,bank,case['horizon'],destination/f'P2_{key}.npz',batch_size=batch,anchors=(47,)))
            if case['family'] in ('rnn','window16') and case['experiment']=='P3':
                row['extrapolation']={regime:evaluate(model,bank,15,destination/f'extrapolation_{regime}.npz',batch_size=batch)
                                      for regime,bank in banks.items()}
                row['extrapolation_boundary']='Offsets beyond trained horizon are exploratory; weights and autonomous forecast rule are fixed.'
            row.update(status='complete',completed_epoch=time.time())
            write_json(destination/'result.json',row)
        except TimeoutError as exc:
            row.update(status='deadline_censored',error=str(exc))
            write_json(destination/'result.json',row)
            break
        except Exception as exc:
            row.update(status='failed',error=type(exc).__name__+': '+str(exc))
            write_json(destination/'result.json',row)
            print(json.dumps({'failed':case['id'],'error':row['error']}),flush=True)
        finally:
            del model,optimizer
            torch.cuda.empty_cache()
            sync()
    summary={'status':'complete' if all(r['status']=='complete' for r in rows.values()) else 'incomplete',
             'rows':list(rows.values()),'expected_jobs':len(matrix),'completed_jobs':sum(r['status']=='complete' for r in rows.values()),
             'network_seed_replicates':config['seeds'],'timestamp_epoch':time.time(),
             'boundary':'Children reuse parent networks; jobs, trajectories, offsets and pixels are not independent network replications.'}
    write_json(output/'summary.json',summary)
    sync()
    return summary
