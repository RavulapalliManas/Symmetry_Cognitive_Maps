#!/usr/bin/env python3
"""Post-hoc frozen-representation control of readout fitting-history support.

Compare the original four endpoint-history samples per location with one reset
sample plus three of those endpoint samples. Same 324 samples, labels, ridge
penalty, model weights, test starts/goals and interaction budget. No RNN training.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys

ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from project5_symmetry.experiments.local_world_training import (
    Predictor,Run,set_limits,mx,np,make_world,distances,ridge_fit,navigation,encode,
    N_STATES,INPUT_DIM,OBS_DIM,
)


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('campaigns',type=Path,nargs='+')
    args=parser.parse_args()
    config={'question':'Does matching readout training to episode-start histories improve control with frozen representations?',
            'status':'post-hoc exploratory control after observing navigation failures',
            'worlds':['one_door','one_door_aliased','branching'],'models':['gru','current_input'],'seeds':[0,1,2],
            'samples_per_location':4,'original':'four 24-frame endpoint histories',
            'recalibrated':'one single-frame reset plus first three endpoint histories; same four samples per location',
            'selection':'all18prespecified condition/seed pairs; no parameter tuning or representation changes',
            'limits':'Readout support is changed, not recurrent memory; any rescue does not establish a map mechanism or generalization to new worlds.'}
    set_limits(1);run=Run('local-readout-audit',config,root=ROOT/'outputs/local_worlds')
    try:
        for source in (Path(__file__),ROOT/'project5_symmetry/experiments/local_world_training.py'):
            shutil.copy2(source,run.path/source.name)
        rows=[];sources={}
        for campaign in args.campaigns:
            for arm in json.loads((campaign/'arms.json').read_text()):
                if arm['world'] not in config['worlds']:continue
                folder=next(Path(arm['path']).glob('local-world-*'));record=json.loads((folder/'record.json').read_text());cfg=record['config']
                world=make_world(arm['world']);cp=folder/'checkpoint_0600'
                model=Predictor(arm['model'],cfg['hidden'],cfg['horizon']);model.load_weights(str(cp/'model.safetensors'))
                original=dict(np.load(cp/'controller.npz'));baseline=navigation(model,world,original,cfg,record=True)
                assert baseline['steps_to_goal']==record['result']['checkpoints']['600']['navigation']['steps_to_goal']
                probe=np.load(folder/'fitting_probes.npz');pop=np.load(cp/'population.npz')['fit_hidden'][:,-1]
                x=np.zeros((N_STATES,1,INPUT_DIM),dtype=np.float32);x[:,0,:OBS_DIM]=world.observation;x[:,0,OBS_DIM+4]=1.
                reset=encode(model,x)[:,0].astype(float)
                selected=np.stack([pop[np.flatnonzero(probe['endpoints']==s)[:3]] for s in range(N_STATES)])
                features=np.concatenate([reset[:,None],selected],axis=1).reshape(4*N_STATES,-1).astype(float)
                states=np.repeat(np.arange(N_STATES),4);d=distances(world);goals=np.array([0,8,72,80])
                target=-d[world.next_state[states],:][:,:,goals].transpose(0,2,1).reshape(len(states),-1)
                calibrated=ridge_fit(features,target,cfg['ridge']);changed=navigation(model,world,calibrated,cfg,record=True)
                tag=f'{arm["world"]}-{arm["model"]}-{arm["seed"]}';dest=run.path/tag;dest.mkdir()
                for label,value in [('original',baseline),('reset_calibrated',changed)]:
                    np.savez_compressed(dest/f'{label}_trajectories.npz',**value.pop('trace'))
                    (dest/f'{label}_metrics.json').write_text(json.dumps(value,indent=2)+'\n')
                np.savez_compressed(dest/'reset_calibrated_controller.npz',**calibrated)
                sources[str(cp/'model.safetensors')]=hashlib.sha256((cp/'model.safetensors').read_bytes()).hexdigest()
                rows.append({'world':arm['world'],'model':arm['model'],'seed':arm['seed'],
                             'original_success':baseline['success'],'reset_calibrated_success':changed['success'],
                             'difference':changed['success']-baseline['success'],'n_episodes':baseline['n']})
                (run.path/'results.json').write_text(json.dumps(rows,indent=2)+'\n')
        assert len(rows)==18
        (run.path/'sources.json').write_text(json.dumps(sources,indent=2)+'\n')
        run.finish({'rows':rows,'all_original_navigation_reproduced_exactly':True,
                    'mlx_peak_mib':mx.get_peak_memory()/2**20})
    except BaseException as exc:run.fail(exc);raise


if __name__=='__main__':main()
