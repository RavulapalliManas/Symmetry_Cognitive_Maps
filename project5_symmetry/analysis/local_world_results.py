#!/usr/bin/env python3
"""Audit and plot the local pilot; no model fitting or training beyond saved ridge checks.

Geometry analyses are exploratory. Neural means use identical balanced physical
paths across worlds/checkpoints. State-distance correlations are descriptive;
the replicate is a trained model seed, not an individual cell pair or episode.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist, squareform
from scipy.sparse.csgraph import shortest_path
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from project5_symmetry.environments.local_worlds import NAMES, N_STATES, make_world, adjacency_matrix

BLUE, ORANGE, GRAY = '#0072B2', '#D55E00', '#777777'
TITLES = {'open':'Open grid','two_doors':'Two doors','one_door':'One door',
          'branching':'Branching tree','looped_branching':'Branching + loops',
          'one_door_retextured':'One door, retextured','one_door_aliased':'One door, no texture information',
          'two_doors_looks_closed':'Two doors, looks closed','one_door_looks_open':'One door, looks open'}


def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def mm(a,b):
    # Explicit contraction avoids spurious FP-status warnings in this system's
    # Accelerate-backed NumPy matmul. Saved ridge outputs are checked independently.
    return np.einsum('ik,kj->ij',a,b)


def cka(a, b):
    a, b = a-a.mean(0), b-b.mean(0)
    return float(np.linalg.norm(mm(a.T,b), 'fro')**2 /
                 (np.linalg.norm(mm(a.T,a),'fro')*np.linalg.norm(mm(b.T,b),'fro')))


def oracle_features(world, horizon=3):
    from itertools import product
    plans = np.array(list(product(range(5),repeat=horizon)))
    state = np.repeat(np.arange(N_STATES)[:,None],len(plans),axis=1)
    features=[]
    for t in range(horizon):
        state=world.next_state[state,plans[None,:,t]]
        features.append(world.observation[state])
    return np.concatenate(features,axis=-1).reshape(N_STATES,-1)


def reference(world):
    graph=shortest_path(adjacency_matrix(world.next_state),directed=False)
    return graph, {'graph':squareform(graph,checks=False),'euclidean':pdist(world.coordinates),
                   'sensory':pdist(world.observation), 'future_targets':pdist(oracle_features(world))}


def verify_probe_split(fit,test):
    key=lambda bank:{a.tobytes()+b.tobytes() for a,b in zip(bank['states'],bank['actions'])}
    assert not key(fit)&key(test), 'Physical fitting/testing trajectory overlap'
    assert np.all(np.bincount(fit['endpoints'])==4) and np.all(np.bincount(test['endpoints'])==4)


def ridge_check(fit_h,test_h,fit_labels,test_labels,ridge):
    mean=fit_h.mean(0);scale=np.maximum(fit_h.std(0),.01);x=(fit_h-mean)/scale;y0=fit_labels.mean(0)
    weights=np.linalg.solve(mm(x.T,x)/len(x)+ridge*np.eye(x.shape[1]),mm(x.T,fit_labels-y0)/len(x))
    predicted=mm((test_h-mean)/scale,weights)+y0
    return 1.-float(np.sum((predicted-test_labels)**2)/np.sum((test_labels-test_labels.mean(0))**2))


def analyze(campaigns,out):
    rows=[]; endpoint=[]; sources={}; cka_records=[]; all_steps=[0,100,300,600]; total_elapsed=0.
    signatures={}; raw_bytes=0; geometry_cache={};input_cache={}
    for campaign in campaigns:
        parent=json.loads((campaign/'record.json').read_text());assert parent['status']=='completed'
        total_elapsed+=parent['elapsed_s']; sources[str(campaign/'record.json')]=sha(campaign/'record.json')
        for arm in json.loads((campaign/'arms.json').read_text()):
            records=list(Path(arm['path']).glob('local-world-*/record.json'));assert len(records)==1
            record_path=records[0];run=record_path.parent;record=json.loads(record_path.read_text());assert record['status']=='completed'
            config,result=record['config'],record['result'];world=make_world(arm['world']);graph,refs=reference(world)
            saved=np.load(run/'world.npz');assert np.array_equal(saved['next_state'],world.next_state) and np.array_equal(saved['observations'],world.observation)
            fit,test=[np.load(run/f'{name}_probes.npz') for name in ('fitting','testing')];verify_probe_split(fit,test)
            input_cache[arm['world']]=test['inputs'].copy()
            signature=(fit['states'].tobytes(),fit['actions'].tobytes(),test['states'].tobytes(),test['actions'].tobytes())
            if signatures: assert signature==next(iter(signatures.values()))
            signatures[(arm['world'],arm['model'],arm['seed'])]=signature
            means_for_cka=[]
            for step in all_steps:
                folder=run/f'checkpoint_{step:04d}';metrics=json.loads((folder/'metrics.json').read_text());population=np.load(folder/'population.npz')
                a,b=population['fit_hidden'][:,-1].astype(float),population['test_hidden'][:,-1].astype(float)
                fit_labels=world.coordinates[fit['endpoints']].astype(float);test_labels=world.coordinates[test['endpoints']].astype(float)
                repeated=ridge_check(a,b,fit_labels,test_labels,config['ridge'])
                assert np.isclose(repeated,metrics['coordinate_r2'],atol=1e-8)
                ma=np.stack([a[fit['endpoints']==s].mean(0) for s in range(N_STATES)])
                mb=np.stack([b[test['endpoints']==s].mean(0) for s in range(N_STATES)])
                means_for_cka.append((ma+mb)/2)
                geometry_cache[(arm['world'],arm['model'],arm['seed'],step)]=(ma+mb)/2
                da=ma[:,None]-ma[None];db=mb[:,None]-mb[None]
                cross=np.sum(da*db,axis=-1)[np.triu_indices(N_STATES,1)]
                row={**arm,'step':step,'coordinate_r2':repeated,
                     **{f'r_{name}':float(spearmanr(cross,distance).statistic) for name,distance in refs.items()}}
                spectrum=np.linalg.svd((ma+mb)/2-(ma+mb).mean(0)/2,compute_uv=False)**2
                row['centered_participation_ratio']=float(spectrum.sum()**2/np.sum(spectrum**2))
                ctl=np.load(folder/'controller.npz');q=(mm((b-ctl['mean'])/ctl['scale'],ctl['weights'])+ctl['center']).reshape(len(b),4,5)
                goals=np.array([0,8,72,80]);states=test['endpoints'];chosen=q.argmax(-1)
                after=world.next_state[states[:,None],chosen]
                cost=graph[after,goals[None,:]]
                optimum=np.min(graph[world.next_state[states],:][:,:,goals],axis=1)
                valid=states[:,None]!=goals[None,:]
                row['heldout_optimal_action_fraction']=float((cost[valid]==optimum[valid]).mean())
                if 'navigation' in metrics:row['navigation_success']=metrics['navigation']['success']
                rows.append(row)
                for artifact in folder.iterdir():
                    if artifact.is_file():sources[str(artifact)]=sha(artifact);raw_bytes+=artifact.stat().st_size
            matrix=np.array([[cka(a,b) for b in means_for_cka] for a in means_for_cka])
            cka_records.append({'world':arm['world'],'model':arm['model'],'seed':arm['seed'],'matrix':matrix.tolist()})
            init,end=result['checkpoints']['0'],result['checkpoints']['600']
            endpoint.append({**arm,'mse_initial':result['initial_validation_mse'],'mse_final':result['final_validation_mse'],
                             'r2_initial':init['coordinate_r2'],'r2_final':end['coordinate_r2'],
                             'nav_initial':init['navigation']['success'],'nav_final':end['navigation']['success'],
                             'parameters':result['parameters'],'mlx_peak_mib':result['resources']['mlx_peak_bytes']/2**20,
                             'new_swap_bytes':result['resources']['swap_growth_bytes'], 'cka_initial_final':matrix[0,-1]})
            for name in ('record.json','world.npz','fitting_probes.npz','testing_probes.npz','world_contract.json'):
                sources[str(run/name)]=sha(run/name)
    curves=pd.DataFrame(rows);ends=pd.DataFrame(endpoint)
    assert len(ends)==54 and not ends.duplicated(['world','model','seed']).any()
    assert np.isfinite(ends.select_dtypes('number').to_numpy()).all()
    assert np.isfinite(curves[['coordinate_r2','r_graph','r_euclidean','r_sensory','r_future_targets']].to_numpy()).all()
    curves.to_csv(out/'checkpoint_metrics.csv',index=False);ends.to_csv(out/'network_results.csv',index=False)
    aggregate=ends.groupby(['world','model']).mean(numeric_only=True)
    aggregate.to_csv(out/'condition_means.csv')
    paired=[]
    for world in NAMES:
        a=ends[(ends.world==world)&(ends.model=='gru')].set_index('seed')
        b=ends[(ends.world==world)&(ends.model=='current_input')].set_index('seed')
        paired.append({'world':world,'n_pairs':len(a),'mse_ratio_gru_to_current':float((a.mse_final/b.mse_final).mean()),
                       'r2_advantage':float((a.r2_final-b.r2_final).mean()),'navigation_advantage':float((a.nav_final-b.nav_final).mean())})
    factorial=[]
    for left,right in [('one_door','two_doors_looks_closed'),('one_door_looks_open','two_doors')]:
        assert np.array_equal(input_cache[left],input_cache[right]), 'Sensory/movement probes must match exactly'
        g_left=reference(make_world(left))[1]['graph'];g_right=reference(make_world(right))[1]['graph']
        for kind in ('gru','current_input'):
            for seed in (0,1,2):
                initial=[geometry_cache[(w,kind,seed,0)] for w in (left,right)]
                final=[geometry_cache[(w,kind,seed,600)] for w in (left,right)]
                assert np.array_equal(initial[0],initial[1]), 'Matched inputs and initialization must give identical states'
                d_left,d_right=[pdist(m) for m in final]
                contrast=(spearmanr(d_right,g_right).statistic-spearmanr(d_right,g_left).statistic)-(
                    spearmanr(d_left,g_right).statistic-spearmanr(d_left,g_left).statistic)
                factorial.append({'one_door_transition':left,'two_door_transition':right,'model':kind,'seed':seed,
                                  'initial_cka':cka(*initial),'final_cka':cka(*final),
                                  'final_rdm_correlation':float(spearmanr(d_left,d_right).statistic),
                                  'matched_probe_inputs':True,'graph_preference_difference_in_differences':float(contrast)})
    pd.DataFrame(factorial).to_csv(out/'factorial_geometry.csv',index=False)
    summary={'scope':'Exploratory local predictive-learning pilot, three cohorts; all models and failures retained.',
             'n_models':len(ends),'n_checkpoints':len(curves),'seeds_per_condition':3,'worlds':list(NAMES),
             'campaign_elapsed_seconds_sum':total_elapsed,'checkpoint_artifact_bytes':raw_bytes,
             'all_validation_losses_improve':bool((ends.mse_final<ends.mse_initial).all()),
             'maximum_mlx_peak_mib':float(ends.mlx_peak_mib.max()),'maximum_new_swap_bytes':int(ends.new_swap_bytes.max()),
             'paired_comparisons':paired,'condition_means':aggregate.reset_index().to_dict(orient='records'),
             'source_hashes':sources,'cka':cka_records,'factorial_geometry':factorial,
             'limits':['Three model seeds, one fixed layout/texture instance per world; no population-level or environment-generalization claim.',
                       'Current-input control has 21,064 parameters versus 20,392 in GRU; both receive previous action and arrival movement.',
                       'Forecast uses planned future actions only in output branch; not policy learning or legacy pRNN replication.',
                       'Navigation readout is fitted to supervised shortest-path values on all locations in the same world; it is not RL or held-out-world transfer.',
                       'Initialization is already a useful control; final navigation alone does not establish learned maps or planning.',
                       'Probe histories use a common movement backbone and balanced endpoints, a different distribution from uniform-action training.',
                       'Geometry and controller-access analyses are post hoc exploratory; cell pairs and navigation episodes are not independent training replicates.',
                       'The first protocol described terminal-only scoring ambiguously; longitudinal coordinate diagnostics were scored at every checkpoint, navigation only at0/final. Deviation recorded.',
                       'The remaining-world and visual-factorial cohorts were added after the initial pilot without changing seed counts or per-model training budget.']}
    (out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    return curves,ends,summary


def worlds_plot(out):
    colours=['#d8e7f2','#eedcc8','#deead4','#e4dcef']
    fig,axes=plt.subplots(3,3,figsize=(11.5,10.5),layout='constrained')
    for name,ax in zip(NAMES,axes.flat):
        w=make_world(name)
        for s,(x,y) in enumerate(w.coordinates):
            ax.add_patch(Rectangle((x-.5,y-.5),1,1,facecolor=colours[int(w.observation[s,4:].argmax())],edgecolor='none'))
        for s,(x,y) in enumerate(w.coordinates):
            for action,dx,dy in ((0,1,0),(1,0,1)):
                if x+dx>8 or y+dy>8:continue
                actual=w.next_state[s,action]==s;visual=w.observation[s,action]==1
                if not(actual or visual):continue
                xx,yy=x+dx/2,y+dy/2
                color='#555555' if actual==visual else (ORANGE if actual else BLUE)
                ax.plot([xx-dy/2,xx+dy/2],[yy-dx/2,yy+dx/2],color=color,lw=1.5 if actual==visual else 2.4,
                        ls='--' if actual and not visual else '-')
        edges=int(adjacency_matrix(w.next_state).sum()/2)
        ax.set(title=f'{TITLES[name]}\n{edges} movement edges',xlim=(-.5,8.5),ylim=(-.5,8.5),aspect='equal',xticks=[],yticks=[])
        for spine in ax.spines.values():spine.set_visible(True);spine.set_color('#555555')
    fig.suptitle('Nine controlled worlds: same 81 locations and shared movement backbone',fontsize=14)
    handles=[Line2D([0],[0],color='#555555',label='Barrier seen and enforced'),
             Line2D([0],[0],color=BLUE,lw=2,label='Looks blocked, traversable'),
             Line2D([0],[0],color=ORANGE,lw=2,ls='--',label='Invisible movement barrier')]
    fig.legend(handles=handles,loc='outside lower center',ncol=3,frameon=False,fontsize=9)
    for ext in ('png','pdf'):fig.savefig(out/f'worlds.{ext}',dpi=220,facecolor='white')
    plt.close(fig)


def results_plot(curves,ends,out):
    fig,axes=plt.subplots(2,2,figsize=(12,9),layout='constrained')
    metrics=[('mse_final','Held-out sensory prediction MSE'),('r2_final','Cross-history coordinate R²'),
             ('nav_final','Frozen fitted-controller goal reach'),('r_graph','Neural / maze distance correlation')]
    for ax,(metric,title) in zip(axes.flat,metrics):
        source=curves[curves.step==600] if metric=='r_graph' else ends
        for row,world in enumerate(NAMES):
            for kind,color,offset in [('gru',BLUE,.12),('current_input',ORANGE,-.12)]:
                values=source[(source.world==world)&(source.model==kind)][metric].to_numpy()
                ax.scatter(values,np.full(len(values),row+offset),color=color,s=20,alpha=.65)
                ax.plot([values.mean()]*2,[row+offset-.09,row+offset+.09],color=color,lw=2.5,
                        label=('GRU' if kind=='gru' else 'Current input') if row==0 else None)
            if metric=='nav_final':
                initial=ends[(ends.world==world)&(ends.model=='gru')].nav_initial.mean()
                ax.scatter(initial,row+.12,facecolors='none',edgecolors='#333333',marker='D',s=34,
                           label='Untrained GRU' if row==0 else None)
        ax.set(title=title,yticks=range(len(NAMES)),yticklabels=[TITLES[n] for n in NAMES]);ax.invert_yaxis()
        if ax in (axes[0,1],axes[1,1]):ax.set_yticklabels([])
        if metric in ('nav_final',):ax.set_xlim(-.03,1.03)
        ax.grid(axis='x',alpha=.15);ax.legend(frameon=False,fontsize=9)
    fig.suptitle('Local pilot: all 54 models, three seeds per world and model',fontsize=14)
    for ext in ('png','pdf'):fig.savefig(out/f'learning_results.{ext}',dpi=220,facecolor='white')
    plt.close(fig)


def geometry_plot(curves,summary,out):
    fig,axes=plt.subplots(3,3,figsize=(11.5,10.),layout='constrained')
    for name,ax in zip(NAMES,axes.flat):
        for kind,color in [('gru',BLUE),('current_input',ORANGE)]:
            g=curves[(curves.world==name)&(curves.model==kind)]
            for seed,net in g.groupby('seed'):ax.plot(net.step,net.coordinate_r2,color=color,alpha=.2,lw=.7)
            m=g.groupby('step').coordinate_r2.mean();ax.plot(m.index,m.values,'o-',color=color,lw=2,ms=4)
        ax.set(title=TITLES[name],xlabel='Training update',ylabel='Cross-history coordinate R²',ylim=(-.05,1.))
        ax.set_xticks([0,300,600]);ax.grid(alpha=.15)
    fig.suptitle('Fixed diagnostic histories track representational development',fontsize=14)
    fig.legend(handles=[Line2D([0],[0],color=BLUE,label='GRU'),Line2D([0],[0],color=ORANGE,label='Current input')],
               loc='outside lower center',ncol=2,frameon=False)
    for ext in ('png','pdf'):fig.savefig(out/f'development.{ext}',dpi=220,facecolor='white')
    plt.close(fig)


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('campaigns',type=Path,nargs='+')
    parser.add_argument('--out',type=Path,default=ROOT/'outputs/local_worlds/analysis')
    parser.add_argument('--readout-audit',type=Path);args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,
                         'pdf.fonttype':42,'ps.fonttype':42})
    curves,ends,summary=analyze(args.campaigns,args.out)
    if args.readout_audit:
        audit=json.loads((args.readout_audit/'record.json').read_text());assert audit['status']=='completed'
        rows=pd.DataFrame(audit['result']['rows']);rows.to_csv(args.out/'readout_audit.csv',index=False)
        summary['readout_audit']={'path':str(args.readout_audit),'status':'post-hoc exploratory',
            'condition_means':rows.groupby(['world','model']).mean(numeric_only=True).reset_index().to_dict(orient='records'),
            'original_navigation_reproduced':audit['result']['all_original_navigation_reproduced_exactly']}
        trace_rows=[]
        for row in audit['result']['rows']:
            tag=f'{row["world"]}-{row["model"]}-{row["seed"]}';folder=args.readout_audit/tag
            world=make_world(row['world'])
            for label in ('original','reset_calibrated'):
                data=np.load(folder/f'{label}_trajectories.npz');states,actions=data['states'],data['actions']
                assert np.array_equal(world.next_state[states[:,:-1],actions[:,:-1]],states[:,1:])
                metrics=json.loads((folder/f'{label}_metrics.json').read_text());failed=np.array(metrics['steps_to_goal'])<0
                stalled=sum(len(np.unique(s[-32:]))<=2 for s in states[failed])
                blocked=(world.next_state[states,actions]==states)&data['active']
                trace_rows.append({**{k:row[k] for k in ('world','model','seed')},'readout':label,
                    'failures':int(failed.sum()),'failures_with_at_most_two_tail_states':int(stalled),
                    'stationary_action_fraction':float(blocked.sum()/data['active'].sum())})
        pd.DataFrame(trace_rows).to_csv(args.out/'navigation_trace_audit.csv',index=False)
        summary['readout_audit']['all_recorded_state_transitions_verified']=True
    worlds_plot(args.out);results_plot(curves,ends,args.out);geometry_plot(curves,summary,args.out)
    summary['analysis_source_sha256']=sha(Path(__file__))
    summary['figures']={p.name:sha(p) for p in args.out.iterdir() if p.suffix in ('.png','.pdf')}
    (args.out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(ends.groupby(['world','model'])[['mse_final','r2_final','nav_initial','nav_final']].mean().round(4).to_string())
    print(json.dumps({k:summary[k] for k in ('n_models','n_checkpoints','all_validation_losses_improve','maximum_mlx_peak_mib','maximum_new_swap_bytes','campaign_elapsed_seconds_sum')}))


if __name__=='__main__':main()
