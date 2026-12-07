#!/usr/bin/env python3
"""Saved geometry reanalysis and a separate exact transition-geometry example.

No training, checkpoint inference, topology refitting, or neural embedding is run.
The constructed successor features use full state labels as analyst references;
they are not a fitted RNN or an assumption about agent-visible sensory input.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.linalg import solve
from scipy.sparse.csgraph import shortest_path
from scipy.spatial.distance import cdist

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / 'project5_symmetry/Report/data'
BLUE, ORANGE, GRAY = '#0072B2', '#D55E00', '#777777'


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def geometry_update_check() -> dict:
    """Finite-difference check of a parameter-to-distance chain rule, not training."""
    weight=np.array([[.3,-.2],[.1,.4]])
    direction=np.array([[-.2,.1],[.15,-.05]])
    probes=np.array([[1.,.2],[-.4,.7]])
    means=np.tanh(np.einsum('ij,kj->ki',weight,probes))
    derivative=(1.-means**2)*np.einsum('ij,kj->ki',direction,probes)
    analytic=2.*float((means[0]-means[1]) @ (derivative[0]-derivative[1]))
    def distance(w):
        values=np.tanh(np.einsum('ij,kj->ki',w,probes))
        return float(np.sum((values[0]-values[1])**2))
    eps=1e-5
    central=(distance(weight+eps*direction)-distance(weight-eps*direction))/(2.*eps)
    assert np.isclose(central,analytic,rtol=1e-7,atol=1e-9)
    return {'scope':'Analytic two-probe tanh response; not trained RNN evidence.',
            'directional_distance_derivative':analytic,'central_finite_difference':central,
            'step':eps,'absolute_error':abs(analytic-central),'status':'passed'}


def empirical(out: Path, derived: Path, dpi: int) -> dict:
    names = ('manifold_fold_ratio.csv', 'tda_topology.csv',
             'b1_readout_groundtruth.csv', 'topology_robustness.csv')
    frames = {name: pd.read_csv(DATA / name) for name in names}
    fold, raw, calibration, robustness = (frames[n] for n in names)
    assert not fold.duplicated(['condition', 'hd_mode', 'seed']).any()
    stages = raw.assign(checkpoint=pd.to_numeric(raw.step, errors='coerce'))
    stages = stages[stages.checkpoint.notna()].copy()
    assert not stages.duplicated(['layout', 'seed', 'checkpoint']).any()
    initial = stages[stages.checkpoint == 0].set_index(['layout', 'seed'])
    final = stages[stages.checkpoint == 80000].set_index(['layout', 'seed'])
    assert initial.index.equals(final.index)
    paired = initial[['metric', 'b1_correct']].join(final[['metric', 'b1_correct']],
                                                  lsuffix='_initial', rsuffix='_final')
    paired['metric_change'] = paired.metric_final - paired.metric_initial
    paired.reset_index().to_csv(derived / 'geometry_checkpoint_pairs.csv', index=False)
    methods = ['pca6', 'pca20', 'isomap6', 'spectral6']
    cal_counts = calibration.groupby('embedding').correct.agg(['sum', 'count']).reindex(methods)
    assert (cal_counts['count'] == 45).all()
    counts = {m: int((robustness[f'b1_{m}'] == robustness.b1_true).sum()) for m in methods}
    summary = {
        'scope': 'Exploratory saved-summary reanalysis; networks are replicates, cell pairs are not.',
        'metric': 'Spearman correlation of full-population position-mean Euclidean distances with maze BFS distances.',
        'checkpoints': {'initial': 0, 'final': 80000, 'excluded': 'Text final rows duplicate endpoint labels; not an additional replicate.'},
        'n_paired_networks': len(paired), 'n_improved_metric': int((paired.metric_change > 0).sum()),
        'metric_by_layout': {layout: {'n': len(g), 'initial_mean': float(g.metric_initial.mean()),
                                     'final_mean': float(g.metric_final.mean())}
                             for layout, g in paired.reset_index().groupby('layout')},
        'fold_ratio': {f'{cond}/{hd}': {'n': len(g), 'mean': float(g.fold_ratio.mean())}
                       for (cond, hd), g in fold.groupby(['condition', 'hd_mode'])},
        'calibration': {m: {'correct': int(cal_counts.loc[m, 'sum']), 'n': 45} for m in methods},
        'topology_final_same_networks': {'n': len(robustness), 'correct_by_method': counts},
        'original_pca6_correct': {'initial': int(paired.b1_correct_initial.sum()),
                                 'final': int(paired.b1_correct_final.sum()), 'n': len(paired)},
        'limitations': [
            'Position means pool heading, history, and internal state; geometry is conditional on that marginalization.',
            'Input, Euclidean, and sham controls are needed beyond the available initialization comparison to attribute metric improvement to learned transition geometry.',
            'Calibration samples are five geometries by three field widths by three center seeds, not trained networks.',
            'Embedding AND distance metric differ among topology methods; do not attribute all changes to dimensionality alone.',
            'Final robustness has 16 paired networks, not the 32-network learning ensemble; no matched spectral-init table exists.',
            'A continuous code over sampled maze support can inherit topology without autonomous recurrent map dynamics.']}

    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.), layout='constrained')
    groups = [('s2', 'axis'), ('s1', 'axis'), ('s2', 'parity'), ('s2', 'full')]
    for i, (condition, hd) in enumerate(groups):
        y = fold.loc[(fold.condition == condition) & (fold.hd_mode == hd), 'fold_ratio'].to_numpy()
        axes[0, 0].scatter(i + np.linspace(-.1, .1, len(y)), y, color=BLUE, s=22)
        axes[0, 0].plot([i-.18, i+.18], [y.mean()]*2, color='black', lw=2)
    axes[0, 0].axhline(1., color=GRAY, ls='--', lw=1)
    axes[0, 0].set(title='A  Folding measured in the full hidden space',
                   xticks=range(4), xticklabels=['Symmetric\naxis', 'Asymmetric\naxis',
                                               'Symmetric\nparity', 'Symmetric\nfull'],
                   ylabel='Mean twin distance / mean adjacent-cell distance')
    for i, (layout, group) in enumerate(paired.reset_index().groupby('layout')):
        for row in group.itertuples():
            axes[0, 1].plot([i-.15, i+.15], [row.metric_initial, row.metric_final], color=GRAY, alpha=.35, lw=1)
        axes[0, 1].scatter(np.full(len(group), i-.15), group.metric_initial, color=ORANGE, s=22,
                           label='Initialization' if i == 0 else None)
        axes[0, 1].scatter(np.full(len(group), i+.15), group.metric_final, color=BLUE, s=22,
                           label='80,000 updates' if i == 0 else None)
    axes[0, 1].set(title='B  Metric agreement improves in 32/32 networks',
                   xticks=range(4), xticklabels=sorted(initial.index.get_level_values('layout').unique()),
                   ylabel='Neural distance vs maze shortest-path distance (r)')
    axes[0, 1].legend(frameon=False, fontsize=9)
    labels = ['PCA6\ncosine', 'PCA20\ncosine', 'Isomap6\nEuclidean', 'Spectral6\nEuclidean']
    for ax, values, total, title in [
        (axes[1, 0], cal_counts['sum'].to_numpy(), 45, 'C  Calibrate topology on known reference codes'),
        (axes[1, 1], [counts[m] for m in methods], len(robustness), 'D  Same trained networks, different topology readouts')]:
        ax.bar(range(4), values, color=BLUE, width=.6)
        for i, value in enumerate(values): ax.text(i, value+.35, f'{value}/{total}', ha='center', fontsize=10)
        ax.set(title=title, xticks=range(4), xticklabels=labels, ylabel='Reference loop count recovered', ylim=(0, total*1.16))
    fig.suptitle('Saved evidence: metric organization and topology need different controls', fontsize=14)
    for ext in ('png', 'pdf'): fig.savefig(out / f'13_geometry_evidence.{ext}', dpi=dpi, facecolor='white')
    plt.close(fig)
    summary['inputs'] = {str((DATA/n).relative_to(ROOT)): {'sha256': digest(DATA/n), 'rows': len(frames[n])} for n in names}
    return summary


def grid(doors: tuple[int, ...], side: int = 12):
    xy = np.array([(x, y) for y in range(side) for x in range(side)])
    adjacency = np.zeros((len(xy), len(xy)))
    for i, (x, y) in enumerate(xy):
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            xx, yy = x+dx, y+dy
            if not (0 <= xx < side and 0 <= yy < side): continue
            if {x, xx} == {5, 6} and y not in doors: continue
            adjacency[i, yy*side+xx] = 1.
    transition = adjacency / 8.
    transition[np.diag_indices(len(xy))] = 1. - transition.sum(1)
    assert np.allclose(transition, transition.T)
    assert np.allclose(transition.sum(1), 1.)
    stationary = np.full(len(xy), 1./len(xy))
    assert np.allclose(np.einsum('i,ij->j', stationary, transition), stationary)
    return xy, adjacency, transition


def development(out: Path, derived: Path, dpi: int) -> dict:
    path=DATA/'training_dynamics_rooms.csv'
    raw=pd.read_csv(path); frame=raw[raw.is_proxy == 0].copy()
    assert len(frame)==160 and not frame.duplicated(['arena','seed','step']).any()
    assert frame.groupby(['arena','seed']).size().eq(10).all()
    frame.to_csv(derived/'geometry_development_networks.csv',index=False)
    fig,axes=plt.subplots(2,2,figsize=(11.5,8.),layout='constrained')
    metrics=[('room_eff_dim','A  Overall kernel complexity grows','Uncentered kernel participation ratio'),
             ('room_xhalf','B  Context geometry follows a different course','Cross-half room-differing variance share'),
             ('room_C_inv_10','C  Alignment is specific to the target','Invariant-target power in top 10 modes')]
    for arena,color in [('rotation',BLUE),('translation',ORANGE)]:
        group=frame[frame.arena==arena]
        for ax,(metric,title,ylabel) in zip(axes.flat,metrics):
            for _,net in group.groupby('seed'):
                net=net.sort_values('step');ax.plot(net.step,net[metric],color=color,alpha=.2,lw=.8)
            mean=group.groupby('step')[metric].mean()
            ax.plot(mean.index,mean.values,color=color,lw=2,label=arena)
            ax.set(title=title,xlabel='Training update',ylabel=ylabel,xscale='symlog');ax.set_xlim(0,80000)
            ax.set_xticks([0,1000,8000,80000],['0','1k','8k','80k'])
        ax=axes[1,1]
        for _,net in group.groupby('seed'):
            net=net.sort_values('step');ax.plot(net.room_eff_dim,net.room_xhalf,color=color,alpha=.25,lw=1)
        end=group[group.step==80000]
        ax.scatter(end.room_eff_dim,end.room_xhalf,color=color,s=28,label=arena+' endpoint')
    axes[0,0].legend(frameon=False,fontsize=9)
    axes[1,1].set(title='D  Similar dimension does not imply similar distinctions',
                  xlabel='Uncentered kernel participation ratio',ylabel='Cross-half room-differing variance share')
    axes[1,1].legend(frameon=False,fontsize=9)
    fig.suptitle('Saved checkpoints: dimensionality and task-specific geometry can dissociate',fontsize=14)
    for ext in ('png','pdf'):fig.savefig(out/f'15_geometry_development.{ext}',dpi=dpi,facecolor='white')
    plt.close(fig)
    return {'input':str(path.relative_to(ROOT)),'sha256':digest(path),'true_rows':len(frame),
            'excluded_proxy_rows':int((raw.is_proxy!=0).sum()),'replicates_per_arrangement':8,
            'checkpoints_per_network':10,
            'endpoint_means':{arena:{m:float(g[m].mean()) for m in ('room_eff_dim','room_xhalf','room_C_inv_10')}
                              for arena,g in frame[frame.step==80000].groupby('arena')},
            'limitations':['Uncentered kernel participation ratio is not local intrinsic dimension or count of encoded variables.',
                           'These scalar summaries do not identify hidden axes, aligned trajectories, or causal learning order.',
                           'Target alignment concerns the specified invariant goal target, not general behavioral competence.']}


def predictive_features(transition, gamma):
    features = (1.-gamma) * solve(np.eye(len(transition))-gamma*transition, np.eye(len(transition)), assume_a='pos')
    assert np.allclose(features.sum(1), 1.)
    assert np.min(features) > -1e-12
    return features


def reference(out: Path, derived: Path, dpi: int) -> dict:
    xy, adj_open, p_open = grid((2, 9))
    _, adj_closed, p_closed = grid((9,))
    a, b = 2*12+5, 2*12+6
    distances = [shortest_path(x, directed=False) for x in (adj_open, adj_closed)]
    assert distances[0][a,b] == 1. and distances[1][a,b] == 15.
    gamma = .95
    features = [predictive_features(p, gamma) for p in (p_open, p_closed)]
    separation = [float(np.linalg.norm(f[a]-f[b])) for f in features]
    assert separation[1] > separation[0]
    gammas = np.array([.2, .4, .6, .8, .9, .95, .98, .995])
    by_gamma = np.array([[np.linalg.norm((f := predictive_features(p, g))[a]-f[b])
                          for g in gammas] for p in (p_open, p_closed)])
    backups, trajectory = np.arange(1, 129), []
    for p in (p_open, p_closed):
        rows = np.eye(len(p))[[a,b]]; accumulated = np.zeros_like(rows); series = []
        for k in backups:
            accumulated += (1.-gamma)*gamma**(k-1)*rows
            assert np.allclose(accumulated.sum(1), 1.-gamma**k)
            series.append(np.linalg.norm(accumulated[0]-accumulated[1]))
            rows = np.einsum('ij,jk->ik', rows, p)
        exact = predictive_features(p, gamma)[[a,b]]
        assert np.max(np.sum(np.abs(exact-accumulated), axis=1)) <= gamma**128 + 1e-10
        trajectory.append(series)
    change = (cdist(features[1][[a]], features[1])[0]-cdist(features[0][[a]], features[0])[0]).reshape(12,12)
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.), layout='constrained')
    ax = axes[0, 0]
    for i,j in np.argwhere(np.triu(adj_open) > 0):
        ax.plot(xy[[i,j],0], xy[[i,j],1], color='#d5d5d5', lw=.7, zorder=0)
    ax.scatter(xy[:,0], xy[:,1], color=GRAY, s=7)
    ax.plot([5,6],[2,2],color=ORANGE,lw=3,label='Door removed in second world')
    ax.scatter(xy[[a,b],0],xy[[a,b],1],color=BLUE,s=55,zorder=3)
    ax.plot([5,6],[9,9],color=BLUE,lw=3,label='Door remains open')
    ax.set(title='A  Same coordinates, different accessible routes', xlabel='Grid x', ylabel='Grid y', aspect='equal', ylim=(-.5, 14.), yticks=range(0,12,2))
    ax.legend(frameon=False, fontsize=8.5, loc='upper center')
    lim=float(np.max(np.abs(change)))
    im=axes[0,1].imshow(change,origin='lower',cmap='RdBu_r',vmin=-lim,vmax=lim)
    axes[0,1].scatter(*xy[a],marker='x',color='black',s=45)
    axes[0,1].set(title='B  Predictive distances change with access',xlabel='Grid x',ylabel='Grid y')
    fig.colorbar(im,ax=axes[0,1],label='Predictive distance change')
    for i,(label,color) in enumerate([('Two doors',BLUE),('One door',ORANGE)]):
        axes[1,0].plot(gammas,by_gamma[i],'-o',color=color,label=label,ms=4)
        axes[1,1].plot(backups,trajectory[i],color=color,label=label,lw=2)
    axes[1,0].set(title='C  Prediction horizon changes the reference geometry',xlabel='Discount (gamma)',ylabel='Pair distance in normalized successor features')
    axes[1,0].legend(frameon=False,fontsize=9)
    axes[1,1].set(title='D  Exact predictive backups form geometry smoothly',xlabel='Bellman backup index (not RNN training updates)',ylabel='Pair distance in partial successor features')
    axes[1,1].legend(frameon=False,fontsize=9)
    fig.suptitle('Constructed reference model: change connectivity while holding occupancy uniform',fontsize=14)
    for ext in ('png','pdf'):fig.savefig(out/f'14_transition_geometry.{ext}',dpi=dpi,facecolor='white')
    plt.close(fig)
    np.savez_compressed(derived/'geometry_reference_arrays.npz',coordinates=xy,
                        transition_open=p_open,transition_closed=p_closed,
                        features_open=features[0],features_closed=features[1],
                        graph_distance_open=distances[0],graph_distance_closed=distances[1])
    return {'scope':'Exact constructed Markov reference; no RNN fit, sensory-access claim, or animal result.',
            'states':len(xy),'policy':'Symmetric transition weight 1/8 per edge; unused probability is self-transition.',
            'stationary_distribution_both':'Uniform over 144 states; exact occupancy matching.',
            'features':'(1-gamma) (I-gamma P)^(-1), using analyst-only full-state indicator targets.',
            'pair':{'indices':[a,b],'euclidean_both':1.,'shortest_path_open':1.,'shortest_path_closed':15.,
                    'gamma':gamma,'predictive_distance_open':separation[0],'predictive_distance_closed':separation[1]},
            'checks':'Stochasticity, symmetry, uniform stationarity, shortest paths, feature normalization, backup mass and convergence bound passed.',
            'limitations':['Bellman backup index is not a measured optimizer or neural timescale.',
                           'Full-state targets are analyst references; partial-observation predictions require an explicit observation matrix/belief state.',
                           'Normalized successor differences vanish as gamma approaches one in this finite ergodic chain; longer horizon is not uniformly better.',
                           'Uniform occupancy does not match self-transition or action statistics; connectivity is the intended manipulation.']}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=ROOT/'project5_symmetry/Report/images/environment_memory')
    parser.add_argument('--derived',type=Path,default=ROOT/'outputs/environment_memory')
    parser.add_argument('--dpi',type=int,default=200)
    args=parser.parse_args();args.out.mkdir(parents=True,exist_ok=True);args.derived.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,
                         'axes.spines.right':False,'pdf.fonttype':42,'ps.fonttype':42})
    measured=empirical(args.out,args.derived,args.dpi);constructed=reference(args.out,args.derived,args.dpi)
    developmental=development(args.out,args.derived,args.dpi)
    result={'empirical':measured,'reference':constructed,'development':developmental,
            'update_identity_check':geometry_update_check(),'script_sha256':digest(Path(__file__)),
            'artifact_sha256':{str(p.relative_to(ROOT)):digest(p) for pattern in ('13_geometry_evidence.*','14_transition_geometry.*','15_geometry_development.*') for p in sorted(args.out.glob(pattern))}}
    (args.derived/'geometry_summary.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({'networks_with_metric_improvement':measured['n_improved_metric'],
                      'calibration':measured['calibration'],'reference_pair':constructed['pair']}))


if __name__=='__main__':main()
