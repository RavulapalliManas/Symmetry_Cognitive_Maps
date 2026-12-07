"""Independent from implementation: primal ridge and direct error sums."""
import argparse
from itertools import product
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import solve
from scipy.optimize import brentq
from scipy.sparse.csgraph import connected_components
from scipy.spatial.distance import cdist

PENALTIES=np.array([.0001,.001,.01,.1])
MODELS=['blocking','permeable','reservoir']
S=np.arange(162)
U=np.arange(162,324)
STAGES=[0,50,150,600]


def partitions(disjoint):
    for tape in disjoint:
        assert np.array_equal(np.sort(tape),S)
        sets=np.array_split(tape,5)
        for i in range(5):
            j=(i+1)%5
            train=np.concatenate([s for k,s in enumerate(sets) if k not in (i,j)])
            yield train,sets[i],sets[j]


def predict(features, truth, parts, development=False):
    designs=[]
    for train,cal,test in parts:
        anchor=features[1][train]
        center=anchor.mean(0)
        design=anchor-center
        covariance=design.T@design
        reg=np.trace(covariance)/len(anchor)*PENALTIES
        src_mean=truth[train].mean(0)
        regress=design.T@(truth[train]-src_mean)
        test_input=features[2][cal]-center
        out_input=None if development else features[3]-center
        weights=np.stack([solve(covariance+a*np.eye(covariance.shape[0]),regress,
                                assume_a='pos') for a in reg])
        calc=(test_input@weights)+src_mean
        outcome=truth[cal]
        dev=((calc[:,:,:24]-outcome[:,:24])**2/truth[:162,:24].var(0)).mean((1,2))
        designs.append((weights,calc,out_input,src_mean,dev))
    choice=int(np.argmin(np.stack([row[4] for row in designs]).mean(0)))
    dev=float(np.stack([row[4] for row in designs]).mean(0)[choice])
    if development:
        return choice,dev
    cal=[r[1][choice][:,24:] for r in designs]
    raw=np.stack([r[2]@r[0][choice,:,24:]+r[3][24:] for r in designs])
    return choice,dev,cal,raw


def graph_components(features):
    d=cdist(features[S],features[S],metric='sqeuclidean')
    np.fill_diagonal(d,np.inf)
    allowed=np.zeros(d.shape,bool)
    allowed[np.arange(len(d))[:,None],np.argsort(d,axis=1,kind='stable')[:,:12]]=True
    return int(connected_components(allowed | allowed.T)[0])


def recount_layer(base,layout,part='blind_attempted'):
    stage=base/'banks'
    bundle=stage/f'{layout}_{part}'
    out=base/'results'/layout/part
    spec=dict(np.load(stage/f'{layout}_design.npz'))
    truths=spec['wall']
    opens=spec['open_field']
    assert len(set(spec['goals']))==len(spec['goals'])==48
    assert np.array_equal(truths[S],opens[S])
    parts=list(partitions(spec['folds']))
    for j in range(0,len(parts),5):
        for k in (1,2):
            assert np.array_equal(np.sort(np.concatenate([p[k] for p in parts[j:j+5]])),S)
    variance=truths[S,24:].var(0)
    z=opens[U,24:]
    w=truths[U,24:]
    mismatch=[]
    for open_goal,wall_goal in zip(z.T,w.T,strict=True):
        q,_=np.linalg.qr(np.c_[np.ones(len(U)),open_goal])
        mismatch.append(wall_goal-q@(q.T@wall_goal))
    mismatch=np.column_stack(mismatch)
    assert np.all((mismatch**2).sum(0)>1e-6)

    report=json.loads((out/'reservoir.json').read_text())
    recipe=report['recipe']
    independently_tuned=[]
    for candidate in range(6):
        vals=[]
        for draw in (2978,2979):
            BC=np.load(bundle/f'dev_{draw}_{candidate}.npy')
            _,score=predict([None,*BC],truths,parts,development=True)
            vals.append(score)
            original=[r['source_dev'] for r in report['tuning'] if r['recipe']==candidate and r['draw']==draw]
            np.testing.assert_allclose(original,[score],atol=1e-10,rtol=0)
        independently_tuned.append(np.mean(vals))
    assert recipe==int(np.argmin(independently_tuned))
    scores=pd.read_csv(out/'scores.csv')
    scored=scores[(scores.method=='full')&(scores.step==600)].copy()
    assert len(scored)==8*3*10*24
    assert not scored.duplicated(['seed','role','fold','goal']).any()
    scores=scored.set_index(['seed','role','fold','goal']).sort_index()
    status=pd.read_csv(out/'graph_status.csv')
    assert len(status)==8*4*5
    assert not status.duplicated(['seed','step','method']).any()
    status=status.set_index(['seed','step','method'])
    results=[]
    pred_max_abs=0.
    row_max_abs=0.
    cal_max_abs=0.
    connections={'diffusion':0,'Isomap':0}
    for seed in range(1001,1009):
        reservoir=np.load(bundle/f'res_{seed}_{recipe}.npy')
        for time in STAGES:
            block=np.load(bundle/f'transparent_{seed}_{time}.npy')
            control=np.load(bundle/f'open_{seed}_{time}.npy')
            if time==0:
                np.testing.assert_array_equal(block,control)
            expected_gaps=[graph_components(a[0])!=1 for a in (block,control,reservoir)]
            for m in connections:
                result=status.loc[(seed,time,m),MODELS].tolist()
                assert (np.array(result)=='disconnected').tolist()==expected_gaps
                connections[m]+=int(result==['ok','ok','ok'])
        assert time==600
        gain_data=[]
        prediction_data=[]
        src_coeff=[]
        chosen=[]
        for features in (block,control,reservoir):
            assert features.shape[0]==4 and features.shape[1]==324 and features.shape[2]==128
            rr,_,cal,raw=predict(features,truths,parts)
            chosen.append(rr)
            cal_raw=[]; cal_errs=[]; cal_z=[]; cal_coeff=[]; floor=[]
            for c,(train,val,test) in zip(cal,parts,strict=True):
                b=truths[train,24:].mean(0)
                u=c-b
                v=truths[val,24:]-b
                cal_raw.append(((c-truths[val,24:])**2/variance).mean())
                floor.append((v**2/variance).mean())
                cal_coeff.append([np.mean(u**2/variance),np.mean(u*v/variance),np.mean(v**2/variance)])
                cal_errs.append(v)
                cal_z.append(u)
            gain_data.append((np.mean(cal_raw),np.mean(floor),cal_errs,cal_z))
            prediction_data.append(raw)
            src_coeff.append(np.asarray(cal_coeff).mean(0))
        target=max(a[0] for a in gain_data)
        fit_gate=target<=.70 and all(target<=a[1] for a in gain_data)
        archive=np.load(out/f'seed_{seed}_predictions.npz')
        assert archive['roles'].tolist()==MODELS
        np.testing.assert_array_equal(chosen,archive['ridge'])
        np.testing.assert_allclose(src_coeff,archive['source_coefficients'],atol=1e-10,rtol=0)
        np.testing.assert_allclose(target,archive['calibration_goal'],atol=1e-10,rtol=0)
        pred_err=np.max(np.abs(archive['predictions']-prediction_data))
        pred_max_abs=max(pred_max_abs,float(pred_err))
        np.testing.assert_allclose(archive['predictions'],prediction_data,atol=2e-9,rtol=0)
        mean_by_role={}
        for k,role in enumerate(MODELS):
            orig,intercept,yy,xx=gain_data[k]
            loss=lambda gain: np.mean([((gain*u-v)**2/variance).mean() for u,v in zip(xx,yy,strict=True)])
            if fit_gate:
                assert loss(0)>=target-1e-12 and loss(1)<=target+1e-12
                g=brentq(lambda t:loss(t)-target,0,1,xtol=1e-14) if abs(loss(1)-target)>1e-12 else brentq(lambda t:loss(t)-target-1e-13,0,1,xtol=1e-14)
                cal_max_abs=max(cal_max_abs,abs(loss(g)-target))
                np.testing.assert_allclose(archive['gains'][k],g,atol=1e-8,rtol=0)
            else:
                g=np.nan
                assert not np.isfinite(archive['gains'][k])
            out_rows=[]
            for f,(train,cal,test) in enumerate(parts):
                stored=archive['source_test'][f]
                np.testing.assert_array_equal(stored[stored>=0],test)
                means=truths[train,24:].mean(0)
                pred=prediction_data[k][f]
                matched=means+(pred-means)*g
                metric={}
                for norm,arr in [('raw',pred),('matched',matched)]:
                    metric[f'source_{norm}']=((arr[test]-truths[test,24:])**2/variance).mean(0)
                    metric[f'wall_{norm}']=((arr[U]-w)**2/variance).mean(0)
                    metric[f'open_{norm}']=((arr[U]-z)**2/variance).mean(0)
                    metric[f'wall_coef_{norm}']=((arr[U]-arr[U].mean(0))*mismatch).sum(0)/(mismatch**2).sum(0)
                direct=pd.DataFrame(metric,index=spec['goals'][24:])
                scored=scores.loc[(seed,role,f)].loc[direct.index,direct.columns]
                np.testing.assert_allclose(direct,scored,atol=2e-8,rtol=0,equal_nan=True)
                row_err=np.abs(np.asarray(direct-scored))
                row_max_abs=max(row_max_abs,np.nanmax(row_err))
                out_rows.append(direct)
            mean_by_role[role]=pd.concat(out_rows).mean().to_dict()
        SERR=np.array([m['source_matched'] for m in mean_by_role.values()])
        passed=bool(fit_gate and abs(SERR[0]-SERR[1])<=.08 and abs(SERR[0]-SERR[2])<=.08 and max(SERR)<=.75)
        results.append(dict(layout=layout,seed=seed,calibration_pass=fit_gate,held_gate=passed,calibration_target=float(target),
                            source_gaps=list(map(float,abs(SERR[0]-SERR[1:]))),values=mean_by_role))
    validity=[r for r in results if r['held_gate']]
    def effects(comp):
        d=np.array([r['values'][comp]['wall_matched']-r['values']['blocking']['wall_matched'] for r in validity])
        z=np.array([r['values']['blocking']['wall_coef_matched']-r['values'][comp]['wall_coef_matched'] for r in validity])
        p=None if len(d)==0 else float(np.mean([abs(np.dot(s,d))>=abs(d.sum())-1e-12 for s in product((1,-1),repeat=len(d))]))
        return dict(matched_positive=int(sum(d>0)),matched_median=float(np.median(d)) if len(d) else None,
                    wall_coef_median=float(np.median(z)) if len(z) else None,signflip_p=p)
    return dict(layout=layout,recipe=recipe,seed_results=results,graph_method_common_at_all_checkpoints=connections,
                n_pass=len(validity),max_prediction_error=pred_max_abs,max_row_error=float(row_max_abs),
                max_match_recovery_error=float(cal_max_abs),against_reservoir=effects('reservoir'),
                against_permeable=effects('permeable'))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('base',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('layouts',nargs='*',default=['end_detour','doorway'])
    p=parser.parse_args()
    results=[recount_layer(p.base,l) for l in p.layouts]
    p.output.write_text(json.dumps(results,indent=2)+'\n')
    print(json.dumps([{k:v for k,v in r.items() if k!='seed_results'} for r in results],indent=2))
