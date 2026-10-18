"""Recount raw predictions one file at a time on AWS; never load checkpoints.

Peak: two raw files are never resident together. A largest15-offset recording
costs128 x5 x15 x147 x4 bytes per array; prediction, target, mask and residuals
plus500-unit activity fit below256 MiB. The managed host supplies the hard cap.
"""
from pathlib import Path
import argparse
import json
import numpy as np


def score(prediction,target,mask):
    axes=(0,1,3)
    return (((prediction.astype(np.float64)-target)**2*mask).sum(axis=axes)/mask.sum(axis=axes)).tolist()


def main(root):
    # Known-answer calibration includes both an effect and its absent control.
    x=np.zeros((2,2,3,4),dtype=np.float32)
    weight=np.ones_like(x)
    assert score(x,x,weight)==[0.,0.,0.]
    assert score(x+1,x,weight)==[1.,1.,1.]
    summary=json.loads((root/'summary.json').read_text())
    matrix=json.loads((root/'matrix.json').read_text())
    missing=[]
    mismatches=[]
    rows=[]
    alias={}
    for regime in ('A','B'):
        path=root/('P2_observer_'+regime)/'observer.npz'
        if path.exists():
            with np.load(path) as bank:
                groups=bank['positive_pairs']
                indices=sorted({(int(r),int(a)) for group in groups for r,a in (group[:2],group[2:])})
                alias[regime]={'indices':indices,'groups':len(groups),'impossible_groups':len(bank['impossible_pairs'])}
    for declared in matrix:
        folder=root/declared['id']
        row={'case':declared,'status':'not_started','evaluation':{},'curves':[]}
        result=folder/'result.json'
        if not result.exists():
            missing.append(str(result.relative_to(root)))
            rows.append(row)
            continue
        recorded=json.loads(result.read_text())
        row['status']=recorded['status']
        row['parent']=recorded.get('parent')
        row['parameters']=recorded.get('parameters')
        if row['status']!='complete':
            rows.append(row)
            continue
        for checkpoint in ('initial.pt','final.pt'):
            if not (folder/checkpoint).exists():
                missing.append(str((folder/checkpoint).relative_to(root)))
        for regime in ('A','B'):
            path=folder/f'testing_{regime}.npz'
            if not path.exists():
                missing.append(str(path.relative_to(root)))
                continue
            with np.load(path) as arrays:
                values=score(arrays['prediction'],arrays['target'],arrays['mask'])
                repeat=score(arrays['repeat'],arrays['target'],arrays['mask'])
                row['evaluation'][regime]={'MSE_by_offset':values,'MSE':float(np.mean(values)),
                            'repeat_MSE':float(np.mean(repeat)),'n_trajectories':len(arrays['prediction']),
                            'n_movement_draws':len(np.unique(arrays['draw'])),'raw':str(path.relative_to(root))}
                expected=recorded['evaluation'][regime]['future_RGB_MSE_by_offset']
                if not np.allclose(values,expected,atol=1e-7,rtol=1e-5):
                    mismatches.append(str(path.relative_to(root)))
                if declared['experiment']=='P1' and alias.get(regime,{}).get('indices'):
                    r,a=np.asarray(alias[regime]['indices']).T
                    row['evaluation'][regime]['aliased_anchor_MSE']=float(np.mean((arrays['prediction'][r,a].astype(np.float64)-arrays['target'][r,a])**2))
        row['P2_challenges']={}
        for condition,record in recorded.get('P2_challenges',{}).items():
            if record.get('status')=='unavailable_no_valid_pairs':
                row['P2_challenges'][condition]=record
                continue
            path=folder/record['raw']
            if not path.exists():
                missing.append(str(path.relative_to(root)))
                continue
            regime,kind=condition.split('_',1)
            oracle_path=root/('P2_challenge_'+regime)/(kind+'_oracle.npz')
            if not oracle_path.exists():
                missing.append(str(oracle_path.relative_to(root)))
                continue
            with np.load(path) as arrays, np.load(oracle_path) as oracle:
                values=score(arrays['prediction'],arrays['target'],arrays['mask'])
                horizon=arrays['prediction'].shape[2]
                mean=oracle['mean'][:,:horizon,None,:].transpose(0,2,1,3)
                result={'MSE_by_offset':values,'MSE':float(np.mean(values)),
                        'observer_MSE_by_offset':score(mean,arrays['target'],arrays['mask']),
                        'n_trajectories':len(arrays['prediction']),
                        'n_movement_draws':len(np.unique(arrays['draw'])),
                        'raw':str(path.relative_to(root)),'observer':str(oracle_path.relative_to(root))}
                if kind=='impossible':
                    result['paired_prediction_max_difference']=float(np.max(np.abs(arrays['prediction'][::2]-arrays['prediction'][1::2])))
                    result['analytic_conditional_risk_by_offset']=oracle['risk'][:horizon].tolist()
                    if result['paired_prediction_max_difference']!=0:
                        mismatches.append(str(path.relative_to(root))+': unequal identical-history forecasts')
                else:
                    current=oracle['current_mean'][:,:horizon,None,:].transpose(0,2,1,3)
                    result['current_observer_MSE_by_offset']=score(current,arrays['target'],arrays['mask'])
                row['P2_challenges'][condition]=result
                if not np.allclose(values,record['future_RGB_MSE_by_offset'],atol=1e-7,rtol=1e-5):
                    mismatches.append(str(path.relative_to(root)))
        row['extrapolation']={}
        for regime,record in recorded.get('extrapolation',{}).items():
            path=folder/record['raw']
            if not path.exists():
                missing.append(str(path.relative_to(root)))
                continue
            with np.load(path) as arrays:
                values=score(arrays['prediction'],arrays['target'],arrays['mask'])
                row['extrapolation'][regime]={'MSE_by_offset':values,'raw':str(path.relative_to(root))}
                if not np.allclose(values,record['future_RGB_MSE_by_offset'],atol=1e-7,rtol=1e-5):
                    mismatches.append(str(path.relative_to(root)))
        curve=folder/'curve.json'
        if curve.exists():
            for point in json.loads(curve.read_text()):
                values={}
                for regime in ('A','B'):
                    path=folder/point['evaluation'][regime]['raw']
                    if not path.exists():
                        missing.append(str(path.relative_to(root)))
                        continue
                    with np.load(path) as arrays:
                        by_offset=score(arrays['prediction'],arrays['target'],arrays['mask'])
                        values[regime]=float(np.mean(by_offset))
                        if not np.allclose(by_offset,point['evaluation'][regime]['future_RGB_MSE_by_offset'],atol=1e-7,rtol=1e-5):
                            mismatches.append(str(path.relative_to(root)))
                row['curves'].append({'epoch':point['epoch'],'MSE':values})
            if len(row['curves'])>1:
                times=[point['epoch'] for point in row['curves']]
                if all(len(point['MSE'])==2 for point in row['curves']):
                    errors=[np.mean(list(point['MSE'].values())) for point in row['curves']]
                    row['common_adaptation_average_MSE']=float(np.trapezoid(errors,times)/(times[-1]-times[0]))
        rows.append(row)
    contrasts=[]
    for row in rows:
        c=row['case']
        if c['experiment']=='P1' and c['family']=='rnn' and row['status']=='complete':
            baseline=next(r for r in rows if r['case']['experiment']=='P1' and r['case']['family']=='reset'
                          and r['case']['regime']==c['regime'] and r['case']['seed']==c['seed'])
            regime=c['regime']
            if regime in baseline['evaluation']:
                contrasts.append({'comparison':'P1_rnn_minus_reset_same_decoder','seed':c['seed'],'training_regime':regime,
                    'difference_MSE':row['evaluation'][regime]['MSE']-baseline['evaluation'][regime]['MSE'],
                    'recurrent_MSE':row['evaluation'][regime]['MSE'],'reset_MSE':baseline['evaluation'][regime]['MSE'],
                    'jobs':[c['id'],baseline['case']['id']]})
    outcome={'complete_coverage':len(rows)==len(matrix) and not missing and not mismatches and all(r['status']=='complete' for r in rows),
             'declared_jobs':len(matrix),'completed_jobs':sum(r['status']=='complete' for r in rows),'missing':missing,'mismatches':mismatches,
             'seed_ids':sorted({r['case']['seed'] for r in rows}),'alias_groups':{k:{j:v for j,v in value.items() if j!='indices'} for k,value in alias.items()},
             'contrasts':contrasts,'rows':rows,'boundary':'Descriptive paired network comparisons. Transfer and curriculum children share parent networks; trajectories and offset errors do not increase independent n.'}
    temporary=root/'recount.partial'
    temporary.write_text(json.dumps(outcome,indent=2,allow_nan=False)+'\n')
    temporary.replace(root/'recount.json')
    print(json.dumps({k:v for k,v in outcome.items() if k!='rows'},indent=2))
    if missing or mismatches:
        raise SystemExit(2)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    main(parser.parse_args().root)
