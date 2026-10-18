"""Recount completed forecast arrays on AWS while the fixed campaign runs.

One batch is loaded at a time. Peak: three32*5*27*147 float64 arrays
plus differences, below256MiB, with a2GiB managed process cap. One writer
owns the new recount output. This script never writes campaign artifacts.
"""
import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
import subprocess
import time

import numpy as np


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def recount(directory):
    declared = json.loads((directory/'summary.json').read_text())
    comparisons, mismatches, sources = {}, [], {}
    for regime in ('A','B'):
        bank = directory/f'testing_{regime}'
        stored = json.loads((bank/'summary.json').read_text())
        errors, repeats = [], []
        for path in sorted(bank.glob('batch_*.npz')):
            with np.load(path, allow_pickle=False) as f:
                pred, target, repeat = (f[k].astype(np.float64) for k in ('prediction','target','repeat'))
                if pred.shape!=target.shape or repeat.shape!=target.shape or not all(np.isfinite(x).all() for x in (pred,target,repeat)):
                    raise ValueError('Invalid forecast arrays')
                errors.extend(np.square(pred-target).mean((-1,-2)).tolist())
                repeats.extend(np.square(repeat-target).mean((-1,-2)).tolist())
            sources[str(path.relative_to(directory))] = digest(path)
        if not errors or len(errors)!=len(stored['rows']):
            raise ValueError('Missing or inconsistent raw forecast rows')
        for name, actual, expected in (
            ('raw_per_trajectory_MSE',np.asarray(errors),np.asarray([r['MSE_by_offset'] for r in stored['rows']])),
            ('repeat_per_trajectory_MSE',np.asarray(repeats),np.asarray([r['repeat_MSE_by_offset'] for r in stored['rows']]))):
            if not np.allclose(actual,expected,rtol=1e-6,atol=1e-8):
                mismatches.append({'regime':regime,'field':name})
        row = {'future_RGB_MSE':float(np.mean(errors)), 'repeat_RGB_MSE':float(np.mean(repeats)), 'n_trajectories':len(errors),
               'MSE_by_offset':np.mean(errors,axis=0).tolist(), 'repeat_MSE_by_offset':np.mean(repeats,axis=0).tolist(),
               'geometry_from_source_summary':stored['geometry']}
        for field in ('future_RGB_MSE','repeat_RGB_MSE'):
            if not np.isclose(row[field],stored[field],rtol=1e-6,atol=1e-8):
                mismatches.append({'regime':regime,'field':field})
        comparisons[regime] = row
    return {'job':declared['job'],'arm':declared['arm'],'seed':declared['seed'],'epoch':declared['epoch'],
            'evaluation':comparisons,'mismatches':mismatches,'raw_file_hashes':sources,
            'summary_sha256':digest(directory/'summary.json')}


p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--campaign',type=Path,required=True)
p.add_argument('--output',type=Path,required=True)
p.add_argument('--archive-root',required=True)
p.add_argument('--deadline-utc',required=True)
a=p.parse_args()
deadline=datetime.fromisoformat(a.deadline_utc.replace('Z','+00:00')).timestamp()-120
completed={}
a.output.mkdir(parents=True,exist_ok=False)
config=json.loads((a.campaign/'config.json').read_text())
expected={f'{arm}__seed{seed}' for seed in config['design']['seeds'] for arm in ['initial']+config['design']['arms']}
while time.time()<deadline:
    updated=False
    for path in sorted(a.campaign.glob('*__seed*/summary.json')):
        name=path.parent.name
        if name not in completed:
            completed[name]=recount(path.parent)
            updated=True
            print(json.dumps({'recounted':name,'mismatches':completed[name]['mismatches']}),flush=True)
    if not updated:
        time.sleep(2)
        continue
    report={'complete':set(completed)==expected,'evaluation_jobs':len(completed),
            'missing_jobs':sorted(expected-set(completed)), 'unexpected_jobs':sorted(set(completed)-expected),
            'trained_networks':sum(r['arm']!='initial' for r in completed.values()),
            'initial_networks':sum(r['arm']=='initial' for r in completed.values()),
            'replicate_seeds':sorted({r['seed'] for r in completed.values()}),
            'mismatches':[{'job':r['job'],**v} for r in completed.values() for v in r['mismatches']],
            'rows':list(completed.values()),'recipe_sha256':digest(Path(__file__)),
            'boundary':'Forecast errors are independently recounted; geometry is indexed to its tested source recipe, not recounted here.'}
    output=a.output/'recount.json'
    temporary=output.with_suffix('.partial')
    temporary.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    temporary.replace(output)
    subprocess.run(['aws','s3','cp',str(output),a.archive_root.rstrip('/')+'/recount.json','--only-show-errors'],check=True,timeout=30)
    if report['complete']:
        raise SystemExit(1 if report['mismatches'] else 0)
    time.sleep(2)
raise SystemExit('Original allocation deadline reached before recount coverage completed')
