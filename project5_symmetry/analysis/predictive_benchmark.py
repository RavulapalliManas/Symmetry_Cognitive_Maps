"""Exact deterministic three-observation benchmark, not the maze's optimum.

Enumerate at most 3**3 assignments; arrays are at most 3*3*8=72 bytes.
Process overhead is below a 256 MiB job cap. No training or checkpoint loads.
"""
import argparse
import csv
import itertools
import json
import math
import statistics
from pathlib import Path


def frontier(q, eta, contrast, sigma):
    if not (0 <= q <= 1 and 0 <= eta <= .5 and sigma >= 0):
        raise ValueError('q in [0,1], eta in [0,.5], sigma nonnegative required')
    # Observation: cue says A, no cue, cue says B. Prior identity is balanced.
    support = [(q/2, eta), (1-q, .5), (q/2, 1-eta)]
    support = [(p, b) for p, b in support if p > 0]
    candidates = []
    for assignment in itertools.product(range(len(support)), repeat=len(support)):
        # Restricted-growth labels enumerate each partition exactly once.
        if assignment[0] != 0 or any(assignment[i] > 1+max(assignment[:i]) for i in range(1,len(assignment))):
            continue
        cost, loss = 0., sigma*sigma
        for label in set(assignment):
            group = [support[i] for i in range(len(support)) if assignment[i] == label]
            mass = sum(p for p, _ in group)
            posterior = sum(p*b for p,b in group)/mass
            cost -= mass*math.log2(mass)
            loss += contrast*contrast*mass*posterior*(1-posterior)
        candidates.append(dict(cost_bits=cost, loss=loss, partition=list(assignment)))
    result=[]
    for row in sorted(candidates, key=lambda x:(x['cost_bits'],x['loss'])):
        if not result or row['loss'] < result[-1]['loss']-1e-12:
            result.append(row)
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--pilot-root',type=Path)
    a=parser.parse_args()
    if a.out.exists():
        raise FileExistsError(a.out)
    rows=[dict(q=q,eta=eta,contrast=c,sigma=0.,frontier=frontier(q,eta,c,0.))
          for q in (0.,.5,1.) for eta in (0.,.1,.5) for c in (0.,.25,1.)]
    report=dict(protocol='deterministic_observation_partition_v1',
        scope='Exact for deterministic encoders of this three-symbol observation only; not all stochastic encoders or recurrent maze networks.',
        rows=rows)
    if a.pilot_root:
        info=json.loads((a.pilot_root/'overfolding_information_v1/report.json').read_text())
        with (a.pilot_root/'overfolding_review40k/per_network.csv').open() as stream:
            developmental=list(csv.DictReader(stream))
        comparison=[]
        for condition in sorted({v['condition'] for v in info['records']}):
            records=[v for v in developmental if v['condition']==condition and v['step']=='80000']
            row=dict(condition=condition,n=len(records),
                     prediction_loss=statistics.mean(float(v['prediction_loss']) for v in records),
                     within_r2=statistics.mean(float(v['within_r2']) for v in records),identity=[])
            for lo in (0,41):
                bins=[b for v in info['records'] if v['condition']==condition and v['step']==80000
                      for b in v['rows'] if b['lo']==lo and b['status']=='ok']
                if bins:
                    row['identity'].append(dict(lag_lo=lo,n=len(bins),**{
                        code:statistics.mean(b['nonlinear']['information'][code]['cross_entropy_bits'] for b in bins)
                        for code in ('H','memoryless')}))
            comparison.append(row)
        report['pilot_comparison']=comparison
        report['comparison_limit']='Different processes and costs; not a normative optimality gap.'
    a.out.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(dict(output=str(a.out),conditions=len(rows),example=frontier(.5,.1,1.,0.))))


if __name__=='__main__':
    main()
