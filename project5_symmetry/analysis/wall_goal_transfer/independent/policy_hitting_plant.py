"""Known-answer first-hit continuation under the training action policy."""
from pathlib import Path
import argparse
from itertools import product
import json

import numpy as np
from scipy.sparse import csr_matrix, eye
from scipy.sparse.linalg import spsolve

HEADINGS=np.array([[1,0],[0,1],[-1,0],[0,-1]])
ACTIONS=((0,0,.1),(-1,0,.15),(1,0,.15),(0,1,.6))
OPEN_ROWS={"open":set(range(1,19)),"end_detour":{1,2,17,18},"doorway":{8,9,10,11}}
source_pos=np.array(list(product(range(1,10),range(1,19))))
target_pos=np.array(list(product(range(10,19),range(1,19))))
target_pose=list(product(range(10,19),range(1,19),range(4)))
lookup={t:i for i,t in enumerate(target_pose)}
label_idx={tuple(p):i for i,p in enumerate(source_pos)}


def policy_operators(open_rows):
    """Target-to-target and target-to-source transitions. Absorb on hitting source."""
    inside=np.zeros((len(target_pose),len(target_pose)))
    boundary=np.zeros((len(target_pose),len(source_pos)))
    for i,(x,y,h) in enumerate(target_pose):
        for turn,advance,p in ACTIONS:
            new_h=(h+int(turn))%4
            next_x,next_y=np.clip((x,y)+advance*HEADINGS[h],1,18)
            if next_x==9 and y not in open_rows:
                next_x=10
            if next_x<=9:
                assert next_x==9
                boundary[i,label_idx[next_x,next_y]]+=p
            else:
                inside[i,lookup[next_x,next_y,new_h]]+=p
    np.testing.assert_allclose(inside.sum(1)+boundary.sum(1),1.,atol=1e-14,rtol=0)
    return csr_matrix(inside),boundary


def propagate(y,layout,gamma):
    within,cross=policy_operators(OPEN_ROWS[layout])
    rhs=gamma*(cross@y)
    solution=spsolve(eye(within.shape[0], format="csr")-gamma*within,rhs).reshape(rhs.shape)
    np.testing.assert_allclose(solution-gamma*(within@solution),rhs,atol=1e-13,rtol=0)
    return np.asarray(solution).reshape(len(target_pos),4,-1).mean(1)


def run():
    for w in OPEN_ROWS:
        exact=propagate(np.ones((len(source_pos),1)),w,1.)
        np.testing.assert_allclose(exact,1.,rtol=0,atol=5e-12)
    gamma=.97
    common=propagate(np.ones((len(source_pos),1)),"open",gamma).ravel()
    goals=np.array(list(product(range(5,10), [*range(3,8), *range(12,17)])))
    y=np.exp(-.1*abs(source_pos[:,None,:]-goals[None,:,:]).sum(-1))
    labels=propagate(y,"open",gamma)
    results={}
    for layout,opened in OPEN_ROWS.items():
        if layout=="open":
            continue
        discount=propagate(np.ones((len(source_pos),1)),layout,gamma).ravel()
        assert np.all(discount<common)
        assert np.min(discount)>0
        policy=propagate(y,layout,gamma)
        normal=np.var(y,axis=0).mean()
        difference=np.square(policy-labels).mean()/normal
        return_units=np.mean(discount/common)
        rest=np.minimum.reduce([abs(target_pos[:,None,1]-row)+abs(goals[None,:,1]-row) for row in opened])
        graph=np.exp(-.1*(abs(target_pos[:,None,0]-goals[None,:,0])+rest))
        agreed=np.exp(-.1*(abs(target_pos[:,None,:]-goals[None,:,:]).sum(-1)))
        mismatch=np.corrcoef((graph-agreed).ravel(),(policy-labels).ravel())[0,1]
        results[layout] = dict(normalized_difference_from_open_labels=float(difference),
                               mean_wall_to_open_constant_boundary_return=float(return_units),
                               correlation_graph_vs_policy_changes=float(mismatch),
                               heading_average="uniform")
    return results


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("output",type=Path)
    p=parser.parse_args()
    r=run()
    p.output.write_text(json.dumps(r,indent=2)+"\n")
    print(json.dumps(r,indent=2))
