"""Read the sensory forecast at the first silent door on returning from the room.

The action plan is five forward steps. All steps from the interior into the
test doorway have the same observation in both rooms. Future images differ.
"""
import numpy as np
import torch
from project7_retention.analysis import causal_geometry as cg


def forecast(w, core, step, z, inputs, verify):
    # The last interior observation was at state 70 with stop.
    pre=[(70,0),(69,0),(68,2),(72,2)]
    for (s,a),(t,_) in zip(pre,pre[1:]):
        assert w.nxt[a,s]==t and w.nxt[a,w.perm[s]]==w.perm[t]
    for s,a in pre:
        assert np.array_equal(w.view[s],w.view[w.perm[s]])
        z=step(inputs(w,np.full(len(z),s),a==2),z)
    s=pre[-1][0]
    poses=[s]
    for _ in range(5):
        poses.append(w.nxt[2,poses[-1]])
    pose=np.array(poses)
    assert np.array_equal(w.hd[pose],w.hd[w.perm[pose]])
    actions=torch.from_numpy(w.act(pose,np.ones(6,bool))).expand(len(z),-1,-1)
    pred=cg.rollout(step,core.outlayer,z,actions,w.view.shape[1])
    if verify:
        anchor=z[:2,None].expand(-1,6,-1)
        ref=core._rollout_from_anchors(anchor,actions[:2],torch.tensor([0]))
        torch.testing.assert_close(ref[:,1:,0],pred[:2],atol=1e-5,rtol=1e-5)
    a=torch.from_numpy(w.view[pose[1:]])
    b=torch.from_numpy(w.view[w.perm[pose[1:]]])
    def project(y):
        return 2*((y-(a+b)/2)*(b-a)).sum((-1,-2))/(b-a).square().sum()
    assert abs(project(a).item()+1)<1e-5 and abs(project(b).item()-1)<1e-5
    return project(pred).reshape(2,2,-1).numpy()
