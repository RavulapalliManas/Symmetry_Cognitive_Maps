"""Section 146. Independent-probe novel-goal transfer from archived checkpoints."""
import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from scipy.sparse.linalg import eigs
import torch

from project5_symmetry.analysis.run_phase_decoding import images, orbit_and_phase
from project5_symmetry.environments.arena import PixelObsWrapper, SymmetryArena
from project5_symmetry.environments.generate_trajectories import collect_trajectory
from utils.Architectures import load_prnn_state_dict, pRNN_th
from utils.thetaRNN import LayerNormRNNCellEager

SIDE, N, PATHS, STEPS, BURN = 18, 324, 128, 96, 20
CHECKPOINTS = (5000, 10000, 20000, 40000, 60000, 80000)
WORLDS = {"s1": (3, "c2"), "s2": (3, "c2"), "s4": (5, "c4")}
PARAMS = ((.1,.3,10), (.1,.3,30), (.1,.3,100), (.5,.9,1), (.5,.9,10), (1.,.9,1))
XY = np.indices((SIDE, SIDE)).reshape(2, -1).T + 1
DIRECTIONS = np.array([[1,0],[0,1],[-1,0],[0,-1]])


def cell_id(pos):
    pos = np.asarray(pos, dtype=np.int32)
    assert np.all((pos >= 1) & (pos <= SIDE))
    return (pos[..., 0] - 1) * SIDE + pos[..., 1] - 1


def exact_inputs(condition, landmarks=True):
    env = PixelObsWrapper(SymmetryArena("square", SIDE, U=0, F=7, seed=0,
                           use_landmarks=landmarks, symmetry_condition=condition), tile_size=1)
    env.reset(seed=123)
    vision = np.empty((N, 4, 147), dtype=np.float32)
    for i, xy in enumerate(XY):
        env.unwrapped.agent_pos = xy.copy()
        for h in range(4):
            env.unwrapped.agent_dir = h
            vision[i,h] = env.observation(env.unwrapped.gen_obs())["image"].reshape(-1) / 255
    return vision, env


def bank(views, key):
    rng = np.random.default_rng(key)
    pos = rng.integers(1, SIDE+1, size=(PATHS,2))
    hd = rng.integers(0, 4, size=PATHS)
    acts = rng.choice(4, (STEPS,PATHS), p=[.15,.15,.6,.1])
    x = np.empty((STEPS,PATHS,152), np.float32)
    labels = np.empty((STEPS,PATHS), np.int32)
    compass = np.eye(4, dtype=np.float32)
    for t, action in enumerate(acts):
        labels[t] = cell_id(pos)
        x[t,:,:147] = views[labels[t],hd]
        x[t,:,147] = action==2
        x[t,:,148:] = compass[hd]
        pos = np.clip(pos + (action==2)[:,None]*DIRECTIONS[hd], 1, SIDE)
        hd = (hd + (action==1) - (action==0)) % 4
    assert len(np.unique(labels[BURN:])) == N
    return x, labels


def audit_renderer(vision, env, saved):
    refs = [collect_trajectory(env, 96, np.random.default_rng(i+5100)) for i in range(3)]
    if saved:
        for n in (0, 301, 1973):
            with np.load(saved / f"traj_{n:05d}.npz", allow_pickle=False) as f:
                refs.append(dict(f))
    for ref in refs:
        xy, h, a = ref["pos"], ref["heading"], ref["act_enc"]
        np.testing.assert_array_equal(ref["obs"], vision[cell_id(xy),h])
        assert np.all(a[:,1:].argmax(1)==h[:-1])
        np.testing.assert_array_equal(
            xy[1:], np.clip(xy[:-1]+a[:,:1]*DIRECTIONS[h[:-1]], 1, SIDE)
        )


def design(condition):
    rng = np.random.default_rng(916740 + int(condition[1]))
    _, group = WORLDS[condition]
    orbit, phase = orbit_and_phase(XY, group)
    coords = images(XY[phase==0], group)
    offsets = coords[:,:,None,:]-coords[:,None,:,:]
    sq = np.square(offsets).sum(-1)+np.eye(coords.shape[1])*1e9
    valid = coords[(sq>=25).all(axis=(1,2))]
    if len(valid) < 50:
        raise ValueError(f"Only {len(valid)} distinct eligible goal orbits")
    centers = valid[rng.permutation(len(valid))[:50]]
    d2 = np.square(XY[None,None,:,:]-centers[:,:,None,:]).sum(-1)
    gauss = np.exp(-d2/8)
    targets = np.stack([gauss.max(1), gauss[:,0]], axis=-1)
    train = []
    for near in d2.min(1)<=9:
        train.append([
            np.r_[rng.choice(np.flatnonzero(near), 12, replace=False),
                  rng.choice(np.flatnonzero(~near), 12, replace=False)]
            for _ in range(4)
        ])
    perm = np.arange(N)
    for ph in np.unique(phase):
        idx = np.flatnonzero(phase==ph)
        perm[idx] = rng.permutation(idx)
    return centers[:,0], targets, np.array(train), perm


def checkpoint_model(path):
    chk = torch.load(path, map_location="cpu", weights_only=False)
    meta = chk["meta"]
    assert chk["step"]==int(path.stem.split("_")[1])
    assert meta["obs_scale"]==1.0 and meta["trunc"]==200 and meta["pred_offset"]==0
    model = pRNN_th(147,5,5,hidden_size=500,cell=LayerNormRNNCellEager, trunc=200,
                    dropp=meta["dropout_p"],neuralTimescale=2,
                    hidden_init_sigma=meta["hidden_init_sigma"]).eval()
    load_prnn_state_dict(model, chk["model"], strict=True)
    return model


@torch.inference_mode()
def audit_forward(model, x):
    m = torch.from_numpy(x[:35,:2].transpose(1,0,2).copy())
    initial = torch.zeros((2,500))
    h = initial
    manual = []
    for t in range(m.shape[1]):
        h,_ = model.rnn.cell(m[:,t],initial,(h,0))
        manual.append(h)
    ref = model._forward_main_trajectory(m[:,:,:147],m[:,:,147:],state=initial)
    np.testing.assert_allclose(torch.stack(manual,1).numpy(),ref.numpy(),rtol=1e-5,atol=1e-6)


@torch.inference_mode()
def features(x, labels, width, model=None, weights=None, mode="checkpoint"):
    per_cell = torch.zeros(N,width,dtype=torch.float64)
    index = torch.from_numpy(labels)
    counts = np.bincount(labels[BURN:].reshape(-1), minlength=N)
    x = torch.from_numpy(x)
    h = torch.zeros(PATHS,width)
    if model is not None:
        # Use the archived cell on the same 152-channel input with no evaluation noise.
        cell = model.rnn.cell
        projected = cell.project_input(x)
        blank = torch.zeros_like(h)
    if weights is not None:
        recurrent, inputs, leak, scale = weights
        # Chunk-by-step input projection below keeps the 8,000-unit probe bounded.
    for t in range(STEPS):
        if mode == "checkpoint":
            h = cell.forward_projected(projected[t],blank,h)
        elif mode == "reservoir":
            h = (1-leak)*h + leak*(h @ recurrent.T + (x[t] @ inputs.T)*scale).tanh()
        elif mode == "input":
            h = x[t]
        else:
            h = torch.cat((x[t],h[:,:-152]),dim=1)
        if t >= BURN:
            per_cell.index_add_(0,index[t],h.double())
    ans = per_cell.numpy()/counts[:,None]
    assert np.isfinite(ans).all()
    return ans


def reservoir_matrices(width, seed):
    rng = np.random.default_rng(seed)
    recurrent = rng.standard_normal((width,width), dtype=np.float32) / np.sqrt(np.float32(width))
    inputs = rng.standard_normal((width,152), dtype=np.float32) / np.sqrt(np.float32(152))
    eigenvalue = eigs(recurrent, k=1, which="LM", v0=np.ones(width,np.float32),
                      tol=.003, maxiter=1500,return_eigenvectors=False)[0]
    radius = abs(eigenvalue)
    assert .85 < radius < 1.15
    return torch.from_numpy(recurrent/radius), torch.from_numpy(inputs), float(radius)


def alignment(k, targets):
    centered = targets - targets.mean(axis=1, keepdims=True)
    # Goals x cells x families; each pairwise score uses features from bank A only.
    return np.einsum("gnf,nm,gmf->gf", centered,k,centered,optimize=True) / (N*(centered**2).sum(1))


def fit_from_grams(training, cross, labels, rel=.001):
    m = training.mean(0,keepdims=True)
    ctr = training - m - m.T + m.mean()
    cross = cross - cross.mean(1, keepdims=True) - m + m.mean()
    variance = np.trace(ctr)/len(training)
    if variance < 1e-13:
        return np.broadcast_to(labels.mean(0),(len(cross), labels.shape[1]))
    weights = np.linalg.solve(ctr + rel*variance*np.eye(len(training)), labels-labels.mean(0))
    return labels.mean(0)+cross@weights


def score(grams, replay, start=0, stop=50):
    geometry, train_gram, test_cross = grams
    centers, targets, support, perm = replay
    a = alignment(geometry,targets[start:stop])
    sham = alignment(geometry[np.ix_(perm,perm)], targets[start:stop])
    errors = []
    for target, draws in zip(targets[start:stop],support[start:stop],strict=True):
        loss = []
        for ids in draws:
            test = np.setdiff1d(np.arange(N),ids)
            pred = fit_from_grams(train_gram[np.ix_(ids,ids)],test_cross[np.ix_(test,ids)],target[ids])
            loss.append(np.mean((pred-target[test])**2,axis=0) / np.mean(target[test]**2,axis=0))
        errors.append(np.mean(loss,axis=0))
    return a, sham, np.array(errors)


def kernels(banks, width, **kwargs):
    a,b,c = [features(x,pos,width,**kwargs) for x,pos in banks]
    a -= a.mean(0)
    geo = a@a.T
    geo /= np.trace(geo)/N
    return geo,b@b.T,c@b.T


def audit_solver():
    rng=np.random.default_rng(202)
    a,c=rng.normal(size=(24,7)),rng.normal(size=(12,7))
    y=rng.normal(size=(24,2))
    ac=a-a.mean(0)
    expected = (c-a.mean(0))@np.linalg.solve(ac.T@ac+.001*np.mean((ac**2).sum(1))*np.eye(7),
                                            ac.T@(y-y.mean(0)))+y.mean(0)
    actual=fit_from_grams(a@a.T,c@a.T,y)
    np.testing.assert_allclose(expected,actual,atol=1e-12)
    blank=fit_from_grams(np.zeros((24,24)),np.zeros((12,24)),y)
    np.testing.assert_array_equal(blank,np.broadcast_to(y.mean(0),blank.shape))
    doubled=np.r_[c,c]
    prediction=fit_from_grams(a@a.T,doubled@a.T,y)
    np.testing.assert_array_equal(prediction[:len(c)],prediction[len(c):])
    test_target_1=rng.normal(size=prediction.shape)
    test_target_2=-test_target_1
    assert not np.isclose(np.mean((prediction-test_target_1)**2),np.mean((prediction-test_target_2)**2))
    np.testing.assert_array_equal(prediction,fit_from_grams(a@a.T,doubled@a.T,y))


def append_results(rows, condition, model, seed, checkpoint, design, result, start, spec):
    a,sham,e = result
    centers=design[0]
    for i in range(len(a)):
        for f, label in enumerate(("shared","copy_specific")):
            cx,cy=centers[start+i]
            rows.append(dict(world=condition,model=model,seed=seed,step=checkpoint,goal=start+i,
                             x=int(cx),y=int(cy),family=label,alignment=a[i,f],
                             sham_alignment=sham[i,f],nmse=e[i,f],recipe=spec))


def geodesic_rbf():
    distance=np.square(XY[:,None,:]-XY[None,:,:]).sum(-1)
    gram=np.exp(-distance/8)
    geo=gram-gram.mean(0)-gram.mean(1,keepdims=True)+gram.mean()
    geo/=np.trace(geo)/N
    return geo,gram,gram


def run(args):
    torch.set_num_threads(4)
    audit_solver()
    configs={w:design(w) for w in WORLDS}
    banks={}
    input_audit={}
    for w in WORLDS:
        vision,env=exact_inputs(w)
        audit_renderer(vision,env,args.runs/"s4"/"trajectories" if w=="s4" else None)
        banks[w]=[bank(vision,100216901+(i+1)*7113+int(w[1])*167) for i in range(3)]
        input_audit[w]=[int(np.bincount(y[BURN:].reshape(-1),minlength=N).min()) for x,y in banks[w]]
    print("Probe gate passed. Minimum per-cell counts:",input_audit,flush=True)
    rows=[]
    provenance={"stage":args.stage,"min_counts":input_audit,"checkpoint_sha256":{},"reservoir_radius":{}}
    if args.stage=="trained":
        for w, (n,_) in WORLDS.items():
            for seed in range(n):
                for step in CHECKPOINTS:
                    path=args.runs/w/f"seed_{seed:02d}"/f"ckpt_{step}.pt"
                    model=checkpoint_model(path)
                    if seed==0 and step==5000:
                        audit_forward(model,banks[w][0][0])
                    k=kernels(banks[w],500,model=model)
                    provenance["checkpoint_sha256"][f"{w}/{seed}/{step}"]=sha256(path.read_bytes()).hexdigest()
                    append_results(rows,w,"trained",seed,step,configs[w],score(k,configs[w]),0,"full")
                print(f"Trained {w} seed {seed} done",flush=True)
            for mode,width,k in (("rbf",0,geodesic_rbf()),
                                 ("input",152,kernels(banks[w],152,mode="input")),
                                 ("delay8",1216,kernels(banks[w],1216,mode="delay8"))):
                append_results(rows,w,mode,0,0,configs[w],score(k,configs[w]),0,"")
    elif args.stage=="medium":
        for width in (500,2000):
            rec,u,r=reservoir_matrices(width,0)
            provenance["reservoir_radius"][f"{width}/0"]=r
            chosen={}
            for w in WORLDS:
                options=[]
                for leak,rho,scale in PARAMS:
                    recipe=(leak,rho,scale)
                    k=kernels(banks[w],width,weights=(rho*rec,u,leak,scale),mode="reservoir")
                    result=score(k,configs[w],0,20)
                    options.append((float(result[2].mean()),recipe))
                    append_results(rows,w,f"reservoir{width}_dev",0,0,configs[w],result,0,str(recipe))
                    print(f"Dev {w} width {width} recipe {recipe} done",flush=True)
                chosen[w]=min(options)[1]
                print(f"Selected {w} width {width}: {min(options)}",flush=True)
            for seed in (10,11,12):
                rec,u,r=reservoir_matrices(width,seed)
                provenance["reservoir_radius"][f"{width}/{seed}"]=r
                for w,(leak,rho,scale) in chosen.items():
                    k=kernels(banks[w],width,weights=(rho*rec,u,leak,scale),mode="reservoir")
                    append_results(rows,w,f"reservoir{width}",seed,0,configs[w],score(k,configs[w]),0,str(chosen[w]))
                    print(f"Tuned control {w} width {width} seed {seed} done",flush=True)
    else:
        width,seed=8000,10
        rec,u,r=reservoir_matrices(width,seed)
        provenance["reservoir_radius"][f"{width}/{seed}"]=r
        for w in ("s2","s4"):
            k=kernels(banks[w],width,weights=(.3*rec,u,.1,100),mode="reservoir")
            append_results(rows,w,"reservoir8000",seed,0,configs[w],score(k,configs[w]),0,"(.1,.3,100)")
            print(f"Prior-tuned wide control {w} seed {seed} done",flush=True)
    with (args.output/f"{args.stage}.csv").open("x",newline="") as f:
        writer=csv.DictWriter(f,list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (args.output/f"{args.stage}_provenance.json").write_text(json.dumps(provenance,indent=2)+"\n")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("stage",choices=("trained","medium","wide"))
    run(parser.parse_args())
