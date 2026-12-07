"""Source-preserving parity edit in the archived goal-transfer readout."""
import argparse
import hashlib
import json
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import solve
import torch

PENALTIES = (.0001, .001, .01, .1)
ARMS = ("conflict_joint", "conflict_view", "aligned_joint")
WORLDS = ("s4", "s2")
SEEDS = range(981, 989)
N_SHAM = 16
TOL = 2e-8


def parity(states):
    """Cells x phases x features to signed order/2 character."""
    signs = np.where(np.arange(states.shape[1]) % 2, -1, 1)
    return np.mean(states * signs[None, :, None], axis=1)


def primal_weights(x, y, penalty):
    x0, y0 = x.mean(0), y.mean(0)
    xc, yc = x-x0, y-y0
    regularizer = penalty * np.square(xc).sum() / len(x)
    coef = solve(xc.T @ xc + regularizer * np.eye(x.shape[1]),
                 xc.T @ yc, assume_a="pos")
    return coef, x0, y0


def corr(pred, y):
    p, t = pred - pred.mean(0), y - y.mean(0)
    return (p*t).sum(0) / np.sqrt(np.square(p).sum(0)*np.square(t).sum(0))


def rowspace(mode, head):
    _, singular, basis = np.linalg.svd(head, full_matrices=False)
    keep = singular > singular.max()*1e-10
    return (mode @ basis[keep].T) @ basis[keep]


def rotate(mode, rng):
    q, _ = np.linalg.qr(rng.normal(size=(mode.shape[1], mode.shape[1])))
    out = mode @ q
    np.testing.assert_allclose(np.square(mode).sum(1), np.square(out).sum(1),
                               atol=2e-10, rtol=2e-10)
    return out


def plant():
    # A known positive where only the alternating character reverses goal shape.
    u = np.array([-2., -1., 1., 2.])
    z = np.stack([u, np.zeros(len(u)), -u], axis=-1)
    z = z[:, None, :] * np.array([1., -1., 1., -1.])[None, :, None]
    coef, mean, intercept = primal_weights(z[:, 0], u, .001)
    d = parity(z)
    np.testing.assert_array_equal(d, z[:, 0])
    plus = z.copy()
    plus[:, 1::2] += 2*d[:, None]
    np.testing.assert_array_equal(plus[:, 0::2], z[:, 0::2])
    np.testing.assert_allclose(corr((z[:, 1]-mean)@coef+intercept, u), -1.)
    np.testing.assert_allclose(corr((plus[:, 1]-mean)@coef+intercept, u), 1.)
    # An impermeable seam can have identical paired distances and opposite transfer.
    u, v = np.meshgrid((-1., 1.), (0., 1., 2., 4.))
    u, v = u.ravel(), v.ravel()
    s = np.stack([u, v, np.zeros(len(u))], axis=-1)
    b, a = 1., .5
    t1 = np.stack([u, (1+a)*v, np.full(len(u), np.sqrt(b*b+4))], axis=-1)
    t2 = np.stack([-u, (1+a)*v, np.full(len(u), b)], axis=-1)
    np.testing.assert_allclose(np.square(s-t1).sum(-1),np.square(s-t2).sum(-1))
    np.testing.assert_allclose(np.square(t1[:,None]-t1).sum(-1),
                               np.square(t2[:,None]-t2).sum(-1))
    w, m, bias = primal_weights(s, u, .001)
    np.testing.assert_allclose([corr((t1-m)@w+bias,u),corr((t2-m)@w+bias,u)],
                               [1.,-1.])
    head = np.array([[1.,0.,0.],[0.,1.,0.]])
    d = np.array([[1.,2.,3.],[4.,5.,6.]])
    row = rowspace(d, head)
    np.testing.assert_allclose((d-row)@head.T,0.,atol=1e-12)


def analyze(source, world, seed, arm):
    folder = source / "scoring"
    design = np.load(folder/f"{world}_design.npz")
    data = np.load(folder/f"{world}_{seed}_{arm}_1000.npz")
    transfer = pd.read_csv(folder/f"{world}_{seed}_1000_transfer.csv",
                           usecols=["arm","repeat","goal","phase","eval","eligible","gain",
                                    "target","shape","source"])
    transfer = transfer[transfer.arm.eq(arm) & transfer["eval"]]
    assert transfer.eligible.all()
    assert not transfer.duplicated(["repeat","goal","phase"]).any()
    gains = transfer.pivot(index="repeat",columns=["goal","phase"],values="gain").to_numpy()
    assert np.array_equal(gains,np.broadcast_to(gains[0,0],gains.shape))
    gain = gains[0,0]
    ids, y = design["ids"], design["goal"][:,24:]
    a,b,c,d,e = data["arrays"]
    z = (parity(a[ids])+parity(e[ids]))/2
    model = torch.load(source/"checkpoints"/f"{world}_{seed}_{arm}_1000.pt",
                       map_location="cpu",weights_only=True)["model"]
    head = model["head.weight"][147:].numpy().astype(float)
    oz = rowspace(z,head)
    nz = z-oz
    err_null = np.max(np.abs(nz@head.T))
    assert err_null < 1e-12
    checks = dict(world=world,seed=seed,arm=arm,edit_rms=np.sqrt(np.square(2*z).sum(1).mean()),
                  a_e_mode_corr=corr(parity(a[ids]).ravel(),parity(e[ids]).ravel()),
                  odor_row_fraction=float(np.square(oz).sum()/np.square(z).sum()),
                  null_head_error=err_null,primal_error=0.,archived_error=0.,source_error=0.)
    rng = np.random.default_rng(156_987_330 + int(world[1])*1000 + seed)
    modes = {"native": np.zeros_like(z), "parity": z, "reverse": -z,
             "odor_row": oz, "odor_null": nz}
    for i in range(N_SHAM):
        modes[f"sham{i:02}"] = rotate(z,rng)
    # Edits are applied only to targets. D is independent of the A/E mode banks.
    edits = []
    for mode in modes.values():
        edit = np.zeros_like(d[ids])
        edit[:,1::2,:] = 2*mode[:,None,:]
        assert np.count_nonzero(edit[:,::2,:]) == 0
        edits.append(edit)
    edits = np.stack(edits)
    rows = []
    variance = y.var(0)
    for f, (split,cuts) in enumerate(zip(design["splits"],design["cuts"],strict=True)):
        fit,val,test = np.split(split,cuts)
        x = b[ids[fit,0]]
        coef, intercept_x, source_mean = primal_weights(x,y[fit],
                    PENALTIES[data["penalty"][f,24]])
        actual = (d[ids]-intercept_x) @ coef + source_mean
        known = data["pred"][f,:,:,24:]
        check = np.max(np.abs(actual-known))
        assert check < TOL
        checks["primal_error"] = max(checks["primal_error"],float(check))
        checks["source_error"] = max(checks["source_error"],
               float(np.abs(actual[:,0]-known[:,0]).max()))
        raw = actual[None,test] + edits[:,test] @ coef
        np.testing.assert_array_equal(raw[:,:,::2],np.broadcast_to(raw[0,:,::2],raw[:,:,::2].shape))
        difference = raw[1,:,1::2]-raw[0,:,1::2]
        np.testing.assert_allclose(difference,
                    np.broadcast_to((2*z[test]@coef)[:,None,:],difference.shape),atol=1e-12)
        scaled = source_mean + gain*(raw-source_mean)
        observed = transfer[transfer["repeat"].eq(f)].pivot(index="phase",columns="goal",
                         values=["target","shape","source"])
        for phase in range(1,ids.shape[1]):
            t = y[test]
            for mi,name in enumerate(modes):
                p = raw[mi,:,phase]
                shape = corr(p,t)
                error = np.square(scaled[mi,:,phase]-t).mean(0)/variance
                raw_error = np.square(p-t).mean(0)/variance
                if name == "native":
                    archive_gap = max(np.abs(shape-observed.loc[phase,"shape"]).max(),
                                      np.abs(error-observed.loc[phase,"target"]).max())
                    assert archive_gap < TOL,archive_gap
                    checks["archived_error"] = max(checks["archived_error"],float(archive_gap))
                rows.extend(dict(world=world,seed=seed,arm=arm,fold=f,phase=phase,goal=g+24,
                                 edit=name,pearson=r,mse=err,raw_mse=rerr)
                            for g,(r,err,rerr) in enumerate(zip(shape,error,raw_error,strict=True)))
    return rows, checks


def summarize(data):
    metrics = ["pearson","mse","raw_mse"]
    odd = data[data.phase.mod(2).eq(1)]
    seeds = odd.groupby(["world","seed","arm","edit"],sort=True)[metrics].mean().reset_index()
    baselines = seeds.pivot(index=["world","seed","arm"],columns="edit",values=metrics)
    rows = []
    for metric in metrics:
        sham = baselines[metric].filter(regex="^sham").median(axis=1)
        for name in ("parity","reverse","odor_row","odor_null"):
            for ref, x in (("native",baselines[metric]["native"]),("norm_rank_sham",sham)):
                delta = baselines[metric][name]-x
                rows.extend(dict(world=w,seed=s,arm=a,metric=metric,edit=name,reference=ref,
                                  delta=d) for (w,s,a),d in delta.items())
    return seeds, pd.DataFrame(rows)


def main(source, out):
    torch.set_num_threads(1)
    plant()
    rows, checks = [], []
    for world, seed, arm in product(WORLDS,SEEDS,ARMS):
        table, audit = analyze(source,world,seed,arm)
        rows.extend(table)
        checks.append(audit)
    data = pd.DataFrame(rows)
    data.to_csv(out/"rows.csv.gz",index=False)
    bank, effects = summarize(data)
    bank.to_csv(out/"seed_means.csv",index=False)
    effects.to_csv(out/"paired_contrasts.csv",index=False)
    pd.DataFrame(checks).to_csv(out/"verification.csv",index=False)
    key = ["world","seed","arm","fold","phase","goal","edit"]
    assert len(data) == 2*2*8*3*10*24*(5+N_SHAM)
    assert not data.duplicated(key).any()
    assert np.isfinite(data[["pearson","mse","raw_mse"]]).all().all()
    protocol = hashlib.sha256((out/"protocol.txt").read_bytes()).hexdigest()
    contrast = effects[effects.edit.eq("parity") & effects.arm.eq("conflict_joint")]
    summary = []
    for (w,m,r),g in contrast.groupby(["world","metric","reference"]):
        wins = g.delta.gt(0) if m=="pearson" else g.delta.lt(0)
        summary.append(dict(world=w,metric=m,reference=r,median=float(g.delta.median()),
                            wins=int(wins.sum()),n=len(g)))
    result = {"row_count":len(data),"case_count":len(checks),"protocol_sha256":protocol,
              "max_primal_error":max(x["primal_error"] for x in checks),
              "max_registered_score_error":max(x["archived_error"] for x in checks),
              "largest_odor_change_null":max(x["null_head_error"] for x in checks),
              "primary_contrasts":summary}
    (out/"summary.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result,indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source",type=Path)
    parser.add_argument("out",type=Path)
    args = parser.parse_args()
    main(args.source,args.out)
