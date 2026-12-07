"""Matched six-way confirmation and signed target-only PC perturbations."""
import argparse
from itertools import product
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import solve

from direction_banks import SETS
from fresh_wall import SEEDS
from goal_transfer_checkpoint import XY
from pca_copy import PENALTIES
from wall_goal_score import (SOURCE, TARGET, coefficient, cols_center, column_cosine,
                             match, readout, three_grams, wall_coefs)

BANDS = ((0,4),(4,8),(8,12),(12,16),(16,24),(24,40),(40,64),(64,128))
METHODS = ("full","PCA","RBF")
ROLES = ("trained","reservoir")


def metrics(pred, truth, v, delta):
    centered = cols_center(pred)
    v_pred, v_truth = centered.std(0), truth.std(0)
    return dict(nmse=((pred-truth)**2).mean(0)/v, coef=coefficient(pred,delta),
                shape=column_cosine(centered,cols_center(truth)), amplitude=v_pred/v_truth)


def cf(outcome, change, truth, v):
    return ((2*(outcome-truth)*change + change**2).mean(0)/v)


def plants():
    rng = np.random.default_rng(159690029)
    truth = rng.normal(size=(162,3))
    change = truth.copy()
    v = truth.var(0)
    # Removing the wrong-signed direction helps, removing the correct one hurts.
    a = cf(-truth,change,truth,v)
    z = cf(truth,-change,truth,v)
    assert np.all(a < 0) and np.all(z > 0)
    np.testing.assert_allclose(cf(truth,-change,truth,v),
                               ((truth-change-truth)**2).mean(0)/v, atol=1e-12)
    return dict(correct_direction_removal_increases_error=True,
                wrong_direction_removal_decreases_error=True)


def source_fit(banks, spec):
    ans = {}
    for role, f in banks.items():
        for method in METHODS:
            grams, kind=three_grams(*f,method)
            assert kind=="ok"
            ans[(role,method)]=readout(grams,spec)
    cal, valid, g=match(list(ans.values()))
    return ans, dict(zip(ans,g,strict=True)), cal,valid


def primal(x, y, rel):
    a = cols_center(x)
    length = (a*a).sum()/len(a)
    return solve(a.T@a+rel*length*np.eye(x.shape[1]),a.T@cols_center(y),assume_a="pos")


def shams():
    rng=np.random.default_rng(159693119)
    which=np.tile(np.arange(len(TARGET)),(16,1))
    for k in range(16):
        for x in np.unique(XY[TARGET,0]):
            idx=np.flatnonzero(XY[TARGET,0]==x)
            which[k,idx]=rng.permutation(idx)
    return which


def block(banks,spec,tags,do_edits):
    result,gains,cal,valid=source_fit(banks,spec)
    out, edits, spectral, pc_rows = [], [], [], []
    truth=spec["wall"][:,24:]
    v=truth[SOURCE].var(0)
    u=truth[TARGET]
    delta=wall_coefs(spec)
    max_rebuild=0.
    values_by_key={}
    for (role,method),res in result.items():
        g=gains[(role,method)]
        seq=[]
        for fold,(p,_,tr,c,te) in enumerate(res["pool"]):
            mu=truth[SOURCE[tr]].mean(0)
            raw=p[res["ridge"],len(c):,24:]
            pred=mu+g*(raw-mu)
            here=metrics(pred[TARGET],u,v,delta)
            source=(np.square(pred[SOURCE[te]]-truth[SOURCE[te]]).mean(0)/v)
            for j in range(24):
                out.append(dict(**tags,role=role,method=method,fold=fold,goal=j,
                                calibrated=valid, calibration=cal,gain=g, ridge=res["ridge"],
                                source=source[j], **{k:f[j] for k,f in here.items()}))
            seq.append(pred)
        values_by_key[(role,method)]=seq
    if not valid or not do_edits:
        return out, edits, spectral,pc_rows, max_rebuild

    sham=shams()
    for role, bank in banks.items():
        a,b,_,d=bank
        _, values, roots=np.linalg.svd(cols_center(a[SOURCE]),full_matrices=False)
        var_A=values**2/len(SOURCE)
        var_T=np.square(cols_center(d[TARGET]@roots.T)).mean(0)
        for lo,hi in (*BANDS,(12,128)):
            spectral.append(dict(**tags,role=role,pc_first=lo+1,pc_last=hi,
                source_variance_share=var_A[lo:hi].sum()/var_A.sum(),
                target_source_variance=var_T[lo:hi].sum()/max(1e-16,var_A[lo:hi].sum())))
        full=result[(role,"full")]
        small=result[(role,"PCA")]
        g=gains[(role,"full")]
        s=gains[(role,"PCA")]
        full_pred=values_by_key[(role,"full")]
        small_pred=values_by_key[(role,"PCA")]
        for fold,((_,_,tr,_,_),base,base12) in enumerate(zip(full["pool"],full_pred,small_pred,strict=True)):
            fit=SOURCE[tr]
            mu=truth[fit].mean(0)
            centered=(d-b[fit].mean(0))@roots.T
            weights=roots@primal(b[fit],truth[fit],PENALTIES[full["ridge"]])*g
            comp=primal(b[fit]@roots[:12].T,truth[fit],PENALTIES[small["ridge"]])*s
            reconstructed=mu+centered@weights
            alt=mu+centered[:,:12]@comp
            discrepancy=max(np.abs(base-reconstructed).max(),np.abs(base12-alt).max())
            max_rebuild=max(max_rebuild,float(discrepancy))
            assert discrepancy<1e-8
            t=centered[TARGET]
            original=base[TARGET]
            original12=base12[TARGET]
            var_error=original-u
            ed=2*(-(t.T@var_error)*weights)/len(t) + (t**2).mean(0)[:,None]*(weights**2)
            for pc, bygoal in enumerate(ed,1):
                pc_rows.append(dict(**tags,role=role,fold=fold,pc=pc,
                                    remove_change=float((bygoal/v).mean())))
            for lo,hi in (*BANDS,(12,128)):
                change=t[:,lo:hi]@weights[lo:hi]
                functions = [("remove_from_full",original,-change)]
                if lo>=12:
                    functions.append(("add_to_pca",original12,change))
                if (lo,hi)==(12,128):
                    perm = change[sham]
                    np.testing.assert_allclose((perm[0]**2).sum(0),(change**2).sum(0),atol=1e-12)
                    for edit,anchor,sgn in (("shuffle_remove",original,-1),
                                           ("shuffle_add",original12,1)):
                        dist=np.stack([cf(anchor,sgn*sm,u,v) for sm in perm])
                        for k, effect in enumerate(dist):
                            edits.append(dict(**tags,role=role,fold=fold,pc_first=lo+1,pc_last=hi,
                                edit=edit,sham=k,nmse=float(effect.mean()),coef=np.nan,shape=np.nan,
                                amplitude=np.nan,contribution_rms=float(np.sqrt((change**2).mean()))))
                    functions.append(("reverse_on_pca",original12,-change))
                for edit, anchor, change_signed in functions:
                    now=anchor+change_signed
                    delta_metrics={k:arr-metrics(anchor,u,v,delta)[k] for k,arr in
                                   metrics(now,u,v,delta).items()}
                    np.testing.assert_allclose(delta_metrics["nmse"],cf(anchor,change_signed,u,v),atol=1e-10)
                    if (lo,hi)==(12,128) and edit=="remove_from_full":
                        edited=base.copy()
                        edited[TARGET]=now
                        np.testing.assert_array_equal(edited[SOURCE],base[SOURCE])
                    edits.append(dict(**tags,role=role,fold=fold,pc_first=lo+1,pc_last=hi,
                          edit=edit,sham=-1, **{k:float(f.mean()) for k,f in delta_metrics.items()},
                          contribution_rms=float(np.sqrt((change**2).mean()))))
            # Truncated contributions under the full head, compared to the refitted rank-12 head.
            top=mu+t[:,:12]@weights[:12]
            for field,pred in (("full_top12",top),):
                edits.append(dict(**tags,role=role,fold=fold,pc_first=1,pc_last=12,
                    edit=field,sham=-1, **{k:float(f.mean()) for k,f in
                    metrics(pred,u,v,delta).items()}, contribution_rms=np.nan))
    return out,edits,spectral,pc_rows,max_rebuild


def one_sided(v):
    signs=np.array(list(product((-1,1),repeat=len(v))))
    return float(np.mean(signs@v >= v.sum()-1e-12))


def summarize(df):
    rows=[]
    groups=["cohort","set","comparison","seed","role","method"]
    g=df.groupby(groups)[["calibrated","source","nmse","coef","shape","amplitude"]].mean().reset_index()
    for (c, group, comp), a in g.groupby(groups[:3]):
        pp=a.pivot(index="seed",columns=["role","method"],values="source")
        pass_seed=(pp.max(1)<=.75)&((pp.max(1)-pp.min(1))<=.08)
        unit=a.method.eq("PCA")
        q=a[unit].pivot(index="seed",columns="role",values=["nmse","coef"])
        eligible=q.loc[pass_seed]
        compare="reservoir" if comp=="main" else "open"
        benefit=(eligible.nmse[compare]-eligible.nmse.trained).to_numpy()
        specificity=(eligible.coef.trained-eligible.coef[compare]).to_numpy()
        chk=len(eligible)==12 and all(len(v[v>0])>=10 and np.median(v)>=.05 and one_sided(v)<=.05
                                      for v in (benefit,specificity))
        rows.append(dict(cohort=c,goal_set=group,comparison=comp,seeds=len(q),gate=int(pass_seed.sum()),
                    gap_max=float((pp.max(1)-pp.min(1)).max()), max_source=float(pp.max().max()),
                    pass_joint=chk, nmse_gain=float(np.median(benefit)) if len(benefit) else None,
                    coef_gain=float(np.median(specificity)) if len(specificity) else None,
                    nmse_pos=int(sum(benefit>0)),coef_pos=int(sum(specificity>0)),
                    nmse_p=one_sided(benefit) if len(benefit) else None,
                    coef_p=one_sided(specificity) if len(specificity) else None,
                    eligible_seeds=eligible.index.tolist()))
    return g,rows


def run(fresh, previous, out):
    out.mkdir(parents=True,exist_ok=True)
    check=plants()
    outputs, edits, energy, per_pc=[],[],[],[]
    err=0.
    def append(banks,spec,tag,edit):
        nonlocal err
        o,e,s,p,d=block(banks,spec,tag,edit)
        outputs.extend(o)
        edits.extend(e)
        energy.extend(s)
        per_pc.extend(p)
        err=max(err,d)
    tune=json.loads((fresh/"reservoir.json").read_text())["selected"]
    for group in SETS:
        spec=dict(np.load(fresh/f"{group}.npz"))
        for seed in SEEDS:
            wall=np.load(fresh/f"transparent_{seed}.npy")
            res=np.load(fresh/f"reservoir_{seed}_{tune[group]}.npy")
            tag=dict(cohort="fresh",set=group,seed=seed,comparison="main")
            append(dict(trained=wall,reservoir=res),spec,tag,True)
            if group=="fresh_centers":
                opened=np.load(fresh/f"open_{seed}.npy")
                append(dict(trained=wall,open=opened),spec,{**tag,"comparison":"open_control"},False)
        print(group,"verified",flush=True)
    for layout in ("doorway","end_detour"):
        old=previous/"banks"/f"{layout}_blind_attempted"
        spec=dict(np.load(previous/"banks"/f"{layout}_design.npz"))
        choice=json.loads((previous/"results"/layout/"blind_attempted/reservoir.json").read_text())["recipe"]
        for seed in range(1001,1009):
            append(dict(trained=np.load(old/f"transparent_{seed}_600.npy"),
                        reservoir=np.load(old/f"res_{seed}_{choice}.npy")),
                   spec,dict(cohort="archive",set=layout,seed=seed,comparison="main"),True)
    df=pd.DataFrame(outputs)
    assert not df.duplicated(["cohort","set","comparison","seed","role","method","fold","goal"]).any()
    means, summary=summarize(df)
    for name,vals in (("scores",df),("means",means),("edits",edits),("spectral",energy),("per_pc",per_pc)):
        pd.DataFrame(vals).to_csv(out/f"{name}.csv",index=False)
    (out/"summary.json").write_text(json.dumps(dict(confirmation=summary,rebuild_max=err,plants=check),indent=2))
    print("scored",len(df),"rows with primal check to",err,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("fresh_banks",type=Path)
    p.add_argument("prior_output",type=Path)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    run(a.fresh_banks,a.prior_output,a.out)
