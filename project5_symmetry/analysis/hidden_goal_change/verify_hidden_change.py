"""Reconstruct latent-switch predictions and count results at the parent level."""
from __future__ import annotations

import argparse
from itertools import product
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import logsumexp
from scipy.stats import rankdata

from goal_transfer_checkpoint import exact_inputs
from hidden_goal_change import BUDGETS, DESIGNS, HAZARD, NOISE, READOUTS, N_TASK
from flexibility import load_banks
from wall_goal_features import SOURCE
from scipy.spatial.distance import cdist


def validate_case(repo, out, cohort, seed, scale):
    """Compute mixture weights using explicit likelihood and full Gaussian conditioning."""
    d=np.load(out/f"{cohort.rsplit('_',1)[0]}_confirmation_design.npz")
    raw=np.load(out/f"{cohort}_examples.npz")
    a,b,_,q=load_banks(repo,cohort,seed)["trained"]
    source=a[SOURCE]-a[SOURCE].mean(0)
    _,directions=np.linalg.eigh(source.T@source)
    V=directions[:,::-1]
    sample=d["support_tapes"][0]
    hold=d["test"]
    idx=d["old_sites"]
    vision=exact_inputs("s1")[0].mean(1).astype(float)
    dist=cdist(vision,vision,"sqeuclidean")
    visual=.18**2*np.exp(-dist/(2*np.median(dist[np.triu_indices(len(dist),1)])))+.08**2
    A=visual[np.ix_(idx,idx)]+NOISE**2*np.eye(len(idx))
    old_at=visual[:,idx]@np.linalg.inv(A)
    before=.4+old_at@(d["old"][idx]+d["old_noise"]-.4)
    before_cov=visual-old_at@visual[idx]
    K,Q=np.full((len(sample),len(sample)),.1),np.full((len(hold),len(sample)),.1)
    for band in (V[:,:12],V[:,16:40]):
        X=(a-a.mean(0))@band
        Y=(b[sample]-a.mean(0))@band
        Z=(q[hold]-a.mean(0))@band
        fac=.5/np.mean(np.sum(X**2,axis=1))
        K+=fac*(Y@Y.T)
        Q+=fac*(Z@Y.T)
    n = 19
    for label,sign in enumerate([1,-1,0]):
        true = d["old"][sample]+d["stream_noise"][0]
        true += sign*d["delta"][sample]*(np.arange(len(sample))[:,None]>=d["onset"])
        resid = (true-before[sample])[:n]
        log_p,postpred=[],[]
        for c in range(n+1):
            available=np.arange(n)>=c
            obs=before_cov[np.ix_(sample[:n],sample[:n])]+NOISE**2*np.eye(n)
            obs+=scale**2*K[:n,:n]*np.outer(available,available)
            beta=np.linalg.solve(obs,resid)
            sgn,ld=np.linalg.slogdet(obs)
            assert sgn==1
            prior = c*np.log1p(-HAZARD) + (np.log(HAZARD) if c<n else 0)
            log_p.append(-.5*(ld+np.sum(resid*beta,axis=0))+prior)
            cross=before_cov[np.ix_(hold,sample[:n])]+scale**2*Q[:,:n]*available
            postpred.append(before[hold]+cross@beta)
        log_p=np.stack(log_p)
        probs=np.exp(log_p-logsumexp(log_p,axis=0))
        blend=np.sum(np.asarray(postpred)*probs[:,None,:],axis=0)
        sl=slice(label*N_TASK,(label+1)*N_TASK)
        np.testing.assert_allclose(1-probs[-1],raw[f"posterior_n{n}"][sl],atol=1e-10,rtol=1e-10)
        np.testing.assert_allclose(blend,raw[f"prediction_n{n}"][:,sl],atol=1e-10,rtol=1e-10)
    return len(hold)*N_TASK*3


def auc(yes,no):
    ny,nn=len(yes),len(no)
    rr=rankdata(np.concatenate((yes,no)))
    return (rr[:ny].sum()-ny*(ny+1)/2)/(ny*nn)


def seed_stats(tab, threshold):
    metric={k:float(tab[k].mean()) for k in ("change","total","null","outlier",
                                            "changed_half","other_half")}
    p = tab[[f"p_{t}_{arm}" for t in READOUTS for arm in ("plus","minus","none","corrupt")]]
    p = p.to_numpy().reshape(-1,len(READOUTS),4)
    f = p>threshold
    no_alarm = f[:,:,2].any(1)
    trans = f[:,:,3].any(1)
    in_time = (READOUTS[None,:,None]>tab.onset.to_numpy()[:,None,None]) & (
        READOUTS[None,:,None]<=tab.n.to_numpy()[:,None,None])
    early = READOUTS[None,:,None]<=tab.onset.to_numpy()[:,None,None]
    timely = (f[:,:,:2]&in_time).any(1)&~(f[:,:,:2]&early).any(1)
    delay=np.min(np.where(f[:,:,:2]&~early,READOUTS[None,:,None]-tab.onset.to_numpy()[:,None,None],
                          np.inf),axis=1)
    delay[(f[:,:,:2]&early).any(1)]=np.inf
    success=delay[np.isfinite(delay)]
    pooled = auc(tab[["p_plus","p_minus"]].to_numpy().ravel(),tab.p_none)
    by_time = [auc(g[["p_plus","p_minus"]].to_numpy().ravel(),g.p_none)
               for _,g in tab.groupby("n")]
    corrupt_by_time = [auc(g[["p_plus","p_minus"]].to_numpy().ravel(),g.p_corrupt)
                       for _,g in tab.groupby("n")]
    corrupt_timely = (f[:,:,3:4]&in_time).any(1)&~(f[:,:,3:4]&early).any(1)
    prior=1.-(1.-HAZARD)**tab.n.to_numpy()
    assert abs(auc(np.repeat(prior,2),prior)-.5)<1e-12
    delta=tab[["p_plus","p_minus"]].to_numpy()-tab.p_none.to_numpy()[:,None]
    metric.update(auc=pooled,time_stratified_auc=float(np.mean(by_time)),
                  change_vs_corrupt_auc=float(np.mean(corrupt_by_time)),
                  corrupt_timely=float(np.mean(corrupt_timely)),
                  paired_win=float(np.mean((delta>0)+.5*(delta==0))),
                  timely=float(np.mean(timely)),false_alarm=float(np.mean(no_alarm)),
                  corrupt_alarm=float(np.mean(trans)),old_early=float(np.mean((f[:,:,:2]&early).any(1))),
                  delay_median=float(np.median(success)) if success.size else np.nan,
                  p_plus=float(tab.p_plus.mean()),p_none=float(tab.p_none.mean()))
    return metric


def difference(x,minimum):
    x=np.asarray(x)
    signs=np.array(list(product((-1,1),repeat=len(x))))
    p=float(np.mean(np.einsum("ij,j->i",signs,x)>=x.sum()-1e-12))
    med=float(np.median(x))
    positive=int(np.sum(x>0))
    return dict(median=med,positive=positive,p=p,passed=bool(med>=minimum and positive>=7 and p<=.05),
                parent_values=x.tolist())


def summarize(repo,out):
    rule=pd.read_csv(out/"locked_selection.csv").set_index(["role","method"])
    outputs={}
    allrows=[]
    for cohort,seed in zip(DESIGNS,(1105,1001,1001),strict=True):
        t=pd.read_csv(out/f"{cohort}_confirmation.csv.gz")
        keys=["seed","role","method","scale","tape","task","budget","readout"]
        assert t.duplicated(keys).sum()==0
        assert np.isfinite(t.select_dtypes(include="number")).all().all()
        assert len(t)==8*8*N_TASK*len(BUDGETS)*(len(rule)+3*3)
        assert np.array_equal(t[t.budget==0].change,np.ones(len(t[t.budget==0])))
        blind=t[t.readout=="blind"]
        full=[]
        groupcols=["seed","role","method","budget","readout"]
        for tag,g in blind.groupby(groupcols):
            _,r,m,_,_=tag
            theta=rule.loc[(r,m),"threshold"]
            assert len(g)==8*N_TASK
            full.append((*tag,seed_stats(g,theta)))
        block=pd.DataFrame([dict(zip(groupcols,tag,strict=True),**x) for *tag,x in full])
        core=["change","total","null","outlier","changed_half","other_half"]
        abr=t[t.readout!="blind"].groupby(groupcols)[core].mean().reset_index()
        tables=pd.concat([block,abr],ignore_index=True)
        tables.insert(0,"cohort",cohort)
        allrows.append(tables)
        q=block.query("budget==8").set_index(["role","method","seed"]).sort_index()
        learned=q.loc[("trained","with_band")]
        result={}
        for role,method,label in (("trained","top12","add_band"),
                                  ("trained","with_higher_band","equal_rank"),
                                  ("open","with_band","learned_vs_open"),
                                  ("reservoir","with_band","learned_vs_reservoir"),
                                  ("reservoir","rbf","learned_vs_reservoir_rbf"),
                                  ("diagonal","diagonal","learned_vs_diagonal")):
            base=q.loc[(role,method)]
            err=base.change-learned.change
            gain=learned.auc-base.auc
            x=difference(err,.025)
            x["total_gain_median"]=float(np.median(base.total-learned.total))
            x["joint"]=bool(x["passed"] and x["total_gain_median"]>=0)
            detect=difference(gain,.025)
            detect["false_alarm_change_median"]=float(np.median(learned.false_alarm-base.false_alarm))
            detect["joint"]=bool(detect["passed"] and detect["false_alarm_change_median"]<=.05)
            result[label]=dict(adaptation=x,detection=detect)
        med = learned.median(numeric_only=True)
        result["detection_gate"]=bool(med.auc>=.75 and med.timely>=.35 and med.false_alarm<=.20)
        result["median_metrics_primary_budget"]=q.groupby(["role","method"]).median(numeric_only=True).reset_index().to_dict("records")
        result["rows"]=len(t)
        result["independent_rebuilt_predictions"]=validate_case(repo,out,cohort,seed,rule.loc[("trained","with_band"),"scale"])
        outputs[cohort]=result
        print(cohort,"detection gate",result["detection_gate"],"primary medians",
              {k:round(med[k],4) for k in ("change","auc","timely","false_alarm","corrupt_alarm")})
        for name in ("add_band","equal_rank","learned_vs_reservoir","learned_vs_diagonal"):
            p=result[name]
            print(name,round(p["adaptation"]["median"],5),p["adaptation"]["positive"],p["adaptation"]["joint"],
                  round(p["detection"]["median"],5),p["detection"]["positive"],p["detection"]["joint"])
    pd.concat(allrows,ignore_index=True).to_csv(out/"seed_results.csv",index=False)
    (out/"summary.json").write_text(json.dumps(outputs,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("repo",type=Path)
    p.add_argument("out",type=Path)
    args=p.parse_args()
    summarize(args.repo,args.out)
