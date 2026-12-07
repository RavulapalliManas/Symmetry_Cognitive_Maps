#!/usr/bin/env python3
"""Replot the local environment--memory evidence without training or decoder refits.

Run from any directory. All inputs are existing tables, with networks as replicates.
The default output locations belong to the existing research report and artifact store.
Derived CSVs, filters, denominators, source hashes, and limits accompany every plate.
No missing values are replaced by zero, and infinite half-lags remain censored.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import ScalarFormatter
import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
DATA = REPO / "project5_symmetry/Report/data"
P7 = REPO / "project7_retention/reports/data"
ROUND5 = REPO / "project5_symmetry/cosyne2027/data/round5_eval/parts"
DOOR = REPO / "project5_symmetry/program/round6_review/data/door_confirm"
HD = ["full", "parity", "axis", "const"]
HD_LABELS = ["Full", "Parity", "Axis", "None"]
COLORS = {"full": "#0072B2", "parity": "#009E73", "axis": "#D55E00", "const": "#CC79A7"}
MODE_COLOR = {"rotation": "#0072B2", "translation": "#D55E00"}
MODE_NAME = {"rotation": "Rotated rooms", "translation": "Translated rooms"}
GREY = "#747474"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def clean_json(value):
    if isinstance(value, dict):
        return {str(k): clean_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean_json(v) for v in value]
    if isinstance(value, np.generic):
        return clean_json(value.item())
    if isinstance(value, float) and not np.isfinite(value):
        return "positive_infinity" if value == np.inf else "negative_infinity" if value == -np.inf else None
    return value


def describe(values):
    values = np.asarray(values, dtype=float)
    finite = values[np.isfinite(values)]
    return {
        "n_total": len(values), "n_finite": len(finite), "n_nan": int(np.isnan(values).sum()),
        "n_positive_infinity": int(np.isposinf(values).sum()),
        "mean": float(finite.mean()) if len(finite) else None,
        "median": float(np.median(finite)) if len(finite) else None,
        "sd": float(finite.std(ddof=1)) if len(finite) > 1 else None,
        "min": float(finite.min()) if len(finite) else None,
        "max": float(finite.max()) if len(finite) else None,
    }


class Evidence:
    def __init__(self, out, derived, dpi):
        self.out, self.derived, self.dpi = out, derived, dpi
        out.mkdir(parents=True, exist_ok=True)
        derived.mkdir(parents=True, exist_ok=True)
        self.inputs, self.plates, self.stats = {}, [], {}

    def read(self, path, columns):
        path = Path(path)
        d = pd.read_csv(path)
        missing = set(columns) - set(d)
        if missing:
            raise ValueError(f"{path}: missing columns {sorted(missing)}")
        self.inputs[str(path.relative_to(REPO))] = {"sha256": sha(path), "rows": len(d)}
        return d

    def save(self, fig, name, tables, filters, limits):
        artifacts = []
        for suffix in ["pdf", "png"]:
            path = self.out / f"{name}.{suffix}"
            fig.savefig(path, dpi=self.dpi, facecolor="white", bbox_inches="tight")
            artifacts.append({"path": str(path.resolve()), "sha256": sha(path)})
        plt.close(fig)
        derived = []
        for label, d in tables.items():
            path = self.derived / f"{name}_{label}.csv"
            d.to_csv(path, index=False)
            derived.append({"path": str(path.resolve()), "sha256": sha(path), "rows": len(d)})
        self.plates.append({"name": name, "status": "complete", "filters": filters,
                            "limitations": limits, "artifacts": artifacts, "derived_tables": derived})


def figure(rows=1, cols=2, width=11.4, height=None):
    if height is None:
        height = 4.0 * rows + 0.7
    return plt.subplots(rows, cols, figsize=(width, height), layout="constrained", squeeze=False)


def title(fig, headline, subtitle):
    fig.suptitle(headline + "\n" + subtitle, fontsize=13, fontweight="normal")


def dots(ax, values, x, color, width=.12, marker="o"):
    values = np.asarray(values, float)
    values = values[np.isfinite(values)]
    offsets = np.linspace(-width, width, len(values)) if len(values) > 1 else [0]
    ax.scatter(x + np.asarray(offsets), values, s=24, color=color, alpha=.8, marker=marker, zorder=3)
    if len(values):
        ax.plot([x-.18, x+.18], [values.mean()]*2, color="black", lw=1.7, zorder=4)


def curves(ax, d, x, y, group="seed", color="#0072B2", label=None):
    valid = d.dropna(subset=[x, y])
    if valid.empty:
        raise ValueError(f"No finite rows for curve {x}/{y}")
    for _, g in valid.groupby(group):
        g = g.sort_values(x)
        ax.plot(g[x], g[y], color=color, alpha=.18, lw=.75)
    mean = valid.groupby(x)[y].mean().sort_index()
    ax.plot(mean.index, mean.values, color=color, lw=2.2, marker="o", ms=3.5, label=label)
    return mean


def symmetry(ev):
    d = ev.read(DATA/"phase_block_fresh.csv", ["condition", "hd_mode", "seed", "phase_acc"])
    c4 = ev.read(DATA/"phase_s4_c4_block.csv", ["hd_mode", "seed", "phase_acc"])
    gt = ev.read(DATA/"goal_transfer.csv", ["condition", "hd_mode", "seed", "leak_1", "leak_2", "leak_3"])
    fig, a = figure(1, 3, height=4.7)
    for k, cond in enumerate(["s1", "s2"]):
        for j, hd in enumerate(HD):
            rs = d[(d.condition==cond)&(d.hd_mode==hd)]
            if len(rs)!=10 or rs.seed.nunique()!=10:
                raise ValueError(f"Expected ten independent {cond}/{hd} rows")
            dots(a[0,0], rs.phase_acc, j+(k-.5)*.32, COLORS[hd], width=.045, marker="o" if k==0 else "^")
        ev.stats[f"phase_{cond}"] = {hd: describe(d[(d.condition==cond)&(d.hd_mode==hd)].phase_acc) for hd in HD}
    a[0,0].plot([], [], "o", color=GREY, label="Asymmetric arena")
    a[0,0].plot([], [], "^", color=GREY, label="Half-turn arena")
    a[0,0].set(title="A  Matched bits, different invariance", ylabel="Held-out two-way phase accuracy", ylim=(.43,1.04), xticks=range(4), xticklabels=HD_LABELS)
    a[0,0].axhline(.5,color=GREY,ls="--",lw=.9);a[0,0].legend(fontsize=8,loc="lower left")
    for j, hd in enumerate(HD):
        rs=c4[c4.hd_mode==hd]
        if len(rs)!=8:raise ValueError("Expected eight four-way rows per signal")
        dots(a[0,1],rs.phase_acc,j,COLORS[hd])
    a[0,1].set(title="B  Four-way identity in the fourfold arena", ylabel="Held-out four-way phase accuracy", ylim=(.15,1.04), xticks=range(4), xticklabels=HD_LABELS)
    a[0,1].axhline(.25,color=GREY,ls="--",lw=.9)
    for j,hd in enumerate(HD):
        rs=gt[(gt.condition=="s4")&(gt.hd_mode==hd)]
        for k,col in enumerate(["leak_1","leak_2","leak_3"]):
            dots(a[0,2],rs[col],j+(k-1)*.25,COLORS[hd],width=.045,marker=["o","s","^"][k])
    for k,lab in enumerate(["90-degree copy","180-degree copy","270-degree copy"]):
        a[0,2].plot([],[],["o","s","^"][k],color=GREY,label=lab)
    a[0,2].set(title="C  Goal value transfers to specific copies",ylabel="Normalized goal value in a copy",ylim=(-.17,1.17),xticks=range(4),xticklabels=HD_LABELS)
    a[0,2].axhline(0,color=GREY,lw=.7);a[0,2].axhline(1,color=GREY,ls=":",lw=.7);a[0,2].legend(fontsize=7.5)
    title(fig,"Symmetry determines which distinctions and goal values are shared","Dots: independent networks; black ticks: means. Phase tables use the fresh path-held-out decoder.")
    ev.stats["phase_c4"]={hd:describe(c4[c4.hd_mode==hd].phase_acc) for hd in HD}
    ev.stats["goal_transfer_c4"]={hd:{col:describe(gt[(gt.condition=="s4")&(gt.hd_mode==hd)][col]) for col in ["leak_1","leak_2","leak_3"]} for hd in HD}
    ev.save(fig,"01_symmetry_and_transfer",{"phase":d,"fourway":c4,"transfer":gt[gt.condition=="s4"]},
            ["Fresh path-held-out phase tables; s1 and s2 n=10/signal; s4 four-way n=8/signal", "Goal transfer: s4 only, n=8/signal; all four signal conditions retained"],
            ["Goal transfer is a fitted readout on frozen representations, not navigation", "Negative/above-one normalized leak estimates remain unclipped", "C4 parity transfer asymmetry remains unexplained"])


def emergence(ev):
    d=ev.read(DATA/"training_dynamics_rooms.csv",["arena","seed","step","is_proxy","room_xhalf","repetition","loss_at"])
    d=d[d.is_proxy==0].copy()
    if d.duplicated(["arena","seed","step"]).any():raise ValueError("Duplicate actual training checkpoint")
    if not (d.groupby(["arena","step"]).seed.nunique()==8).all():raise ValueError("Incomplete checkpoint seed set")
    fig,a=figure(2,2,height=8.4)
    for mode in MODE_COLOR:
        g=d[d.arena==mode]
        for ax,y in [(a[0,0],"room_xhalf"),(a[0,1],"room_xhalf"),(a[1,0],"repetition"),(a[1,1],"loss_at")]:
            curves(ax,g[g.step<=8000] if ax is a[0,0] else g,"step",y,color=MODE_COLOR[mode],label=MODE_NAME[mode])
    a[0,0].set(title="A  Initial compression, then separation",xlabel="Training steps (early window)",ylabel="Room-distinguishing variance fraction",xlim=(0,8000),ylim=(-.015,.5))
    a[0,1].set(title="B  Complete recorded learning trajectory",xlabel="Training steps",ylabel="Room-distinguishing variance fraction",ylim=(-.015,.5));a[0,1].set_xscale("symlog",linthresh=250);a[0,1].set_xlim(0,80000)
    a[1,0].set(title="C  Repeated local tuning resolves with training",xlabel="Training steps",ylabel="Room-partner repetition index");a[1,0].set_xscale("symlog",linthresh=250);a[1,0].set_xlim(0,80000)
    a[1,1].set(title="D  Sensory prediction improves in both arrangements",xlabel="Training steps",ylabel="Logged prediction loss");a[1,1].set_xscale("symlog",linthresh=250);a[1,1].set_xlim(0,80000);a[1,1].set_yscale("log")
    a[0,0].legend(fontsize=8);title(fig,"Environment arrangement changes the development of room distinctions","Thin lines: eight networks per arrangement; thick lines: means. True step-0 checkpoints; no proxy initializations.")
    ev.stats["emergence"]={mode:{str(step):{"separation":describe(g.room_xhalf),"repetition":describe(g.repetition),"loss":describe(g.loss_at)} for step,g in d[d.arena==mode].groupby("step")} for mode in MODE_COLOR}
    ev.save(fig,"02_emergence",{"checkpoints":d},["is_proxy == 0; both arrangements, all steps; n=8 per arrangement/checkpoint"],
            ["Cross-half variance fraction is not mutual information", "The early window is shown alongside the full trajectory", "Different arrangement-specific trajectories do not establish one universal order of emergence"])


def td_learning(ev):
    d=ev.read(DATA/"td_value_curves.csv",["code","mode","seed","episodes","auc_cross","auc_within","condition"])
    v=ev.read(DATA/"td_value_readout.csv",["code","mode","seed","condition","lesion_p","auc_cross_final","eps_to_crit_cross"])
    d=d[d.code=="network"].copy();v=v[v.code=="network"].copy()
    fig,a=figure(2,2,height=8.4)
    for mode in MODE_COLOR:
        g=d[(d['mode']==mode)&(d.condition=="unmasked")]
        curves(a[0,0],g,"episodes","auc_cross",color=MODE_COLOR[mode],label=MODE_NAME[mode])
        curves(a[0,1],g,"episodes","auc_within",color=MODE_COLOR[mode],label=MODE_NAME[mode])
    for ax in a[0]:ax.set_xscale("log");ax.axhline(.5,color=GREY,ls="--",lw=.8);ax.set(xlabel="TD training episodes",ylim=(.43,1.04));ax.legend(fontsize=8)
    a[0,0].set(title="A  Distinguishing goal from its other-room twin",ylabel="Room-specific value AUC")
    a[0,0].axhline(.8,color=GREY,ls=":",lw=.8)
    a[0,1].set(title="B  Local goal learning remains possible",ylabel="Within-room value AUC")
    drops=[]
    for (mode,cond,seed),g in d.groupby(["mode","condition","seed"]):
        final=g.sort_values("episodes").iloc[-1]
        drops.append({"mode":mode,"condition":cond,"seed":seed,"peak_to_final_drop":g.auc_within.max()-final.auc_within})
    drops=pd.DataFrame(drops)
    for i,mode in enumerate(MODE_COLOR):
        for j,cond in enumerate(["unmasked","masked"]):
            g=drops[(drops['mode']==mode)&(drops.condition==cond)]
            dots(a[1,0],g.peak_to_final_drop,i*2+j,MODE_COLOR[mode],marker="o" if j==0 else "s")
    a[1,0].set(title="C  Blocking room-B updates reduces\ntranslated-room interference",ylabel="Within-room AUC: peak minus final",xticks=range(4),xticklabels=["Rotated\nall updates","Rotated\nB masked","Translated\nall updates","Translated\nB masked"])
    for i,mode in enumerate(MODE_COLOR):
        base=v[(v['mode']==mode)&(v.condition=="unmasked")].set_index("seed")
        lesion=v[(v['mode']==mode)&(v.condition=="lesion")&(v.lesion_p==1)].set_index("seed")
        if len(base)!=8 or set(base.index)!=set(lesion.index):raise ValueError("Unpaired TD lesion records")
        for seed in base.index:
            a[1,1].plot([i*2,i*2+1],[base.loc[seed,"auc_cross_final"],lesion.loc[seed,"auc_cross_final"]],color=MODE_COLOR[mode],alpha=.35,lw=.8)
        dots(a[1,1],base.auc_cross_final,i*2,MODE_COLOR[mode]);dots(a[1,1],lesion.auc_cross_final,i*2+1,MODE_COLOR[mode])
    a[1,1].axhline(.5,color=GREY,ls="--",lw=.8)
    a[1,1].set(title="D  Heading removal disrupts the rotated-room advantage",ylabel="Room-specific value AUC",ylim=(.4,1.05),xticks=range(4),xticklabels=["Rotated\nintact","Rotated\nremoved","Translated\nintact","Translated\nremoved"])
    title(fig,"A shared code changes downstream value learning and interference","Frozen predictive networks; eight per arrangement. TD updates train a linear value readout, not an autonomous policy.")
    ev.stats["td"]={f"{mode}_{cond}_{dose}":{"auc_cross":describe(g.auc_cross_final),"criterion_reached":int(g.eps_to_crit_cross.notna().sum()),"n":len(g)} for (mode,cond,dose),g in v.groupby(["mode","condition","lesion_p"])}
    ev.stats["interference"]={f"{mode}_{cond}":describe(g.peak_to_final_drop) for (mode,cond),g in drops.groupby(["mode","condition"])}
    ev.save(fig,"03_value_and_interference",{"curves":d,"endpoints":v,"interference":drops},
            ["code == network; all unmasked curves, matched masked controls", "Heading removal: lesion_p == 1, paired by seed"],
            ["TD readout training on fixed trajectories is not policy learning", "Peak-to-final drop is a descriptive trajectory statistic", "Masking removes room-B learning updates; it does not remove room-B sensory input"])


def navigation(ev):
    d=ev.read(DATA/"blind_navigation.csv",["arena","kind","hd_mode","seed","f_true","f_90","f_180","f_270","f_none","n_ep"])
    p=ev.read(DATA/"blind_navigation_pair.csv",["arena","kind","hd_mode","seed","design","J00","n_ep"])
    gt=ev.read(DATA/"blind_navigation_groundtruth.csv",["arena","kind","f_true","f_90","f_180","f_270","f_none"])
    endpoints=["f_true","f_90","f_180","f_270","f_none"]
    if not np.allclose(d[endpoints].sum(axis=1),1,atol=1e-5):raise ValueError("Navigation endpoint fractions do not sum to one")
    fig,a=figure(2,2,height=9)
    cols=["#0072B2","#009E73","#E69F00","#CC79A7","#B7B7B7"]
    grouped=[]
    for k,arena in enumerate(["s2","s4"]):
        ax=a[0,k];labs=[]
        for i,(kind,hd) in enumerate([("trained",h) for h in HD]+[("untrained","full")]):
            rows=d[(d.arena==arena)&(d.kind==kind)&(d.hd_mode==hd)]
            mean=rows[endpoints].mean();left=0
            for j,col in enumerate(endpoints):
                ax.barh(i,mean[col],left=left,height=.6,color=cols[j],label=["Correct goal","90-degree image","180-degree image","270-degree image","No goal image"][j] if i==0 else None)
                if mean[col]>.09:ax.text(left+mean[col]/2,i,f"{mean[col]:.1%}",ha="center",va="center",fontsize=8,color="black")
                left+=mean[col]
            labs.append((HD_LABELS[HD.index(hd)] if kind=="trained" else "Untrained full")+f" (n={len(rows)})")
            grouped.append({"arena":arena,"kind":kind,"hd_mode":hd,"n_networks":len(rows),**mean.to_dict()})
        mem=gt[(gt.arena==arena)&(gt.kind=="gt_memoryless")].iloc[0]
        ax.scatter(mem.f_true,5,marker="D",color="black",s=35,label="Memoryless: correct goal")
        labs.append("Memoryless control")
        ax.set(title=f"{'A' if k==0 else 'B'}  {'Half-turn' if k==0 else 'Quarter-turn'} arena",yticks=range(6),yticklabels=labs,xlim=(0,1),xlabel="Fraction of navigation trials")
        ax.invert_yaxis()
        for j,hd in enumerate(HD):
            r=d[(d.arena==arena)&(d.kind=="trained")&(d.hd_mode==hd)]
            dots(a[1,0],r.f_true,j+(k-.5)*.3,COLORS[hd],width=.04,marker="o" if k==0 else "^")
            r=p[(p.arena==arena)&(p.kind=="trained")&(p.hd_mode==hd)&(p.design=="far")]
            vals=r.J00/r.n_ep
            dots(a[1,1],vals,j+(k-.5)*.3,COLORS[hd],width=.04,marker="o" if k==0 else "^")
    for ax in a[1]:
        ax.set(xticks=range(4),xticklabels=HD_LABELS,ylim=(-.02,1.03))
        ax.plot([],[],"o",color=GREY,label="Half-turn arena")
        ax.plot([],[],"^",color=GREY,label="Quarter-turn arena")
    a[1,0].set(title="C  Single-goal performance varies across networks",ylabel="Correct-goal trial fraction");a[1,0].legend(fontsize=8)
    a[1,1].set(title="D  Harder paired-goal prediction failed",ylabel="Both goals correct, far design")
    a[1,1].axhline(.8,color="black",ls="--",lw=1,label="Declared full-heading target: 0.80");a[1,1].legend(fontsize=7.5)
    handles, legend_labels = a[0,0].get_legend_handles_labels()
    fig.legend(handles, legend_labels, loc="outside lower center", ncol=3, fontsize=8)
    title(fig,"Learned representations produce structured closed-loop errors","Views blank on five of six steps. A fitted goal controller uses shortest-path action-value targets; no RL policy was learned.")
    grouped=pd.DataFrame(grouped)
    pp=p[(p.kind=="trained")&(p.design=="far")].copy();pp["both_correct_fraction"]=pp.J00/pp.n_ep
    ev.stats["navigation"]=grouped.to_dict("records")
    ev.stats["paired_navigation"]={f"{arena}_{hd}":describe(g.both_correct_fraction) for (arena,hd),g in pp.groupby(["arena","hd_mode"])}
    ev.save(fig,"04_navigation_and_failure",{"networks":d,"grouped":grouped,"paired_far":pp,"groundtruth":gt},
            ["All trained signal conditions and untrained controls; both arenas", "Paired goals: far design, J00/n_ep; unconditional fraction over all trials"],
            ["Controller fitted using privileged shortest-path targets; backbone frozen", "No reinforcement-learning emergence or animal behavior measured", "The full-heading paired-goal positive control failed the predeclared target", "Memoryless point is a controller control, not an independent-network population"])


def retention(ev):
    b=ev.read(DATA/"stage2_retention_bins.csv",["mode","seed","step","tint","lo","hi","lag_mean","F","B","net_logit","net_knn","rho_net_logit"])
    n=ev.read(DATA/"stage2_retention_networks.csv",["arm","seed","half_lag_net_logit","Q","A_net_logit","Bhi_net_logit","Bhi_mem_logit"])
    b=b[(b['mode']=="translation")&(b.step.astype(str)=="80000")&(b.tint==0)].copy()
    valid=b.dropna(subset=["lag_mean","net_logit"])
    fig,a=figure(1,3,height=4.9)
    for col,color,lab,style in [("net_logit","#0072B2","Network, linear","-"),("net_knn","#009E73","Network, kNN","-"),("F",GREY,"Pipeline floor","--"),("B","#D55E00","Observer ceiling",":")]:
        q=valid.dropna(subset=[col])
        if len(q):
            mean=q.groupby(["lo","hi"]).agg(x=("lag_mean","mean"),y=(col,"mean"))
            for _,g in q.groupby("seed"):a[0,0].plot(g.lag_mean,g[col],color=color,alpha=.15,lw=.6,ls=style)
            a[0,0].plot(mean.x,mean.y,color=color,lw=2,label=lab,ls=style,marker="o",ms=3)
    a[0,0].set_xscale("log");a[0,0].set(title="A  Knowable room identity becomes hard to decode",xlabel="Steps since informative input",ylabel="Held-out room accuracy",ylim=(.4,1.06));a[0,0].legend(fontsize=7.2)
    for _,g in valid.groupby("seed"):
        a[0,1].plot(g.lag_mean,g.rho_net_logit,color="#0072B2",alpha=.18,lw=.75)
    mean=valid.groupby(["lo","hi"]).agg(x=("lag_mean","mean"),y=("rho_net_logit","mean"))
    a[0,1].plot(mean.x,mean.y,color="#0072B2",lw=2.2,marker="o",ms=3.5)
    a[0,1].set_xscale("log");a[0,1].axhline(0,color=GREY,ls="--",lw=.8)
    a[0,1].set(title="B  Excess above the measured floor",xlabel="Steps since informative input",ylabel="Normalized decoding excess",ylim=(-.2,1.08))
    t=n[n.arm=="translation"].copy();r=n[n.arm=="rotation"].copy()
    for i,(rows,lab) in enumerate([(r,"Rotated"),(t,"Translated")]):
        dots(a[0,2],rows.Bhi_net_logit,i-.12,MODE_COLOR["rotation" if i==0 else "translation"],width=.04)
        dots(a[0,2],rows.Bhi_mem_logit,i+.12,GREY,width=.04,marker="s")
    a[0,2].set(title="C  Compare only observer-knowable states",ylabel="Room accuracy where ceiling is at least 0.99",xticks=[0,1],xticklabels=["Rotated","Translated"],ylim=(.4,1.06));a[0,2].plot([],[],"o",color=GREY,label="Network");a[0,2].plot([],[],"s",color=GREY,label="Current-input code");a[0,2].legend(fontsize=7.4)
    title(fig,"Available evidence and retained room information are separate measurements","Eight translation networks; thin lines show networks. Normalized decoding excess is not a fraction of mutual information.")
    ev.stats["retention_translation"]={"half_lag":describe(t.half_lag_net_logit),"position_Q":describe(t.Q),"known_state_accuracy":describe(t.Bhi_net_logit)}
    ev.save(fig,"05_retention_and_ceiling",{"lag_bins":valid,"network_endpoints":n[n.arm.isin(["rotation","translation"])]},
            ["Translation, final step 80000, tint 0; finite lag/accuracy bins", "Endpoints: unmodified rotation and translation arms only"],
            ["Observer ceiling depends on its specified inputs, prior, and world", "Chance decoding is not proof of absent information", "Lag-bin means use equal network weights; state counts are not replicates", "Normalized excess remains unclipped"])


def report_rates(ev):
    parts=[]
    mapping={"base_tr":0.,"room_p008":.008,"room_p040":.04,"room_p200":.2,"roomaux":1.}
    for p in sorted(ROUND5.glob("*_final_summary.csv")):
        prefix=p.name.split("_s")[0]
        if prefix not in mapping:raise ValueError(f"Unrecognized report-rate arm: {p.name}")
        d=ev.read(p,["seed","rho_tail_net_logit","rho_tail_net_knn","Q","tail_net_logit","F_tail"])
        if len(d)!=1:raise ValueError(f"Expected one row in {p}")
        d["rate"]=mapping[prefix];d["arm"]=prefix;parts.append(d)
    d=pd.concat(parts,ignore_index=True)
    if d.duplicated(["rate","seed"]).any() or not (d.groupby("rate").seed.nunique()==6).all():raise ValueError("Report-rate matrix must have six distinct networks per arm")
    fig,a=figure(1,3,height=4.7)
    rates=sorted(mapping.values())
    for ax,col,ttl,yl in [(a[0,0],"rho_tail_net_logit","A  Sparse reports sustain long-lag decoding","Normalized excess at lag at least 20"),(a[0,1],"rho_tail_net_knn","B  Nonlinear decoder gives a similar pattern","Normalized excess at lag at least 20"),(a[0,2],"Q","C  Local-position quality remains high","Within-room position score Q")]:
        for seed,g in d.groupby("seed"):
            g=g.sort_values("rate");ax.plot(range(len(g)),g[col],color="#0072B2",alpha=.3,lw=.8)
        for i,rate in enumerate(rates):
            rs=d[d.rate==rate];dots(ax,rs[col],i,"#0072B2",width=.06)
            ax.plot([i-.2,i+.2],[rs[col].median()]*2,color="#D55E00",lw=1.8)
        ax.set(title=ttl,xlabel="Room-report probability",ylabel=yl,xticks=range(5),xticklabels=["0","0.008","0.04","0.2","1"])
    a[0,0].set_ylim(-.1,1.08);a[0,1].set_ylim(-.1,1.08);a[0,2].set_ylim(.99,1)
    for ax in a[0,:2]:ax.axhline(0,color=GREY,ls="--",lw=.8)
    title(fig,"An auxiliary room objective changes memory under the tested training recipe","Six paired seeds per arm. Black ticks: means; orange ticks: medians. Declared graded-law predictions failed.")
    ev.stats["report_rates"]={str(rate):{"linear":describe(g.rho_tail_net_logit),"knn":describe(g.rho_tail_net_knn),"Q":describe(g.Q)} for rate,g in d.groupby("rate")}
    ev.save(fig,"06_report_objective",{"networks":d},["All 30 final summaries: five report probabilities, six paired seeds each"],
            ["An auxiliary supervised report is not an animal reward manipulation", "The graded retention-law predictions failed; saturation is descriptive", "Equal event rate does not equal equal loss payoff or equal gradient", "Fixed probability categories are shown at equal horizontal spacing"])


def door_and_worth(ev):
    d=ev.read(DOOR/"lag/k2_door_lag_cells.csv",["network","lag","door","group","mean_excess","n"])
    d=d[d.group=="all"].copy()
    w=ev.read(DATA/"worth_by_door_distance.csv",["arrangement","signal","conditioning","k","subset","door_distance","V_mean","v"])
    w=w[(w.arrangement=="translation")&(w.signal=="full")&(w.conditioning=="rollout")&(w.subset=="post_junction_B>=0.99")].copy()
    if w.duplicated(["k","door_distance"]).any():raise ValueError("Duplicate worth curve coordinates")
    fig,a=figure(1,2,height=4.9)
    bins=["6-10","11-20",">20"]
    for j,door in enumerate(["near","mid","far"]):
        color=["#0072B2","#009E73",GREY][j]
        for i,lag in enumerate(bins):
            g=d[(d.door==door)&(d.lag==lag)]
            if g.network.nunique()!=12:raise ValueError("Door confirmation requires twelve networks per lag/door cell")
            dots(a[0,0],g.mean_excess,i+(j-1)*.23,color,width=.035)
        a[0,0].plot([],[],"o",color=color,label=door.capitalize()+" door distance")
    a[0,0].axhline(0,color=GREY,ls="--",lw=.8)
    a[0,0].set(title="A  Room decoding varies with door proximity",xlabel="Lag since informative input (steps)",ylabel="Accuracy excess over current-input decoder",xticks=range(3),xticklabels=bins)
    a[0,0].legend(fontsize=8)
    for horizon,color in [(1,GREY),(5,"#0072B2"),(20,"#009E73"),(50,"#D55E00")]:
        q=w[w.k==horizon].sort_values("door_distance")
        a[0,1].plot(q.door_distance,q.V_mean,marker="o",ms=3,color=color,label=f"Horizon {horizon}")
    a[0,1].set(title="B  Prediction payoff depends on location and horizon",xlabel="Distance to door (cells)",ylabel="Movement-conditioned plug-in gap\n(pixel MSE)")
    a[0,1].set_yscale("symlog",linthresh=1e-7);a[0,1].legend(fontsize=8)
    title(fig,"The predictive relevance of room identity is spatially localized","Door cells: twelve networks; forecast gap: movement-conditioned plug-in calculation, not network replicates.")
    ev.stats["door_lag_cells"]={f"{lag}_{door}":describe(g.mean_excess) for (lag,door),g in d.groupby(["lag","door"])}
    ev.stats["worth_by_door_distance"]=w.to_dict("records")
    summary=DOOR/"moves/k2_door_moves_list11-25.txt"
    ev.inputs[str(summary.relative_to(REPO))]={"sha256":sha(summary),"kind":"original matched-analysis summary"}
    ev.stats["door_movement_matched_original_summary"]=summary.read_text()
    ev.save(fig,"07_door_and_predictive_worth",{"door_cells":d,"worth":w},
            ["Door confirmation: group == all, all lag and distance bins; n=12 networks", "Worth: translation arrangement, full signal, rollout conditioning, observer-knowable room steps; all horizons"],
            ["Panel A matches lag bins only, not exact movement strata", "The original movement-matched confirmation is preserved separately as text; per-state reanalysis is unavailable locally", "Near-door variation does not establish a universal payoff-retention law", "Panel B is a movement-conditioned plug-in forecast gap, potentially an upper bound on reduced-information Bayes risk; not policy-free value"])


def path_sampling(ev):
    d=ev.read(P7/"phase0_41_per_network.csv",["clock","policy","seed","half_lag_net_logit","A_net_logit","rho_tail_net_logit","n_elig_lag_ge20"])
    probe=ev.read(P7/"phase0_43_per_network.csv",["clock","side","seed","half_lag_net_logit","A_net_logit","rho_tail_net_logit"])
    d=d[d.clock=="junction"].copy();probe=probe[(probe.clock=="junction")&(probe.side==6)].copy()
    policies=["wall_follow_right","home_base_A_beta0.25","alternate_T10","alternate_T15","alternate_T30","alternate_T60","alternate_T5","long_A60_short_B5"]
    labels=["Wall following","Home base","Alternate 10","Alternate 15","Alternate 30","Alternate 60","Alternate 5","Long A / short B"]
    paired=[]
    for policy in policies:
        g=d[d.policy==policy].merge(probe[["seed","half_lag_net_logit","A_net_logit","rho_tail_net_logit"]],on="seed",suffixes=("_policy","_probe"),validate="one_to_one")
        if len(g)!=8:raise ValueError("Path comparison requires eight paired networks")
        for metric in ["half_lag_net_logit","A_net_logit","rho_tail_net_logit"]:g[metric+"_difference"]=g[metric+"_policy"]-g[metric+"_probe"]
        paired.append(g)
    paired=pd.concat(paired,ignore_index=True)
    fig,a=figure(1,3,width=13,height=5.7)
    for i,(metric,ttl,yl) in enumerate([("half_lag_net_logit","A  Apparent half-lag changes with paths","Policy minus shared-probe half-lag (steps)"),("A_net_logit","B  Room decoding can gain a policy shortcut","Policy minus shared-probe room accuracy"),("rho_tail_net_logit","C  Long-lag retention also shifts","Policy minus shared-probe normalized excess")]):
        ax=a[0,i]
        for j,policy in enumerate(policies):
            g=paired[paired.policy==policy];vals=g[metric+"_difference"].to_numpy(float);finite=vals[np.isfinite(vals)]
            if len(finite):
                ax.scatter(finite,j+np.linspace(-.13,.13,len(finite)),color="#0072B2",s=18,alpha=.7)
                ax.plot([np.median(finite)]*2,[j-.25,j+.25],color="black",lw=1.7)
            if len(finite)!=len(vals):
                label=f"{len(vals)-len(finite)}/8 {'infinite' if np.isinf(vals).any() else 'undefined'}"
                ax.text(.98,j,label,ha="right",va="center",transform=ax.get_yaxis_transform(),fontsize=7.8)
        ax.axvline(0,color=GREY,lw=.8);ax.set(title=ttl,xlabel=yl,yticks=range(8),yticklabels=labels if i==0 else [],ylim=(7.6,-.6))
    title(fig,"Changing sampled behavior changes memory measurements without changing the network","Same eight translation networks. Dots: paired differences; black ticks: medians. Nonfinite values are labeled, not replaced.")
    ev.stats["path_sampling"]={policy:{metric:describe(g[metric+"_difference"]) for metric in ["half_lag_net_logit","A_net_logit","rho_tail_net_logit"]} for policy,g in paired.groupby("policy")}
    ev.save(fig,"08_policy_sampling_confounds",{"paired_networks":paired},
            ["Junction clock; unchanged translation networks; side-6 shared random-walk probe", "Join policies to probe by seed; n=8 per policy; finite points only plotted, all nonfinite entries counted"],
            ["This is a sampling effect, not learning a new policy or changing weights", "Short visits can censor memory decay and make fitted half-lag infinite", "Asymmetric policies correlate room identity with time and can inflate room decoding", "The shared probe controls the evaluation distribution; it does not imply identical training experience"])


def extent_negative(ev):
    d=ev.read(P7/"phase0_43_per_network.csv",["clock","side","seed","half_lag_net_logit","loss_th0to5","Q"])
    d=d[d.clock=="junction"].copy();sides=sorted(d.side.unique())
    fig,a=figure(1,3,height=4.8)
    for ax,col,ttl,yl in [(a[0,0],"half_lag_net_logit","A  Similar fitted half-lags are misleading here","Fitted half-lag (steps)"),(a[0,1],"loss_th0to5","B  Forecasting fails after room expansion","Prediction MSE"),(a[0,2],"Q","C  Local-position quality also deteriorates","Within-room position score Q")]:
        for seed,g in d.groupby("seed"):
            g=g.sort_values("side");ax.plot(range(len(g)),g[col],color=GREY,alpha=.25,lw=.8)
        for i,side in enumerate(sides):dots(ax,d[d.side==side][col],i,"#0072B2" if side==6 else "#D55E00",width=.08)
        ax.set(title=ttl,xlabel="Room side (cells)",ylabel=yl,xticks=range(len(sides)),xticklabels=[str(s) for s in sides])
    a[0,1].set_yscale("log")
    title(fig,"Room expansion is an out-of-distribution failure, not a memory scaling law","Same eight networks trained in side-6 rooms; no retraining. Larger-room half-lags fail the prediction-competence condition.")
    ev.stats["room_extent"]={str(side):{col:describe(g[col]) for col in ["half_lag_net_logit","loss_th0to5","Q"]} for side,g in d.groupby("side")}
    ev.save(fig,"09_extent_negative_control",{"networks":d},["Junction clock; all four recorded room sides; same eight networks, no training"],
            ["Poor out-of-distribution prediction invalidates interpretation as a learned room-size/retention relation", "No room-size scaling claim is supported"])


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=REPO/"project5_symmetry/Report/images/environment_memory")
    parser.add_argument("--derived",type=Path,default=REPO/"outputs/environment_memory")
    parser.add_argument("--dpi",type=int,default=190)
    args=parser.parse_args()
    plt.rcParams.update({"font.size":9,"axes.titlesize":9.5,"axes.labelsize":9,"legend.fontsize":8,
                         "xtick.labelsize":8,"ytick.labelsize":8,"axes.spines.top":False,
                         "axes.spines.right":False,"pdf.fonttype":42,"savefig.pad_inches":.12})
    ev=Evidence(args.out.resolve(),args.derived.resolve(),args.dpi)
    failures=[]
    for fn in [symmetry,emergence,td_learning,navigation,retention,report_rates,door_and_worth,path_sampling,extent_negative]:
        try:
            fn(ev)
            print(f"complete: {ev.plates[-1]['name']}")
        except Exception as exc:
            plt.close("all")
            failures.append({"analysis":fn.__name__,"type":type(exc).__name__,"message":str(exc)})
            print(f"FAILED: {fn.__name__}: {exc}",file=sys.stderr)
    revision=subprocess.run(["git","rev-parse","HEAD"],cwd=REPO,text=True,capture_output=True,check=True).stdout.strip()
    record={"created_utc":datetime.now(timezone.utc).isoformat(),"command":sys.argv,"source_revision":revision,
            "script":str(Path(__file__).resolve()),"script_sha256":sha(__file__),
            "scope":"Reaggregation of existing local result tables; no checkpoint loading, decoder refitting, new training, or cloud compute",
            "replicate_unit":"Independent network; paired seeds where specified. Exact observer tables and controller controls are not network replicates.",
            "inputs":ev.inputs,"plates":ev.plates,"failures":failures,"statistics":ev.stats,
            "unavailable":["Per-state movement-matched door confirmation arrays are not local; the original summary is preserved, not regenerated",
                           "Report-withdrawal and corrected-transfer raw records from later campaigns are remote; no synthetic points drawn",
                           "No intrinsic-motivation training campaign in these plotted tables; supervised report loss is not intrinsic motivation"]}
    path=ev.derived/"provenance.json"
    path.write_text(json.dumps(clean_json(record),indent=2,allow_nan=False)+"\n")
    (ev.derived/"summary.json").write_text(json.dumps(clean_json(ev.stats),indent=2,allow_nan=False)+"\n")
    print(f"{len(ev.plates)} plates; {len(ev.inputs)} source files; {len(failures)} failures; provenance: {path}")
    return int(bool(failures))


if __name__=="__main__":
    raise SystemExit(main())
