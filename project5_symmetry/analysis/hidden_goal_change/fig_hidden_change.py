"""Show latent change detection and value correction under matched feedback budgets."""
from __future__ import annotations
import argparse
from pathlib import Path

from matplotlib.lines import Line2D
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from fig_pca_copy import axis, head, NULL

BLUE = "#25577c"
TEAL = "#007e79"
GRAY = "#778492"
RUST = "#a95631"
CASES=("doorway_159","doorway_158","end_detour_158")
NAMES=("Doorway §159","Doorway §158","End detour")


def curve(ax,data,col,c,label,style="-"):
    p=data.pivot(index="seed",columns="budget",values=col)
    ax.fill_between(p.columns,p.quantile(.25),p.quantile(.75),color=c,alpha=.13,lw=0)
    ax.plot(p.columns,p.median(),ls=style,marker="o",ms=3,c=c,lw=1.25,label=label)


def plot(data,folder):
    tab = pd.read_csv(data/"seed_results.csv")
    main = tab.query("cohort=='doorway_159' and role=='trained' and method=='with_band' and readout=='blind'")
    baseline = tab.query("cohort=='doorway_159' and role=='diagonal' and readout=='blind'")
    fig = plt.figure(figsize=(176/25.4,122/25.4))
    gs = fig.add_gridspec(2,2,left=.112,right=.969,bottom=.17,top=.915,wspace=.48,hspace=.65)
    ax = fig.add_subplot(gs[0,0])
    head(ax,"a","Evidence for a hidden change")
    curve(ax,main,"time_stratified_auc",TEAL,"Trained + PCs 17–40")
    curve(ax,baseline,"time_stratified_auc",GRAY,"Independent shocks","--")
    ax.axhline(.50,color=NULL,ls="--",lw=.55)
    ax.set(xlabel="Feedback after change",ylabel="Time-matched AUROC",
           xticks=[0,4,8,16],ylim=(.46,1.02))
    axis(ax)
    ax.legend(loc="upper left",fontsize=6.5,frameon=False)

    ax = fig.add_subplot(gs[0,1])
    head(ax,"b","True and false alarms")
    vals=(("timely","True change\nby eighth label",TEAL,"o"),
          ("false_alarm","No change\nfull tape",GRAY,"s"),
          ("corrupt_alarm","Single outlier\nfull tape",RUST,"^"))
    for i,(col,label,c,mark) in enumerate(vals):
        p=main.query("budget==8")[col].to_numpy()
        ax.scatter(i+np.linspace(-.13,.13,len(p)),p,s=10,c=c,marker=mark,alpha=.48,lw=0)
        ax.scatter(i,np.median(p),s=25,c=c,marker="D",ec="white",lw=.5,zorder=3)
    ax.set_xticks(range(3),[x[1] for x in vals])
    ax.set(xlim=(-.45,2.45),ylim=(-.02,1.02),ylabel="Episode fraction")
    axis(ax)

    ax = fig.add_subplot(gs[1,0])
    head(ax,"c","Learning the new value field")
    subset=tab.query("cohort=='doorway_159'")
    methods=(("trained","top12","blind",GRAY,"Top 12","-"),
             ("trained","with_band","blind",TEAL,"With PCs 17–40","-"),
             ("reservoir","with_band","blind",BLUE,"Tuned reservoir","--"),
             ("trained","with_band","oracle_onset",RUST,"Onset supplied",":"))
    for r,m,k,c,label,style in methods:
        curve(ax,subset.query("role==@r and method==@m and readout==@k"),"change",c,label,style)
    axis(ax)
    rng=subset.query("role in ['trained','reservoir'] and method in ['top12','with_band']").change
    ax.axhline(1,color=NULL,ls="--",lw=.50)
    ax.set(xlabel="Feedback after change",ylabel="Change error / change energy",
           ylim=(min(.58,rng.min()*.98),max(1.04,rng.max()*1.03)),xticks=[0,4,8,16])
    ax.legend(loc="lower center",bbox_to_anchor=(.50,-.49),ncol=2,fontsize=6.2,frameon=False,
              handlelength=1.45,columnspacing=1.0)

    ax = fig.add_subplot(gs[1,1])
    head(ax,"d","Benefit at eight labels")
    select=tab.query("budget==8 and readout=='blind'")
    for i,cohort in enumerate(CASES):
        p=select[select.cohort.eq(cohort)].pivot(index="seed",columns=["role","method"],values="change")
        learned=p["trained","with_band"]
        for j,(contrast,c,marker) in enumerate(((p["trained","top12"]-learned,TEAL,"o"),
                                                   (p["reservoir","with_band"]-learned,BLUE,"s"))):
            center=i+(.14 if j else -.14)
            ax.plot([0,np.median(contrast)],[center,center],lw=.75,c=c)
            ax.scatter(contrast,center+np.linspace(-.06,.06,len(contrast)),s=10,c=c,marker=marker,
                       alpha=.43,lw=0)
            ax.scatter(np.median(contrast),center,s=26,c=c,marker="D",ec="white",lw=.5,zorder=3)
    ax.axvline(0,color=NULL,lw=.65)
    ax.set(xlabel="Learned-code change error reduction",yticks=range(len(CASES)),
           yticklabels=NAMES,ylim=(-.45,2.44))
    ax.xaxis.set_major_locator(plt.MaxNLocator(5))
    ax.invert_yaxis()
    ax.tick_params(axis="y",length=0)
    ax.legend(handles=[Line2D([],[],c=TEAL,marker="o",ls="",ms=3,label="vs. top 12"),
                       Line2D([],[],c=BLUE,marker="s",ls="",ms=3,label="vs. reservoir")],
              loc="lower center",bbox_to_anchor=(.50,-.49),ncol=2,fontsize=6.3,frameon=False,
              handlelength=.8,columnspacing=1.0)
    folder.mkdir(parents=True,exist_ok=True)
    fig.savefig(folder/"fig_hidden_goal_change.pdf")
    fig.savefig(folder/"fig_hidden_goal_change.png",dpi=240)
    plt.close(fig)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("data",type=Path)
    p.add_argument("folder",type=Path)
    a=p.parse_args()
    plot(a.data,a.folder)
