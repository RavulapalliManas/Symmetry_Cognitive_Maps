"""Print figure for source-only goal readouts after a wall change."""
import argparse
from pathlib import Path

from matplotlib.colors import Normalize
from matplotlib.lines import Line2D
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from fig_pca_copy import head, INK, NULL
from wall_train import LAYOUTS

COLORS = {"end_detour": "#00818a", "doorway": "#b35c29"}
SYMBOLS = {"end_detour": "^", "doorway": "o"}
LAYOUT_NAMES = {"end_detour": "End detours", "doorway": "Central doorway"}
METHODS = ("full", "PCA", "RBF")
LABELS = ("Full", "12 PCs", "Gaussian")
CHECKPOINTS = [0, 50, 150, 600]


def schematic(fig, sub, spec):
    g = 24
    fields = (spec["open_field"][:,g], spec["wall"][:,g])
    norm = Normalize(vmin=min(x.min() for x in fields), vmax=1)
    for i, values in enumerate(fields):
        a = fig.add_subplot(sub[0,i])
        a.pcolormesh(np.arange(.5,19.5), np.arange(.5,19.5), values.reshape(18,18).T,
                     cmap="Blues", norm=norm, shading="flat")
        a.axvline(9.5,c="#acbac4",ls="--",lw=.6)
        if i:
            for r in LAYOUTS["end_detour"]:
                a.plot([9.5,9.5],[r-.5,r+.5],color=INK,lw=1.2,solid_capstyle="butt")
        gc = spec["goals"][g]
        a.plot(1+gc//18,1+gc%18,marker="+",c="white",ms=5,mew=1.1)
        a.text(4.7,19.45,"Source",ha="center",fontsize=6.1,color=INK,clip_on=False)
        a.text(14.1,19.45,"Target",ha="center",fontsize=6.1,color=INK,clip_on=False)
        a.set(xlim=(.5,18.5),ylim=(.5,18.5),xticks=[],yticks=[],aspect="equal")
        if not i:
            a.text(0,1.30,"a",transform=a.transAxes,weight="bold",clip_on=False)
            a.text(.25,1.30,"New goal fields",transform=a.transAxes,weight="bold",clip_on=False)
        a.set_xlabel(("Open graph","Wall graph")[i],labelpad=3)


def plot(root, banks, out):
    means = pd.read_csv(root/"seed_means.csv")
    pair = pd.read_csv(root/"paired_seed_effects.csv")
    native = pair.query("vis=='blind' and history=='attempted' and method=='full'")
    main = means.query("vis=='blind' and history=='attempted' and method=='full' and step==600")
    checkpoints = native.query("matched_source").copy()
    spec = np.load(banks/"end_detour_design.npz")

    fig = plt.figure(figsize=(176/25.4, 105/25.4))
    g = fig.add_gridspec(2,3, left=.107,right=.95,bottom=.17,top=.9,hspace=.7,wspace=.69)
    schematic(fig,g[0,0].subgridspec(1,2,wspace=.22),spec)
    y_range = checkpoints[["reservoir_wall_matched","reservoir_open_matched"]].to_numpy()
    y_limits = (min(-.10,np.nanmin(y_range)-.04), max(.35,np.nanmax(y_range)+.14))
    for i, layout in enumerate(LAYOUTS):
        ax=fig.add_subplot(g[0,i+1])
        head(ax,"bc"[i],LAYOUT_NAMES[layout])
        dat=checkpoints[checkpoints.layout.eq(layout)]
        for goal_truth,col in (("wall","#087e8b"),("open","#7e8189")):
            z=dat.pivot(index="seed",columns="step",values=f"reservoir_{goal_truth}_matched").reindex(columns=CHECKPOINTS)
            ax.plot(range(4),z.T,color=col,lw=.54,alpha=.16)
            ax.plot(range(4),z.median(axis=0),marker="o",ms=3,color=col,lw=1.25)
        ax.axhline(0,color=NULL,lw=.6,ls="--")
        ax.set(xlabel="Updates after wall change",ylim=y_limits,xticks=range(4),xticklabels=CHECKPOINTS)
        if i==0:
            ax.set_ylabel("Target NMSE difference")
        if i==1:
            ax.legend(handles=[Line2D([],[],color=c,lw=1.2,label=t) for t,c in
                       (("Wall truth","#087e8b"),("Open truth","#7e8189"))],
                       fontsize=6,frameon=False,loc="upper left",
                       handlelength=1,handletextpad=.3,borderaxespad=.25)

    ax=fig.add_subplot(g[1,0])
    head(ax,"d","Held-out source fit")
    ja=main.pivot(index=["layout","seed"],columns="role",values="source_matched")
    xmax=float(ja[["reservoir","blocking"]].max().max())+.017
    xmin=max(0.,float(ja[["reservoir","blocking"]].min().min())-.018)
    ax.plot([xmin,xmax],[xmin,xmax],ls="--",lw=.6,c=NULL)
    for layout in LAYOUTS:
        v=ja.loc[layout]
        ax.scatter(v.reservoir,v.blocking,color=COLORS[layout],marker=SYMBOLS[layout],s=14)
    ax.set(xlabel="Reservoir source NMSE",ylabel="Wall-trained source NMSE",
           xlim=(xmin,xmax),ylim=(xmin,xmax))
    ax.xaxis.set_major_locator(plt.MaxNLocator(3))
    ax.yaxis.set_major_locator(plt.MaxNLocator(3))

    ax=fig.add_subplot(g[1,1])
    head(ax,"e","Detour-specific goal shape")
    for j, role in enumerate(("blocking","permeable","reservoir")):
        for i, layout in enumerate(LAYOUTS):
            y=main[main.role.eq(role)&main.layout.eq(layout)].wall_coef_matched.dropna().values
            pos=j+(i-.5)*.27
            ax.scatter(pos+np.linspace(-.065,.065,len(y)),y,marker=SYMBOLS[layout],
                       c=COLORS[layout],s=12,alpha=.82)
            ax.hlines(np.median(y),pos-.095,pos+.095,color=COLORS[layout],lw=1.15)
    ax.axhline(0,color=NULL,lw=.6,ls="--")
    ax.set(xticks=[0,1,2],xticklabels=["Wall-trained","Permeable","Reservoir"],
           ylabel="Wall-specific coefficient")
    ax.tick_params(axis="x",length=0,labelrotation=16)

    ax=fig.add_subplot(g[1,2])
    head(ax,"f","Matching across readouts")
    dense = pd.read_csv(root/"matched_methods.csv").query("matched_all")
    final = dense.pivot(index=["layout","method","seed"],columns="role",values="target")
    final["difference"] = final.blocking - final.reservoir
    for j, method in enumerate(METHODS):
        for i, layout in enumerate(LAYOUTS):
            r = final.xs((layout,method),level=("layout","method")).difference
            y=j+(i-.5)*.35
            c=COLORS[layout]
            if len(r):
                ax.scatter(r,y+np.linspace(-.09,.09,len(r)),c=c,marker=SYMBOLS[layout],s=10,alpha=.6)
                ax.scatter(r.median(),y,s=22,marker=SYMBOLS[layout],c=c,edgecolors="white",linewidths=.4)
    ax.axvline(0,color=NULL,lw=.6,ls="--")
    ax.set(xlabel="Target NMSE difference",yticks=range(3),yticklabels=LABELS,ylim=(2.52,-.52))
    ax.xaxis.set_major_locator(plt.MaxNLocator(4))
    fig.legend(handles=[Line2D([],[],marker=SYMBOLS[l],c=COLORS[l],ls="",ms=4,label=LAYOUT_NAMES[l])
               for l in LAYOUTS],loc="lower center",bbox_to_anchor=(.53,.012),ncol=2,
               frameon=False,fontsize=6.4,columnspacing=1.1)
    out.mkdir(parents=True,exist_ok=True)
    fig.savefig(out/"fig_wall_goal_transfer.pdf")
    fig.savefig(out/"fig_wall_goal_transfer.png",dpi=220)
    plt.close(fig)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("results",type=Path)
    p.add_argument("banks",type=Path)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    plot(a.results,a.banks,a.out)
