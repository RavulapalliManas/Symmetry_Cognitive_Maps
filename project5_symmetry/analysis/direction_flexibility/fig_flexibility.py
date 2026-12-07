"""Display the signed goal assay and paired utility of the same source directions."""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

from goal_transfer_checkpoint import XY
from wall_train import LAYOUTS
from fig_pca_copy import head, axis, INK, NULL

TEAL = "#007e79"
BLUE = "#25577c"
GRAY = "#778492"
RUST = "#a95631"


def plot(result, output):
    fig = plt.figure(figsize=(176/25.4,117/25.4))
    grid = fig.add_gridspec(2,2,left=.113,right=.974,bottom=.191,top=.908,
                            wspace=.46,hspace=.60)
    rows = json.loads((result/"summary.json").read_text())["cases"]
    spec = np.load(result/"doorway_confirmation_design.npz")
    means = pd.read_csv(result/"seed_results.csv").query("cohort=='doorway_159'")
    target = spec["wall"][:,24]
    patch = spec["change"][:,24]

    ax = fig.add_subplot(grid[0,0])
    ax.set_axis_off()
    head(ax,"a","Two changes, one source field")
    edges = np.arange(.5,19.5)
    first,last = min((target-patch).min(),(target+patch).min()),max(
        (target+patch).max(),(target-patch).max())
    for i,(values,title) in enumerate(((target+patch,"Change +"),(target-patch,"Change −"))):
        m = ax.inset_axes([.03+.50*i,.06,.42,.83])
        m.pcolormesh(edges,edges,values.reshape(18,18).T,vmin=first,vmax=last,
                     cmap="cividis",linewidth=0,shading="flat")
        m.plot([9.5,9.5],[.5,18.5],c="white",lw=.45,ls="--",alpha=.7)
        for y in LAYOUTS["doorway"]:
            m.plot([9.5,9.5],[y-.5,y+.5],c=INK,lw=1,solid_capstyle="butt")
        m.scatter(*XY[spec["support"][0,:16]].T,s=5,fc="white",ec=INK,lw=.35)
        m.set(xlim=(.5,18.5),ylim=(.5,18.5),xticks=[],yticks=[],aspect="equal")
        m.set_title(title,pad=3,fontsize=7)
        m.text(.25,-.06,"Source",transform=m.transAxes,ha="center",va="top",fontsize=6.1)
        m.text(.75,-.06,"Target",transform=m.transAxes,ha="center",va="top",fontsize=6.1)

    ax = fig.add_subplot(grid[0,1])
    head(ax,"b","The same band changes sign")
    for i,case in enumerate(rows.values()):
        pairs = -np.asarray(case["zero_shot_band_cost"]["seeds"]), np.asarray(
            case["added_band_change_gain"]["seeds"])
        for j,(v,col) in enumerate(zip(pairs,(RUST,TEAL),strict=True)):
            y = i + (-.16 if j==0 else .16)
            ax.plot([0,np.median(v)],[y,y],c=col,lw=.8)
            ax.scatter(v,y+np.linspace(-.060,.060,len(v)),s=10,c=col,alpha=.42,lw=0)
            ax.scatter(np.median(v),y,s=26,c=col,marker="D",ec="white",lw=.5,zorder=3)
    ax.axvline(0,c=NULL,lw=.65)
    ax.set(xlabel="Band benefit (change energy units)",yticks=range(3),
           yticklabels=["Doorway §159","Doorway §158","End detour"],ylim=(-.47,2.46))
    ax.invert_yaxis()
    ax.tick_params(axis="y",length=0)
    ax.text(.015,.02,"Zero-shot cost",color=RUST,transform=ax.transAxes,fontsize=6.3)
    ax.text(.985,.02,"16-label gain",color=TEAL,transform=ax.transAxes,fontsize=6.3,ha="right")

    ax = fig.add_subplot(grid[1,0])
    head(ax,"c","Correcting the changed field")
    curves = (("trained","top12",GRAY,"-","Top 12"),
              ("trained","with_band",TEAL,"-","With PCs 17–40"),
              ("reservoir","with_band",BLUE,"--","Reservoir, same ranks"),
              ("coordinate","coordinate",RUST,":","Coordinates"))
    handles = []
    for role,method,c,ls,label in curves:
        p = means.query("role==@role and method==@method").pivot(
            index="seed",columns="budget",values="change")
        ax.fill_between(p.columns,p.quantile(.25),p.quantile(.75),color=c,alpha=.12,linewidth=0)
        ax.plot(p.columns,p.median(),color=c,ls=ls,lw=1.35,marker="o",ms=3)
        handles.append(Line2D([],[],color=c,ls=ls,lw=1.35,label=label))
    ax.set(xlabel="Target labels",ylabel="Change error / change energy",xticks=[0,4,8,16,32],
           ylim=(0,2.25),yticks=[0,.5,1,1.5,2])
    axis(ax)
    ax.legend(handles=handles,loc="lower center",bbox_to_anchor=(.50,-.48),
              ncol=2,fontsize=6.15,frameon=False,handlelength=1.3,
              handletextpad=.38,columnspacing=1.2)

    ax = fig.add_subplot(grid[1,1])
    head(ax,"d","Does prediction training help?")
    point_styles = ((TEAL,"o"),(BLUE,"s"))
    labels = ("vs. open-trained","vs. reservoir")
    for i,case in enumerate(rows.values()):
        for j,(tag,(c,marker)) in enumerate(zip(("open_control","reservoir_control"),
                                                 point_styles,strict=True)):
            v = np.asarray(case[tag]["seeds"])
            y = i + (-.14 if j==0 else .14)
            ax.plot([0,np.median(v)],[y,y],c=c,lw=.8)
            ax.scatter(v,y+np.linspace(-.062,.062,len(v)),s=10,c=c,alpha=.52,marker=marker,lw=0)
            ax.scatter(np.median(v),y,s=26,c=c,marker="D",ec="white",lw=.5,zorder=3)
    ax.axvline(0,c=NULL,lw=.65)
    ax.set(xlabel="Learned-code benefit at 16 labels",xticks=[-.10,-.05,0,.025],yticks=range(3),
           yticklabels=["Doorway §159","Doorway §158","End detour"],ylim=(-.44,2.43))
    ax.invert_yaxis()
    ax.tick_params(axis="y",length=0)
    ax.legend(handles=[Line2D([],[],color=c,marker=m,ls="",ms=3,label=t) for (c,m),t in
                       zip(point_styles,labels,strict=True)],loc="lower center",
              bbox_to_anchor=(.50,-.48),fontsize=6.4,frameon=False,ncol=2,
              handlelength=.75,columnspacing=1.1)
    output.mkdir(parents=True,exist_ok=True)
    fig.savefig(output/"fig_direction_flexibility.pdf")
    fig.savefig(output/"fig_direction_flexibility.png",dpi=250)
    plt.close(fig)


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("results",type=Path)
    p.add_argument("output",type=Path)
    a=p.parse_args()
    plot(a.results,a.output)
