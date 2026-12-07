"""Figures for the checkpoint diffusion analysis in ledger section 147."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import hsv_to_rgb
import numpy as np
import pandas as pd

NAVY="#16384c"
GROUPS={"s1":("Asymmetric","#7b6e9a"),"s2":("Half-turn","#197689"),"s4":("Quarter-turn","#ba5c32")}


def physical_color(x):
    u=(x-9.5)/8.5
    hue=np.arctan2(u[:,1],u[:,0])/(2*np.pi)%1
    radius=np.sqrt((u*u).sum(1))/np.sqrt(2)
    return hsv_to_rgb(np.c_[hue,.25+.57*radius,.91*np.ones(len(radius))])


def plot_geometry(ax,rows):
    for world,(label,color) in GROUPS.items():
        r=rows[rows.world==world]
        train=r[r.model=="trained"]
        for _,seed in train.groupby("seed"):
            ax.plot(seed.step/1000,seed.physical_far_a,color=color,lw=.55,alpha=.33)
        med=train.groupby("step").physical_far_a.median()
        cross=train.groupby("step").physical_far_c.median()
        ax.plot(med.index/1000,med,color=color,lw=1.5,label=label)
        ax.plot(cross.index/1000,cross,color=color,lw=.9,ls="--")
        ref=r[r.model=="reservoir2000"].physical_far_a.median()
        ax.scatter([4],[ref],marker="D",s=19,facecolor="white",edgecolor=color,linewidth=.95)
    ax.set(xlabel="Training updates (thousands)",ylabel="Rank agreement with spatial distance")
    ax.legend(frameon=False,loc="lower right")


def plot_neighbors(ax,rows):
    for i,(world,(title,color)) in enumerate(GROUPS.items()):
        r=rows[rows.world==world]
        t=r[r.model=="trained"]
        a=t[t.step==5000].set_index("seed").physical_neighbor_recall_a
        b=t[t.step==80000].set_index("seed").physical_neighbor_recall_a
        assert a.index.equals(b.index)
        for v,w in zip(a,b,strict=True):
            ax.plot([i-.13,i+.13],[v,w],color=color,alpha=.45,lw=.8)
        ax.scatter([i-.13]*len(a),a,facecolors="white",edgecolors=color,s=18,lw=.85)
        ax.scatter([i+.13]*len(b),b,color=color,s=18,lw=0)
        rf=r[r.model=="reservoir2000"].physical_neighbor_recall_a
        ax.scatter([i-.33]*len(rf),rf,marker="D",facecolors="white",edgecolors=color,s=16,lw=.8)
    ax.set_xticks(range(3),[label for label,_ in GROUPS.values()])
    ax.set_ylabel("Recall of immediate spatial neighbors")
    ax.set_ylim(0,.92)
    ax.text(.05,.965,"◇ Reservoir    ○ 5k    ● 80k",transform=ax.transAxes,va="top",
            color="#576d74",fontsize=7)


def plot_prediction(ax,rmse):
    order=["diffusion","pca","shuffle"]
    for row in rmse.itertuples():
        col=GROUPS[row.world][1]
        ds=[row.baseline-getattr(row,key) for key in order]
        ax.plot(range(3),ds,color=col,lw=.8,alpha=.48)
        ax.scatter(range(3),ds,color=col,s=16,lw=0)
    ax.axhline(0,color="#91a1a7",lw=.75)
    ax.set_xticks(range(3),["Diffusion","PCA","Shuffled\ndiffusion"])
    ax.set_ylabel("Reduction in held-out RMSE")
    ax.set_xlabel("Geometry added to the baseline predictor")


def main(data,output):
    plt.rcParams.update({"font.size":8,"axes.labelsize":8,"axes.titlesize":9,"legend.fontsize":7,
                         "axes.spines.top":False,"axes.spines.right":False,"pdf.fonttype":42,
                         "savefig.facecolor":"white"})
    fig,axs=plt.subplots(2,3,figsize=(9.15,5.2),layout="constrained")
    geometry=pd.read_csv(data/"geometry.csv").query("k == 12")
    rmse=pd.read_csv(data/"held_out_rmse.csv")
    with np.load(data/"display_embeddings.npz",allow_pickle=False) as m:
        xy=m["xy"]
        palette=physical_color(xy)
        configs=[("s2_seed0_ckpt5000","A   5,000 updates"),
                 ("s2_seed0_ckpt80000","B   80,000 updates"),
                 ("s2_reservoir10","C   Tuned reservoir")]
        for ax,(key,name) in zip(axs[0],configs,strict=True):
            d=m[key]
            ax.scatter(d[:,0],d[:,1],c=palette,s=11,lw=0,alpha=.83)
            ax.set_title(name,loc="left",fontweight="bold",color=NAVY)
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_xlabel("Diffusion coordinates")
            ax.spines[["left","bottom"]].set_color("#c5d0d4")
        inset=axs[0,0].inset_axes([.04,.72,.20,.24])
        inset.scatter(xy[:,0],xy[:,1],c=palette,s=3,lw=0)
        inset.set(xticks=[],yticks=[],title="Arena color key")
        inset.title.set_fontsize(5.8)
        inset.spines[["left","bottom"]].set_color("#c5d0d4")
    plot_geometry(axs[1,0],geometry)
    plot_neighbors(axs[1,1],geometry)
    plot_prediction(axs[1,2],rmse)
    for ax,title in zip(axs[1],["D   Spatial ordering","E   Local neighborhoods","F   Held-out goal prediction"],strict=True):
        ax.set_title(title,loc="left",fontweight="bold",color=NAVY)
    fig.savefig(output.with_suffix(".pdf"),metadata={"Title":"Diffusion geometry across saved checkpoints"})
    fig.savefig(output.with_suffix(".png"),dpi=180)
    plt.close(fig)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("data",type=Path)
    p.add_argument("output",type=Path)
    a=p.parse_args()
    main(a.data,a.output)
