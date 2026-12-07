"""Publication figures for sensory-only goal reuse and rotation-mode accounting."""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

from fig_pca_copy import INK, NULL, head
from sensory_train import sensors
from summarize_sensory import CONTRASTS

BLUE="#006C8E"
GOLD="#BA6939"
TEAL="#117964"
VIOLET="#7C68A2"
GREY="#62748B"
COLORS={"aligned":TEAL,"conflict":GOLD}
WORLD={"s4":"Quarter-turn","s2":"Half-turn"}
REG={"s4":BLUE,"s2":VIOLET}


def load_endpoints(root):
    return pd.read_csv(root/"endpoints.csv")


def cues(ax,mode):
    x=sensors("s4")[mode]
    mask=x.sum(1)>0
    code=np.where(mask,x.argmax(1)+1,0).reshape(18,18).T
    c=ListedColormap(["#edf1f3",BLUE,GOLD,TEAL,VIOLET])
    ax.imshow(code,origin="lower",cmap=c,vmin=0,vmax=4,interpolation="nearest")
    ax.axvline(8.5, color="white",lw=1)
    ax.axhline(8.5, color="white",lw=1)
    ax.set_xlabel(mode.title(),color=COLORS[mode],labelpad=3)
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


def transfer(root,out):
    d=load_endpoints(root)
    end=d[d.step.eq(1000)&d.odd]
    g=pd.read_csv(root/"s4_geometry.csv")
    s4=g[g.step.eq(1000)&g.phase.mod(2).eq(1)&g.method.eq("native")]
    fig=plt.figure(figsize=(9.2,6.1))
    grid=fig.add_gridspec(2,3,left=.09,right=.975,bottom=.11,top=.91,wspace=.54,hspace=.69)
    sub=grid[0,0].subgridspec(1,2,wspace=.10)
    for i,mode in enumerate(("aligned","conflict")):
        ax=fig.add_subplot(sub[0,i])
        cues(ax,mode)
        if i==0:
            head(ax,"a","Odor identity",y=1.15)
    ax=fig.add_subplot(grid[0,1])
    head(ax,"b","Visual-only transfer")
    models=("init_visual","reservoir_visual","visual_now","visual_next")
    labels=("Initial","Reservoir","Reconstruct","Predict")
    for i,(arm,label) in enumerate(zip(models,labels,strict=True)):
        for j,w in enumerate(("s4","s2")):
            t=end[end.world.eq(w)&end.arm.eq(arm)]["shape"].to_numpy()
            x=i+(-.11 if j==0 else .11)
            ax.scatter(x+np.linspace(-.06,.06,len(t)),t,c=REG[w],alpha=.67,s=11)
            ax.hlines(np.median(t),x-.09,x+.09,color=INK,lw=1.15)
    ax.set_xticks(range(4),labels,rotation=22,ha="right")
    ax.set_ylabel("Goal shape (Pearson r)")
    ax.set_ylim(.18,1.05)
    ax=fig.add_subplot(grid[0,2])
    head(ax,"c","Independent source match")
    summary=end[end.world.eq("s4")].pivot(index="seed",columns="arm",values="source")
    for i,(arm,tag) in enumerate((("aligned_view","Aligned view"),("conflict_view","Conflict view"),
                                  ("aligned_joint","Aligned joint"),("conflict_joint","Conflict joint"))):
        z=summary[arm]-summary.visual_next
        ax.scatter(z,i+np.linspace(-.10,.10,len(z)),color=COLORS[arm.split("_")[0]],s=12,alpha=.74)
        ax.scatter(np.median(z),i,color=INK,s=40,marker="|")
    ax.set_yticks(range(4),["Aligned view","Conflict view","Aligned joint","Conflict joint"])
    ax.set_xlabel("Source error difference")
    ax.axvline(0,ls="--",color=NULL,lw=.65)
    ax.set_xlim(-.062,.062)
    ax.invert_yaxis()

    ax=fig.add_subplot(grid[1,0])
    head(ax,"d","Forecast loss changes reuse")
    v=end.pivot(index=["world","seed"],columns="arm",values="shape")
    for j,w in enumerate(("s4","s2")):
        z=v.loc[w]
        q=np.c_[z.aligned_view-z.conflict_view,z.aligned_joint-z.conflict_joint]
        x=np.arange(2)+(-.05 if j==0 else .05)
        ax.plot(x,q.T,color=REG[w],alpha=.22,lw=.75)
        ax.plot(x,np.median(q,0),color=REG[w],marker="o",ms=4,lw=1.6)
    ax.set_xticks(range(2),["Vision","Vision + odor"])
    ax.set_ylabel("Aligned minus conflict shape")
    ax.set_ylim(-.025,.49)

    ax=fig.add_subplot(grid[1,1])
    head(ax,"e","Copy specificity")
    tables=[]
    for j,(subset,lab) in enumerate(((False,"Even"),(True,"Odd"))):
        m=d[d.world.eq("s4") & d.step.eq(1000) & d.odd.eq(subset)]
        z=m.pivot(index="seed",columns="arm",values="shape")
        tables.append(z.aligned_joint-z.conflict_joint)
    for j,t in enumerate(tables):
        ax.scatter(j+np.linspace(-.12,.12,len(t)),t,c=TEAL,alpha=.7,s=13)
        ax.hlines(np.median(t),j-.18,j+.18,color=INK,lw=1.2)
    ax.axhline(0,ls="--",color=NULL,lw=.6)
    ax.set_xticks(range(2),["Even copy","Odd copies"])
    ax.set_ylabel("Aligned minus conflict shape")
    ax.set_xlim(-.4,1.4)
    ax.set_ylim(-.065,.49)

    ax=fig.add_subplot(grid[1,2])
    head(ax,"f","Where twins separate")
    by=s4.groupby(["arm","seed"])[["rank_background","rank_plume"]].mean()
    for j,arm in enumerate(("aligned_joint","conflict_joint")):
        q=by.loc[arm].to_numpy()
        x=np.arange(2)+(-.05 if j==0 else .05)
        ax.plot(x,q.T,color=COLORS[arm.split("_")[0]],alpha=.22,lw=.75)
        ax.plot(x,np.median(q,0),color=COLORS[arm.split("_")[0]],marker="o",ms=4,lw=1.65)
    ax.set_xticks(range(2),["Background","Plume"])
    ax.set_ylabel("Fraction nearer than true twin")
    ax.set_ylim(-.035,.69)
    fig.legend(handles=[Line2D([0],[0],color=REG[w],marker="o",ms=3,label=WORLD[w]) for w in REG] +
               [Line2D([0],[0],color=COLORS[w],marker="o",ms=3,label=w.title()) for w in COLORS],
               loc="lower left",bbox_to_anchor=(.083,.004),ncol=4,fontsize=7,frameon=False)
    fig.savefig(out/"fig_sensory_transfer.pdf")
    fig.savefig(out/"fig_sensory_transfer.png",dpi=210)
    plt.close(fig)


def physics(root,out):
    d=pd.read_csv(root/"rotation_modes.csv")
    fig,ax=plt.subplots(2,2,figsize=(8.6,5.8))
    fig.subplots_adjust(left=.12,right=.97,bottom=.15,top=.90,wspace=.44,hspace=.59)

    p=ax[0,0]
    head(p,"a","Target spectrum")
    t=d[d.world.eq("s4") & d.step.eq(1000)]
    for lx,(arm,metric,label,col) in enumerate((
        ("aligned_joint","visual_target","View",BLUE),
        ("aligned_joint","odor_target","Aligned odor",TEAL),
        ("conflict_joint","odor_target","Conflict odor",GOLD))):
        z=t[t.arm.eq(arm)].groupby("k")[metric].median()
        z=z/z.sum()
        p.bar(np.arange(4)+(.24*(lx-1)),z,width=.22,color=col,label=label)
    p.set_xticks(range(4))
    p.set_xlabel("Rotation mode k")
    p.set_ylabel("Target power fraction")
    p.legend(loc="upper right",fontsize=6,frameon=False)

    p=ax[0,1]
    head(p,"b","Alternating odor forecast")
    for i,w in enumerate(("s4","s2")):
        z=d[d.world.eq(w)&d.arm.eq("conflict_joint")&d.parity].groupby(
            ["seed","step"]).odor_delta_r2.mean().unstack()
        p.plot(z.columns,z.T,color=REG[w],alpha=.20,lw=.8)
        p.plot(z.columns,z.median(),color=REG[w],lw=1.65,marker="o",ms=4)
    p.axhline(0,c=NULL,lw=.65,ls="--")
    p.set_xticks([0,250,1000])
    p.set_xlabel("Training updates")
    p.set_ylabel("Variance explained")

    arms=("aligned_view","aligned_joint","conflict_view","conflict_joint")
    a=d[d.world.eq("s4")&d.parity]
    for w,i,metric,label,title in (
        ("c",(1,0),"latent_mode_variance","Fraction of centered state variance","Alternating state power"),
        ("d",(1,1),"odor_rowspace_fraction","Fraction of alternating state power","Power seen by odor readout"),
    ):
        p=ax[i]
        head(p,w,title)
        tab=a.groupby(["arm","step","seed"])[metric].mean()
        for name in arms:
            col=COLORS[name.split("_")[0]]
            st="-" if name.endswith("_joint") else "--"
            z=tab.loc[name].unstack("step")
            p.plot(z.columns,z.T,color=col,alpha=.16,lw=.65,ls=st)
            p.plot(z.columns,z.median(),color=col,lw=1.6,ls=st,marker="o",ms=3)
        p.set_ylim(bottom=0)
        p.set_xticks([0,250,1000])
        p.set_xlabel("Training updates")
        p.set_ylabel(label)
    marks=[Line2D([0],[0],color=REG[w],ls="",marker="o",ms=4,label=WORLD[w]) for w in REG]
    marks.extend(Line2D([0],[0],color=COLORS[w],lw=1.8,label=w.title()) for w in COLORS)
    marks.extend(Line2D([0],[0],color=INK,ls=ls,label=t) for ls,t in (("-","Joint loss"),("--","Vision loss")))
    fig.legend(handles=marks,ncol=3,loc="lower center",bbox_to_anchor=(.50,.006),fontsize=7,frameon=False)
    fig.savefig(out/"fig_rotation_modes.pdf")
    fig.savefig(out/"fig_rotation_modes.png",dpi=210)
    plt.close(fig)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("scoring",type=Path)
    p.add_argument("physics",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--transfer-only",action="store_true")
    a=p.parse_args()
    transfer(a.scoring,a.out)
    if not a.transfer_only:
        physics(a.physics,a.out)
