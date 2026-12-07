"""Vector figures for native transfer and validated nonlinear geometry."""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

from checkpoint_diffusion import diffusion
from correspondence_score import isomap
from correspondence_train import target_tables
from fig_pca_copy import INK, NULL, axis, head, save
from pca_copy import pc_scores

ARMS=("sensory","reflected","reservoir","shared")
LABELS={"sensory":"Sensory","reflected":"Reflected","reservoir":"Reservoir","shared":"Shared"}
COLORS={"sensory":"#576273","reflected":"#AE572B","reservoir":"#8A73A8","shared":"#007C74"}
WORLD={"s4":"Quarter-turn","s2":"Half-turn"}
DISPLAY={"full":"Full states","PCA":"PCA","diffusion12":"Diffusion","Isomap":"Isomap",
         "baseline":"Baseline"}


def cases(root):
    return pd.concat([pd.read_csv(f) for f in sorted(root.glob("*_*_*_transfer.csv"))])


def dots(ax, df, value, width=.15):
    for j,arm in enumerate(ARMS):
        z=df.xs(arm,level="arm")[value].to_numpy()
        ax.scatter(j+np.linspace(-width,width,len(z)),z,s=16,c=COLORS[arm],alpha=.65,zorder=3)
        ax.hlines(np.median(z),j-.21,j+.21,color=INK,lw=1.4,zorder=4)
    ax.set_xticks(range(len(ARMS)),[LABELS[a] for a in ARMS],rotation=20,ha="right")
    ax.set_xlim(-.41,3.41)


def endpoint_figure(root,out,t):
    chosen=t[t["eval"] & t.phase.mod(2).eq(1) & t.eligible]
    means=chosen.groupby(["world","arm","seed","step"])[["source","target","shape"]].mean()
    raw=t[t["eval"] & t.phase.mod(2).eq(1)]
    fig=plt.figure(figsize=(10,6.8))
    g=fig.add_gridspec(2,3,left=.085,right=.976,bottom=.16,top=.865,wspace=.62,hspace=.67)
    fig.text(.085,.974,"Training the correspondence makes a goal reusable in an unlabelled copy",
             fontsize=14,weight="bold",va="top")
    sub=g[0,0].subgridspec(1,2,wspace=.09)
    for i,arm in enumerate(("shared","reflected")):
        ax=fig.add_subplot(sub[0,i])
        if i==0:
            head(ax,"a","Future features",y=1.14)
        v=target_tables("s4")[arm][:,0].reshape(18,18).T
        ax.imshow(v,origin="lower",cmap="RdBu_r",vmin=-1.42,vmax=1.42)
        ax.axvline(8.5,c="white",lw=.7)
        ax.axhline(8.5,c="white",lw=.7)
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.set_xlabel(LABELS[arm],color=COLORS[arm],labelpad=7)
        if i==0:
            ax.text(.04,.05,"Source",transform=ax.transAxes,color="white",fontsize=6.8,
                    bbox=dict(fc=INK,alpha=.70,ec="none",pad=1.5))
    plot=fig.add_subplot(g[0,1])
    head(plot,"b","Held-out source fit")
    axis(plot)
    df=means.xs(("s4",1000),level=("world","step"))
    dots(plot,df,"source")
    plot.set_ylim(0,max(.74,df.source.max()+.05))
    plot.set_ylabel("Normalized error")
    plot=fig.add_subplot(g[0,2])
    head(plot,"c","Transfer error")
    axis(plot)
    dots(plot,df,"target")
    plot.axhline(1,color=NULL,ls="--",lw=.8)
    plot.set_ylim(0, max(1.06,df.target.max()+.04))
    plot.set_ylabel("Normalized error")
    plot=fig.add_subplot(g[1,0])
    head(plot,"d","Goal shape during training")
    axis(plot)
    curve=raw[raw.world.eq("s4")].groupby(["arm","seed","step"])["shape"].mean()
    for arm in ARMS:
        z=curve.loc[arm].unstack("step")
        if arm=="reservoir":
            plot.axhline(z[1000].median(),color=COLORS[arm],ls="--",lw=1.6)
        else:
            plot.plot([0,250,1000],z.T,color=COLORS[arm],alpha=.2,lw=.65)
            plot.plot([0,250,1000],z.median(axis=0),color=COLORS[arm],marker="o",ms=4,lw=2)
    plot.set_xticks([0,250,1000])
    plot.set_xlabel("Training updates")
    plot.set_ylabel("Pearson correlation")
    plot.set_ylim(-.06,1.02)
    plot=fig.add_subplot(g[1,1])
    head(plot,"e","Specificity to rotated copies")
    axis(plot)
    all_eval=t[t["eval"]&t.step.eq(1000)&t.world.eq("s4")]
    z=all_eval.groupby(["arm","seed","phase"])["shape"].mean()
    for i,arm in enumerate(("shared","reflected")):
        k=z.loc[arm].unstack("phase")
        x=np.arange(3)+(.04 if i else -.04)
        plot.plot(x,k.T,color=COLORS[arm],alpha=.28,lw=.75)
        plot.plot(x,k.median(axis=0),color=COLORS[arm],marker="o",ms=4,lw=2)
    plot.set_xticks(range(3),["90°","180°","270°"])
    plot.set_xlabel("Target copy")
    plot.set_xlim(-.23,2.23)
    plot.set_ylim(0,1.02)
    plot.set_ylabel("Pearson correlation")
    plot=fig.add_subplot(g[1,2])
    head(plot,"f","Cost to view prediction")
    axis(plot)
    tr=pd.read_csv(root/"training.csv")
    t=tr[tr.world.eq("s4") & tr.step.ge(250)].groupby(["arm","seed","step"]).view_diagnostic.mean()
    for arm in ("sensory","reflected","shared"):
        z=t.loc[arm].unstack("step")
        plot.plot(z.columns,z.T,color=COLORS[arm],alpha=.25,lw=.75)
        plot.plot(z.columns,z.median(axis=0),color=COLORS[arm],marker="o",ms=4,lw=2)
    plot.set_xlim(230,1020)
    plot.set_ylim(.010,.027)
    plot.set_xticks([250,1000])
    plot.set_xlabel("Training updates")
    plot.set_ylabel("Held-out view MSE")
    fig.legend(handles=[Line2D([0],[0],c=COLORS[a],marker="o",ms=4,label=LABELS[a])
                        for a in ARMS],loc="lower left",bbox_to_anchor=(.074,.012),ncol=4)
    save(fig,out,"fig_objective_transfer")


def geometry_figure(root,out):
    fig=plt.figure(figsize=(10,7.0))
    grid=fig.add_gridspec(2,4,width_ratios=(.81,.81,.81,1.62),left=.075,right=.979,
                         top=.86,bottom=.15,wspace=.63,hspace=.59)
    fig.text(.075,.973,"The prediction objective reorganizes cross-copy geometry",
             fontsize=14,weight="bold",va="top")
    design=np.load(root/"s4_design.npz")
    ids, xy = design["ids"], design["xy"]
    shade=xy[:,0]
    actual=[]
    for i,arm in enumerate(("shared","reflected")):
        f=np.load(root/f"s4_961_1000_{arm}.npz")["arrays"][0]
        embedding={"PCA":pc_scores(f)[0],"diffusion12":diffusion(f,12)[0],"Isomap":isomap(f)[0]}
        for j,(name,xy_embed) in enumerate(embedding.items()):
            ax=fig.add_subplot(grid[i,j])
            if i==0:
                head(ax,"abc"[j],DISPLAY[name])
            if i==1 and j==0:
                ax.set_ylabel("Reflected target",color=COLORS[arm],fontsize=9)
            if i==0 and j==0:
                ax.set_ylabel("Shared target",color=COLORS[arm],fontsize=9)
            if xy_embed is not None:
                for phase,m in ((0,"o"),(1,"^")):
                    z=xy_embed[ids[:,phase],:2]
                    actual.append(ax.scatter(z[:,0],z[:,1],c=shade,marker=m,s=14,alpha=.68,
                                             cmap="viridis",vmin=1,vmax=9,lw=.1,edgecolor=INK))
            else:
                ax.text(.5,.5,"Graph disconnected",transform=ax.transAxes,va="center",
                        ha="center",color=NULL,wrap=True)
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_color("#D5DEE8")
                sp.set_visible(True)
    cax=fig.add_axes([.08,.076,.25,.014])
    cb=fig.colorbar(actual[0],cax=cax,orientation="horizontal",ticks=(1,5,9))
    cb.set_label("Canonical x-position",fontsize=7,labelpad=1)
    cb.ax.tick_params(labelsize=7,length=2)
    fig.legend(handles=[Line2D([0],[0],c=INK,marker=m,ms=4,ls="",label=l) for m,l in
                        (("o","Source"),("^","Quarter-turn copy"))],loc="lower center",
               bbox_to_anchor=(.485,.047),ncol=1)
    ax=fig.add_subplot(grid[0,3])
    head(ax,"d","Rank of the true twin")
    data=pd.read_csv(root/"geometry.csv")
    val=data[data.world.eq("s4")&data.phase.mod(2).eq(1)&data.defined]
    val=val.groupby(["method","arm","seed"]).true_twin_rank.mean()
    methods=("full","PCA","diffusion12","Isomap")
    for i,method in enumerate(methods):
        for j,arm in enumerate(("shared","reflected")):
            z=val.loc[(method,arm)]
            y=i+(-.14 if j==0 else .14)
            ax.scatter(z,y+np.linspace(-.09,.09,len(z)),c=COLORS[arm],s=11,alpha=.7)
            ax.scatter(np.median(z),y,c=INK,s=31,marker="|",lw=1.2)
    ax.set_yticks(range(4),[DISPLAY[n] for n in methods])
    ax.set_xlim(-.016,.43)
    ax.invert_yaxis()
    ax.set_xlabel("Fraction of target cells closer")
    ax=fig.add_subplot(grid[1,3])
    head(ax,"e","Held-out shape prediction")
    p=pd.read_csv(root/"geom_predictions.csv")
    p["square"]=(p.truth-p.prediction)**2
    v=p[p.world.eq("s4")].groupby(["method","seed"]).square.mean().pow(.5).unstack("method")
    for i,method in enumerate(methods):
        z=v.baseline-v[method]
        ax.scatter(z,i+np.linspace(-.12,.12,len(z)),c="#2A668B",s=12,alpha=.72)
        ax.scatter(np.median(z),i,c=INK,s=33,marker="|",lw=1.2)
    ax.axvline(0,c=NULL,ls="--",lw=.7)
    ax.set_yticks(range(4),[DISPLAY[n] for n in methods])
    ax.invert_yaxis()
    ax.set_xlabel("Reduction in RMSE")
    fig.legend(handles=[Line2D([0],[0],c=COLORS[a],ls="",marker="o",ms=4,label=LABELS[a])
                        for a in ("shared","reflected")],loc="lower right",
               bbox_to_anchor=(.969,.028),ncol=2)
    save(fig,out,"fig_objective_geometry")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    a.out.mkdir(exist_ok=True)
    d=cases(a.root)
    endpoint_figure(a.root,a.out,d)
    geometry_figure(a.root,a.out)
