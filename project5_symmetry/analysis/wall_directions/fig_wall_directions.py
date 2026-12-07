"""Publication figures for spectral edits, fresh transfer and forecast trajectories."""
import argparse
from pathlib import Path

from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from direction_score import BANDS
from wall_trajectories import kproj
from fig_pca_copy import INK, NULL, head

BLUE="#176384"
TEAL="#008882"
RUST="#b85b36"
GRAY="#758493"
WIDE=176/25.4
SETS=("fresh_centers","fresh_mixtures","original_fields")
DISPLAY=("Unseen single goals","New goal mixtures","Original goals")
MODES={"teacher":("Real frames",BLUE), "feedback":("Own predictions",RUST),
       "held":("Fixed frame",TEAL), "shuffle":("Row-shuffled frames",GRAY)}


def dots(ax, values, y, color, marker="o", **kw):
    jitter=np.linspace(-.087,.087,len(values))
    ax.scatter(values,y+jitter,s=10,color=color,alpha=.57,marker=marker,linewidths=0,**kw)
    ax.scatter(np.median(values),y,s=22,color=color,marker="D",
               edgecolor="white",linewidth=.45,zorder=5)


def signline(ax):
    ax.axvline(0,ls="--",lw=.6,color=NULL,zorder=0)


def finish(fig, path):
    fig.savefig(path,dpi=300)
    fig.savefig(path.with_suffix(".png"),dpi=230)
    plt.close(fig)


def directions(root, out):
    data=pd.read_csv(root/"means.csv").query("cohort=='fresh' and comparison=='main' and method=='PCA'")
    e=pd.read_csv(root/"edits.csv").query("cohort=='fresh' and set=='fresh_centers'")
    sp=pd.read_csv(root/"cross_bank_power.csv").query("pc_last!=128 or pc_first==65")
    shifted=pd.read_csv(root/"shifted_scores.csv").query("method=='PCA'")
    fig=plt.figure(figsize=(WIDE,112/25.4))
    g=fig.add_gridspec(2,3,left=.14,right=.967,bottom=.16,top=.93,hspace=.77,wspace=.78)
    palette=(TEAL,BLUE,GRAY)
    for i,(metric,title) in enumerate((("nmse","Transfer gain"),("coef","Detour-specific gain"))):
        ax=fig.add_subplot(g[0,i])
        head(ax,"ab"[i],title)
        for y,(name,col) in enumerate(zip(SETS,palette,strict=True)):
            v=data[data["set"].eq(name)].pivot(index="seed",columns="role",values=metric)
            a=v.reservoir-v.trained if i==0 else v.trained-v.reservoir
            dots(ax,a.to_numpy(),y,col)
        signline(ax)
        ax.axvline(.05,ls=":",lw=.65,color=GRAY)
        ax.set(yticks=[0,1,2],yticklabels=DISPLAY if i==0 else [],
               ylim=(2.46,-.46),xlabel=("NMSE reduction vs reservoir" if i==0 else "Change vs reservoir"))
        ax.xaxis.set_major_locator(plt.MaxNLocator(4))
        ax.tick_params(axis="y",length=0)

    ax=fig.add_subplot(g[0,2])
    head(ax,"c","Moving the same goals")
    q=shifted.pivot(index="seed",columns=["shift","role"],values="target_normalized")
    a=q.near.trained-q.near.reservoir
    z=q.far.trained-q.far.reservoir
    for x,y in zip(a,z,strict=True):
        ax.plot([0,1],[x,y],c=GRAY,lw=.65,alpha=.33)
    ax.scatter(np.zeros(len(a)),a,color=TEAL,s=12,zorder=3)
    ax.scatter(np.ones(len(z)),z,color=RUST,s=12,zorder=3)
    ax.plot([0,1],[a.median(),z.median()],lw=1.45,color=INK,marker="D",ms=3.5,zorder=5)
    ax.axhline(0,ls="--",lw=.6,color=NULL,zorder=0)
    ax.set(xlim=(-.26,1.26),xticks=[0,1],xticklabels=["Original","3 cells deeper"],
           ylabel="Target NMSE difference")
    ax.yaxis.set_major_locator(plt.MaxNLocator(4))

    ax=fig.add_subplot(g[1,0])
    head(ax,"d","Removing PC bands")
    q=e.query("edit=='remove_from_full' and sham==-1")
    for j,(lo,hi) in enumerate(BANDS):
        z=q[q.pc_first.eq(lo+1)&q.pc_last.eq(hi)].groupby(["role","seed"]).nmse.mean()
        for i,(role,col) in enumerate((("trained",BLUE),("reservoir",GRAY))):
            dots(ax,z.loc[role].to_numpy(),j+(i-.5)*.40,col)
    ax.axhspan(2.5,7.5,color="#eef3f6",zorder=-5)
    signline(ax)
    ax.set(ylim=(7.52,-.52),yticks=range(8),yticklabels=[f"{a+1}–{b}" for a,b in BANDS],
           xlabel="Change in target NMSE")
    ax.xaxis.set_major_locator(plt.MaxNLocator(4))

    ax=fig.add_subplot(g[1,1])
    head(ax,"e","Editing all omitted PCs")
    q=e.query("role=='trained' and pc_first==13 and pc_last==128")
    q=q.groupby(["seed","edit","sham"]).nmse.mean().groupby(["seed","edit"]).median().unstack("edit")
    treatments=("remove_from_full","shuffle_remove","add_to_pca")
    for y,(name,col) in enumerate(zip(treatments,(TEAL,GRAY,RUST),strict=True)):
        dots(ax,q[name].to_numpy(),y,col)
    signline(ax)
    ax.set(yticks=[0,1,2],yticklabels=["Remove","Sham","Restore"],
           ylim=(2.47,-.47),xlabel="Change in target NMSE")
    ax.xaxis.set_major_locator(plt.MaxNLocator(4))
    ax.tick_params(axis="y",length=0)

    ax=fig.add_subplot(g[1,2])
    head(ax,"f","Stable target variation")
    a=sp.pivot(index=["role","seed","pc_first","pc_last"],columns="region",values="signal")
    a["ratio"]=a.target/a.source
    for j,(lo,hi) in enumerate(BANDS):
        for i,(role,col) in enumerate((("trained",BLUE),("reservoir",GRAY))):
            z=a.loc[(role,slice(None),lo+1,hi),"ratio"].to_numpy()
            dots(ax,z,j+(i-.5)*.40,col)
    ax.axhspan(2.5,7.5,color="#eef3f6",zorder=-5)
    ax.axvline(1,ls="--",lw=.6,color=NULL,zorder=0)
    ax.set(ylim=(7.52,-.52),yticks=range(8),yticklabels=[f"{a+1}–{b}" for a,b in BANDS],
           xlabel="Target / source variance",xscale="log")
    fig.legend(handles=[Line2D([],[],ls="",marker="o",ms=4,c=c,label=l) for c,l in
               ((BLUE,"Wall-trained"),(GRAY,"Tuned reservoir"))],
               loc="lower center",bbox_to_anchor=(.50,.012),frameon=False,ncol=2,fontsize=6.4)
    finish(fig,out/"fig_wall_directions.pdf")


def path_line(ax, z, event, col, feedback=False):
    if feedback:
        q=z[event:]
        ax.plot(*q.T,ls="--",c=col,lw=1.05,alpha=.88)
        ax.scatter(*q[-1],marker="x",c=col,s=14,linewidths=.85,zorder=5)
    else:
        ax.plot(*z[:event+1].T,color=col,lw=.9,alpha=.50)
        ax.plot(*z[event:].T,color=col,lw=1.38)
        ax.scatter(*z[event],marker="s",c=col,s=16,edgecolor="white",linewidth=.45,zorder=5)
        ax.scatter(*z[-1],marker="o",c=col,s=14,edgecolor="white",linewidth=.45,zorder=5)


def trajectories(root,out):
    saved=np.load(root/"trajectories_1101.npz")
    atlas=saved["atlas"]
    _,_,basis=np.linalg.svd(atlas-atlas.mean(0),full_matrices=False)
    back=((atlas-atlas.mean(0))@basis[:2].T,kproj(atlas,atlas)[:,:2])
    fig=plt.figure(figsize=(WIDE,110/25.4))
    g=fig.add_gridspec(2,3,left=.112,right=.968,bottom=.18,top=.92,hspace=.69,wspace=.63)
    ax=fig.add_subplot(g[0,0])
    head(ax,"a","Approach and crossing")
    for x in range(3,18):
        ax.plot([x-.5,x-.5],[3.5,11.5],color="#e4ecef",lw=.35,zorder=0)
    for y in range(4,13):
        ax.plot([2.5,17.5],[y-.5,y-.5],color="#e4ecef",lw=.35,zorder=0)
    ax.plot([9.5,9.5],[3.5,7.5],lw=1.8,color=INK)
    ax.annotate("",xy=(17,9),xytext=(3,9),arrowprops=dict(arrowstyle="->",lw=1.4,color=TEAL))
    ax.annotate("",xy=(9.4,5),xytext=(3,5),arrowprops=dict(arrowstyle="->",lw=1.4,color=RUST))
    ax.scatter([9,9],[5,9],s=13,c=[RUST,TEAL],marker="s",zorder=5,edgecolors="white",linewidths=.4)
    ax.text(2.8,10.1,"Passage",fontsize=6.4,color=TEAL)
    ax.text(2.8,6.1,"Blocked",fontsize=6.4,color=RUST)
    ax.set(xlim=(2,18),ylim=(3,12.4),xticks=[],yticks=[],aspect="equal")
    for s in ax.spines.values():
        s.set_visible(False)

    event=int(saved["event"])
    for i,(method,title) in enumerate((("pca","Linear projection"),("kernel_pca","Kernel projection"))):
        ax=fig.add_subplot(g[0,i+1])
        head(ax,"bc"[i],title)
        ax.scatter(*back[i].T,c="#9ca8b2",alpha=.24,s=3.3,linewidth=0)
        coords=saved[method]
        for index,col in ((4,RUST),(8,TEAL)):
            path_line(ax,coords[0,:,index,:2],event,col)
            path_line(ax,coords[1,:,index,:2],event,col,True)
        ax.set(xlabel=("PC 1" if i==0 else "Kernel PC 1"),ylabel=("PC 2" if i==0 else "Kernel PC 2"))
        ax.xaxis.set_major_locator(plt.MaxNLocator(3))
        ax.yaxis.set_major_locator(plt.MaxNLocator(3))

    ax=fig.add_subplot(g[1,0])
    head(ax,"d","Same inputs after the event")
    zz=pd.read_csv(root/"same_pose.csv")
    y=zz.query("arm=='transparent'").groupby(["seed","t"])[["leading","tail"]].mean()
    for col,color in (("leading",BLUE),("tail",RUST)):
        q=y[col].unstack("t").iloc[:,:6]
        ax.plot(q.columns,q.T,color=color,lw=.54,alpha=.13)
        ax.plot(q.columns,q.median(),c=color,marker="o",ms=2.7,lw=1.2)
    ax.set(yscale="log",xlabel="Steps after command",ylabel="Squared state difference",
           xticks=[0,1,2,3,4,5])
    ax.legend(handles=[Line2D([],[],color=c,lw=1.2,label=l) for c,l in
                ((BLUE,"PCs 1–12"),(RUST,"PCs 13–128"))],
                fontsize=6,frameon=False,loc="upper right",handlelength=1.1,handletextpad=.4)

    for i,closed in enumerate((True,False)):
        ax=fig.add_subplot(g[1,i+1])
        head(ax,"ef"[i],"Blocked forecast" if closed else "Passage forecast")
        data=pd.read_csv(root/"forecasts.csv")
        score=data.query("arm=='transparent' and blocked==@closed").groupby(
            ["seed","mode","t"]).template_correct.mean().unstack("t")
        for mode,(lab,c) in MODES.items():
            v=score.xs(mode,level="mode")
            ax.fill_between(v.columns,v.quantile(.25),v.quantile(.75),color=c,alpha=.075,lw=0)
            ax.plot(v.columns,v.median(),c=c,lw=1.17,marker="o",ms=2.45)
        ax.set(xlim=(.75,8.25),xticks=[1,4,8],ylim=(-.045,1.05),
               yticks=[0,.5,1],xlabel="Forecast step")
        if i==0:
            ax.set_ylabel("Correct row template")
    fig.legend(handles=[Line2D([],[],c=c,lw=1.3,label=l) for _,(l,c) in MODES.items()],
               loc="lower center",bbox_to_anchor=(.56,.035),fontsize=6.1,frameon=False,ncol=4,
               columnspacing=.95,handlelength=1.18)
    finish(fig,out/"fig_wall_trajectories.pdf")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("results",type=Path); p.add_argument("trajectories",type=Path); p.add_argument("out",type=Path)
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    directions(a.results,a.out)
    trajectories(a.trajectories,a.out)
