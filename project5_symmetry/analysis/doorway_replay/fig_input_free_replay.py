"""Show forecast learning, decoder reliability and input-free state trajectories."""
import argparse
from pathlib import Path

from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from fig_pca_copy import head, INK, NULL

BLUE="#205e82"
TEAL="#008880"
RUST="#b45b36"
GRAY="#788694"
LIGHT="#e8f1f4"
ARM={1:GRAY,5:TEAL}


def fig(root,out):
    m=pd.read_csv(root/"scores/training_mse.csv")
    w=pd.read_csv(root/"scores/wake.csv")
    r=pd.concat([pd.read_csv(p) for p in sorted((root/"repair").glob("wake_*.csv"))])
    g=pd.read_csv(root/"scores/episodes.csv").query("decoder=='ground_truth' and topology=='doorway'")
    e=pd.read_csv(root/"expectation/expectations.csv").query("step>=2").groupby(
        ["topology","horizon","seed"]).projection_wall.mean()
    f=plt.figure(figsize=(176/25.4,112/25.4))
    gs=f.add_gridspec(2,3,left=.12,right=.963,bottom=.217,top=.93,hspace=.71,wspace=.78)

    ax=f.add_subplot(gs[0,0])
    head(ax,"a","Release from the cue")
    ax.add_patch(Rectangle((0,.49),6.4,.27,fc=LIGHT,ec=BLUE,lw=.65))
    ax.add_patch(Rectangle((6.4,.49),16,.27,fc="#f0f2f3",ec=NULL,lw=.65))
    for x in range(7):
        ax.plot([x+.42,x+.42],[.53,.71],lw=1.2,color=BLUE)
    ax.text(.12,.96,"Real\ninput",ha="left",va="top",color=BLUE,fontsize=6.6)
    ax.text(14.15,.96,"Zero input",ha="center",va="top",fontsize=6.6,color=INK)
    ax.plot([6.4,6.4],[.45,.80],color=RUST,lw=1.0)
    ax.text(6.4,.39,"Cut input",ha="center",va="top",color=RUST,fontsize=6.2)
    ax.set(xlim=(0,22.4),ylim=(0,1.02),xticks=[],yticks=[])
    for s in ax.spines.values():
        s.set_visible(False)

    ax=f.add_subplot(gs[0,1])
    head(ax,"b","Held-out image prediction")
    for k in (1,5):
        q=m.query("topology=='doorway' and checkpoint==600 and horizon==@k").pivot(
            index="seed",columns="step",values="mse")
        ax.fill_between(q.columns,q.quantile(.25),q.quantile(.75),color=ARM[k],alpha=.18,lw=0)
        ax.plot(q.columns,q.median(),marker="o",c=ARM[k],ms=3.0,lw=1.35)
    ax.set(xlabel="Prediction horizon",ylabel="Pixel MSE",xticks=range(1,6),ylim=(0,.16))

    ax=f.add_subplot(gs[0,2])
    head(ax,"c","Wake validation")
    for k in (1,5):
        a=w.query("topology=='doorway' and world=='doorway' and bank=='near' and horizon==@k")
        v=r.query("topology=='doorway' and world=='doorway' and horizon==@k")
        pools=(a.query("decoder=='prototype'").maze_valid,
               v.query("method=='MLP'").safe,
               v.query("method=='exact_frames'").safe)
        for j,s in enumerate(pools):
            ii=j+(.11 if k==5 else -.11)
            ax.scatter(np.linspace(ii-.06,ii+.06,len(s)),s,s=8,c=ARM[k],alpha=.39,lw=0)
            ax.scatter(ii,s.median(),s=19,c=ARM[k],marker="D",ec="white",linewidth=.45,zorder=3)
    ax.scatter(3,g.safe.mean(),s=22,c=BLUE,marker="D")
    ax.axhline(.25,color=NULL,ls="--",lw=.65)
    ax.set(ylabel="Lawful mobile fraction",ylim=(-.04,.75),xlim=(-.37,3.37),
           xticks=range(4),xticklabels=["Proto.","MLP","Image\ntruth","Pose\ntruth"])
    ax.tick_params(axis="x",length=0)

    ax=f.add_subplot(gs[1,0])
    head(ax,"d","Release trajectories")
    with np.load(root/"scores/doorway_h5_1101.npz") as r0:
        basis=r0["prototypes"]
        center=basis.mean(0)
        _,_,directions=np.linalg.svd(basis-center,full_matrices=False)
        p=directions[:2].T
        b=np.einsum("ij,jk->ik",basis-center,p)
        assert np.isfinite(b).all()
        ax.scatter(*b.T,s=2.2,alpha=.13,c=GRAY,lw=0)
        for i,c in ((4,RUST),(8,BLUE),(13,TEAL)):
            for name,ls in (("teacher","-"),("zero","--")):
                trace=np.einsum("ij,jk->ik",r0[f"{name}_native"][:,i]-center,p)
                assert np.isfinite(trace).all()
                ax.plot(*trace.T,c=c,ls=ls,lw=1.18,alpha=.88)
                ax.scatter(*trace[-1],c=c,s=12,marker="x" if name=="zero" else "o",linewidth=.68)
            ax.scatter(*trace[0],c=c,s=13,marker="s",ec="white",linewidth=.35,zorder=4)
    ax.set(xlabel="Wake-atlas PC 1",ylabel="Wake-atlas PC 2")
    ax.xaxis.set_major_locator(plt.MaxNLocator(3))
    ax.yaxis.set_major_locator(plt.MaxNLocator(3))

    ax=f.add_subplot(gs[1,1])
    head(ax,"e","Wake-state distance")
    for k in (1,5):
        d=[]
        for a in sorted((root/"scores").glob(f"doorway_h{k}_*.npz")):
            with np.load(a) as v:
                num=np.median(v["zero_distance"],axis=1)
                dem=np.median(v["teacher_distance"],axis=1)
                d.append(num/dem)
        d=np.array(d)
        t=np.arange(d.shape[1])
        ax.fill_between(t,*np.quantile(d,[.25,.75],axis=0),color=ARM[k],alpha=.16,lw=0)
        ax.plot(t,np.median(d,axis=0),c=ARM[k],lw=1.3)
    ax.axhline(1,c=NULL,ls="--",lw=.6)
    ax.set(yscale="log",xlabel="Steps after input cut",ylabel="Offline / wake squared distance",
           xticks=[0,4,8,12,16])

    ax=f.add_subplot(gs[1,2])
    head(ax,"f","Wall-specific signal")
    for j,k in enumerate((1,5)):
        a=e.xs(k,level="horizon").unstack("topology")
        v=(a.doorway-a.open).to_numpy()
        ax.scatter(np.linspace(j-.10,j+.10,len(v)),v,s=10,c=ARM[k],alpha=.56,lw=0)
        ax.scatter(j,np.median(v),s=22,c=ARM[k],marker="D",ec="white",linewidth=.45)
    ax.axhline(0,c=NULL,ls="--",lw=.6)
    ax.set(xlim=(-.35,1.35),xticks=[0,1],xticklabels=["One-step","Five-step"],
           ylabel="Doorway − open alignment")
    ax.yaxis.set_major_locator(plt.MaxNLocator(5))
    f.legend(handles=[Line2D([],[],color=ARM[k],lw=1.4,label=l) for k,l in
                       ((1,"One-step loss"),(5,"Five-step loss"))]+[
           Line2D([],[],color=INK,lw=1.15,ls="-",label="Observed continuation (d)"),
           Line2D([],[],color=INK,lw=1.15,ls="--",label="Zero-input continuation (d)")],
           loc="lower center",bbox_to_anchor=(.55,.024),ncol=2,frameon=False,fontsize=6.35,
           handlelength=1.25,columnspacing=1.3)
    out.mkdir(parents=True,exist_ok=True)
    f.savefig(out/"fig_input_free_replay.pdf")
    f.savefig(out/"fig_input_free_replay.png",dpi=230)
    plt.close(f)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path);p.add_argument("out",type=Path)
    a=p.parse_args()
    fig(a.root,a.out)
