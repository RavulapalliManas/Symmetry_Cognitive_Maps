"""Draw chart projections and expose each pose, path condition and seed in an offline viewer."""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from atlas_metrics import lattice

COLORS=["#2364a0","#d66a30","#14866b"]
LABELS=["Room A history","Room B history","No room cue"]


def reduction(chart):
    c=chart-chart.mean((0,1))
    x=c.reshape(-1,c.shape[-1])
    u,s,_=np.linalg.svd(x,full_matrices=False)
    out=(u[:,:3]*s[:3]).reshape(*c.shape[:2],3)
    return out,100*np.square(s[:3]).sum()/np.square(s).sum()


def draw_panel(ax,chart,xyz,title):
    pc,pct=reduction(chart)
    edges,_=lattice(xyz)
    for k,z in enumerate(pc):
        for i,j in zip(*np.where(np.triu(edges))):
            ax.plot(*z[[i,j]].T,lw=.75,color=COLORS[k],alpha=.77)
        ax.scatter(*z.T,s=9,color=COLORS[k],depthshade=False)
    r=np.ptp(pc,axis=(0,1)).max()/2
    mid=(pc.max((0,1))+pc.min((0,1)))/2
    for f,o in zip([ax.set_xlim,ax.set_ylim,ax.set_zlim],mid):
        f(o-r,o+r)
    ax.set_box_aspect((1,1,1),zoom=1.25)
    ax.view_init(elev=20,azim=-63)
    ax.set_axis_off()
    ax.set_title(title,fontsize=12,loc="left",fontweight="bold",pad=0)
    ax.text2D(.02,.0,f"Seed 22 · heading 0 · PC1–3 cover {pct:.0f}%",transform=ax.transAxes,fontsize=9,color="#545b61")


def plot(args,xyz):
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":9,"axes.spines.top":False,"axes.spines.right":False})
    fig=plt.figure(figsize=(12,7.5),layout="constrained")
    gs=fig.add_gridspec(2,3,height_ratios=[1.1,1])
    ix=xyz[:,2]==0
    for j,(loss,n,title) in enumerate([(0,3,"Prediction only"),(1,2,"Prediction and room report"),(1,3,"Adding the cue-naive history")]):
        c=np.load(args.move/f"m7_h500_w{loss}_s22.npz")["charts"][-1].mean(2)[:n,ix]
        draw_panel(fig.add_subplot(gs[0,j],projection="3d"),c,xyz[ix],title)
    ax=fig.add_subplot(gs[1,0]); d=pd.read_csv(args.data/"pose_atlas_decay.csv")
    for weight,color,label in [(0,"#535e72","Prediction only"),(1,"#9b4236","With room report")]:
        dd=d[(d.width==500)&(d.room_loss==weight)]
        for _,grp in dd.groupby("seed"):
            ax.plot(grp.time,grp.cue_fraction,color=color,alpha=.34,lw=.8)
        line=dd.groupby("time").cue_fraction.mean()
        ax.plot(line.index,line.values,label=label,color=color,lw=2)
    ax.set(yscale="log",xlim=(0,52),ylim=(1e-6,2.4),xlabel="Steps since last distinguishing view",ylabel="Room distance / distance at cue")
    ax.set_title("How the two histories converge",loc="left",fontweight="bold")
    ax.axvline(20,ls=":",color=".6");ax.text(20.7,.013,"all poses sampled",fontsize=8,color=".35")
    ax.legend(frameon=False,loc="lower left",fontsize=8)
    ax=fig.add_subplot(gs[1,1])
    for source,pattern,col,label in [(args.move,"*w1*.npz","#15896f","Original archive"),
                                     (args.replication,"*.npz","#8272ac","Second archive")]:
        if source is None:
            continue
        for ix,file in enumerate(sorted(source.glob(pattern))):
            a,b,n=np.load(file)["charts"][-1].astype(float)
            u,v=b-a,n-a
            width=np.linalg.norm(u,axis=-1)
            horizontal=(u*v).sum(-1)/width**2
            height=np.linalg.norm(v-horizontal[...,None]*u,axis=-1)/width
            ax.scatter(horizontal.ravel(),height.ravel(),s=5,lw=0,alpha=.18,
                       color=col,label=label if ix==0 else None)
    ax.plot([0,1],[0,0],lw=1,color="#66727a")
    ax.scatter([0,1],[0,0],c=COLORS[:2],s=20,zorder=4)
    ax.set(xlabel="Projection along A–B  (A = 0, B = 1)",ylabel="Perpendicular distance / A–B distance")
    ax.set_title("Where does the cue-naive state lie?",loc="left",fontweight="bold")
    ax.legend(frameon=False,loc="lower center",fontsize=8)
    ax=fig.add_subplot(gs[1,2]); d=pd.read_csv(args.data/"pose_atlas_transfer.csv")
    for _,row in d.iterrows():
        ax.plot([0,1,2],100*row[["chord","random","transfer"]].values.astype(float),
                color="#63798c",alpha=.6,lw=1.1,marker="o",ms=4)
    ax.set(xticks=[0,1,2],xticklabels=["A–B mixture","Random edit","Learned offset"],
           xlim=(-.2,2.2),ylim=(-4,105),ylabel="Poses reaching cue-naive activity (%)")
    ax.set_title("Same initial report, different futures",loc="left",fontweight="bold")
    fig.suptitle("Spatial population maps after matched movement",fontsize=19,fontweight="bold",x=.02,ha="left")
    fig.legend(handles=[Line2D([],[],color=c,marker="o",label=l) for l,c in zip(LABELS,COLORS)],loc="outside lower center",ncol=3,frameon=False)
    fig.savefig(args.out/"pose_atlas.png",dpi=175)
    plt.close(fig)


def viewer(args,xyz):
    records={}
    for loss in (0,1):
        for seed in range(20,25):
            c=np.load(args.move/f"m7_h500_w{loss}_s{seed}.npz")["charts"].mean(3)
            for k in (0,1,2):
                for h in range(4):
                    raw=c[k][:,xyz[:,2]==h]
                    for mode,chart in enumerate((raw,raw-raw.mean(1,keepdims=True))):
                        z,p=reduction(chart)
                        records[f"{loss}/{seed}/{k}/{h}/{mode}"]=[np.round(z.astype(float),4).tolist(),round(float(p),1)]
    xy=xyz[xyz[:,2]==0]
    edges=np.array(np.where(np.triu(lattice(xy)[0]))).T.tolist()
    template=Path(__file__).with_name("atlas_view.html").read_text()
    html=template.replace("/*DATA*/",json.dumps(records,separators=(",",":"))).replace("/*EDGES*/",json.dumps(edges)).replace("/*POSES*/",json.dumps(xy[:,:2].tolist()))
    (args.out/"pose_atlas.html").write_text(html)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("atlas","move","data","out"):
        p.add_argument(k,type=Path)
    p.add_argument("--replication",type=Path)
    args=p.parse_args()
    xyz=np.load(args.atlas/"paths.npz")["xyz"]
    plot(args,xyz)
    viewer(args,xyz)
