"""Plot the two novel-goal transfer assays from the Section 146 data tables."""
import argparse
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

BLUE, PURPLE, ORANGE, GRAY = "#116787", "#725793", "#ac4c20", "#73848d"
FAMILIES = ("shared", "copy_specific")
LABELS = ("Shared", "Copy-specific")


def checkpoint_panel(ax, path):
    rows=pd.read_csv(path/"trained.csv")
    rows=rows[(rows.world.isin(["s2","s4"]))&(rows.goal>=20)&(rows.model=="trained")]
    averages=rows.groupby(["world","seed","step","family"],as_index=False).nmse.mean()
    for family,col,label in zip(FAMILIES,[BLUE,ORANGE],LABELS,strict=True):
        sel=averages[averages.family==family]
        for (w,seed),sample in sel.groupby(["world","seed"]):
            ax.plot(sample.step/1000,sample.nmse,color=col,alpha=.19,lw=.7)
        m=sel.groupby("step").nmse.median()
        ax.plot(m.index/1000,m,color=col,label=label,lw=1.65,marker="o",ms=2.8)
    ax.set(xlabel="Training updates (thousands)",ylabel="Held-out normalized MSE")
    ax.legend(frameon=False,loc="upper right")
    ax.set_title("A    Learning the novel goals",loc="left",fontweight="bold")


def prediction_panel(ax,path):
    rows=pd.read_csv(path/"within_lineage.csv")
    rows=rows[rows.world.isin(["s2","s4"])]
    for n,(fam,col) in enumerate(zip(FAMILIES,[BLUE,ORANGE],strict=True)):
        part=rows[rows.family==fam].sort_values(["world","seed"])
        for j,r in enumerate(part.itertuples()):
            offset=(j-3.5)*.015
            ax.plot([n-.12+offset,n+.12+offset],[r.rho,r.sham_rho],color="#d3dce0",lw=.65,zorder=0)
            ax.scatter(n-.12+offset,r.rho,color=col,s=17)
            ax.scatter(n+.12+offset,r.sham_rho,color=col,facecolors="white",s=17,linewidths=.9)
    ax.axhline(0,color=GRAY,lw=.65)
    ax.set_xticks([0,1],LABELS)
    ax.set_ylabel("Within-network rank correlation")
    ax.legend(handles=[
        Line2D([],[],marker="o",linestyle="",color=GRAY,label="Measured geometry",markersize=4),
        Line2D([],[],marker="o",linestyle="",color=GRAY,markerfacecolor="white",label="Shuffled geometry",markersize=4),
    ],frameon=False,loc="upper center")
    ax.set_title("B    Alignment as a predictor",loc="left",fontweight="bold")


def copy_panels(left,right,path):
    rows=pd.read_csv(path/"cross_copy.csv")
    x=rows.groupby(["world","model","seed","step"],as_index=False).mean(numeric_only=True)
    for label,part,col,marker in [
        ("Early network",x[(x.model=="trained")&(x.step==5000)],GRAY,"s"),
        ("Late network",x[(x.model=="trained")&(x.step==80000)],BLUE,"o"),
        ("Tuned reservoir",x[x.model!="trained"],PURPLE,"^"),
    ]:
        left.scatter(part.source,part.target,s=24,color=col,marker=marker,alpha=.78,label=label)
    left.axhline(1,color=GRAY,lw=.7,ls="--")
    left.axvline(.5,color=GRAY,lw=.7,ls=":")
    left.set(xscale="log",yscale="log",xlabel="Source-copy error",ylabel="Other-copy error",
             ylim=(.86,24),xlim=(.245,5.1))
    left.set_xticks([.3,.5,1,2,4],["0.3","0.5","1","2","4"])
    left.text(.252,1.06,"Zero-output error",fontsize=6.8,color=GRAY)
    left.legend(frameon=False,loc="upper left",handletextpad=.18)
    left.set_title("C    Transfer into an unlabelled copy",loc="left",fontweight="bold")
    selected=x[x.source<.5]
    assert len(selected)==3 and all(selected.world=="s2")
    for i,r in enumerate(selected.itertuples()):
        delta=(r.target_edited-r.target,r.novel_copy_zero_edited-r.novel_copy_zero)
        pos=np.array([0,1])+(i-1)*.056
        right.plot(pos,delta,color="#ccd5d9",lw=.75)
        right.scatter(pos,delta,color=[BLUE,ORANGE],s=25,zorder=3)
    right.axhline(0,color=GRAY,lw=.7)
    right.set_xticks([0,1],["Shared goal", "Zero in other copy"])
    right.set(ylabel="Error change after geometry edit",xlim=(-.3,1.3))
    right.set_title("D    A decoder-preserving edit",loc="left",fontweight="bold")


def main(path,save):
    plt.rcParams.update({"font.size":8,"axes.labelsize":8,"axes.titlesize":9,"legend.fontsize":7,
                         "axes.spines.right":False,"axes.spines.top":False,"pdf.fonttype":42})
    fig,axes=plt.subplots(2,2,figsize=(7.02,4.85),layout="constrained")
    checkpoint_panel(axes[0,0],path)
    prediction_panel(axes[0,1],path)
    copy_panels(*axes[1],path)
    fig.savefig(save,metadata={"Title":"Goal learning, held-out prediction and a geometry intervention"})
    plt.close(fig)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("results",type=Path)
    p.add_argument("output",type=Path)
    a=p.parse_args()
    main(a.results,a.output)
