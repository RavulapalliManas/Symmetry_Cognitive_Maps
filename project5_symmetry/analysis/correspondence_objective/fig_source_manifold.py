"""Figure for the inductive coordinate test and independent local-axis diagnostics."""
import argparse
from pathlib import Path

from matplotlib.lines import Line2D
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from fig_correspondence import COLORS, LABELS
from fig_pca_copy import INK, NULL, axis, head, save

WORLD_COLORS={"s2":"#006B91","s4":"#AE572B"}
METHODS=("PCA","diffusion","Isomap","RBF")
METHOD_NAMES=("PCA","Diffusion","Isomap","RBF kernel")


def make(root,out):
    fig,plots=plt.subplots(2,2,figsize=(9.4,6.25))
    fig.subplots_adjust(left=.12,right=.975,bottom=.16,top=.86,hspace=.67,wspace=.41)
    fig.text(.12,.972,"Source-only compression changes how a learned map transfers",
             va="top",fontsize=13,weight="bold")
    endpoints=pd.read_csv(root/"endpoints.csv")
    state=endpoints[endpoints.arm.eq("shared")].pivot(
        index=["world","seed"],columns="method",values=["shape","source"])
    for ax,letter,title,variable,xlabel in (
        (plots[0,0],"a","Transfer from source-only coordinates","shape","Change in goal-shape correlation"),
        (plots[0,1],"b","Independent source fit","source","Change in held-out source error"),
    ):
        head(ax,letter,title)
        ax.axvline(0,c=NULL,ls="--",lw=.7)
        for j,method in enumerate(METHODS):
            real=state[variable][method]-state[variable]["full"]
            for i,w in enumerate(WORLD_COLORS):
                vals=real.loc[w].to_numpy()
                y=j+(.14 if i else -.14)
                ax.scatter(vals,y+np.linspace(-.07,.07,len(vals)),c=WORLD_COLORS[w],s=14,alpha=.72)
                ax.scatter(np.median(vals),y,c=INK,s=32,marker="|",lw=1)
        ax.set_yticks(range(4),METHOD_NAMES)
        ax.set_xlabel(xlabel)
        ax.invert_yaxis()
        if variable=="shape":
            ax.axvline(-.025,c=NULL,lw=.6,ls=":")
            ax.set_xlim(-.25,.045)
        else:
            ax.set_xlim(-.021,.070)
    a=pd.read_csv(root/"local_geometry.csv")
    b=a[a.world.eq("s4") & a.arm.isin(["shared","reflected"])]
    for ax,letter,title,k,yl in (
        (plots[1,0],"c","Local directions depend on correspondence","cosine","Signed cosine"),
        (plots[1,1],"d","Local lengths stay related","length_corr","Length correlation"),
    ):
        head(ax,letter,title)
        axis(ax)
        for arm in ("shared","reflected"):
            for coord,ls,marker in (("x","-","o"),("y",(0,(2,2)),"^")):
                z=b[b.arm.eq(arm)&b.axis.eq(coord)].pivot(index="seed",columns="phase",values=k)
                shift=-.045 if arm=="shared" else .045
                x=np.arange(3)+shift
                ax.plot(x,z.T,color=COLORS[arm],alpha=.13,lw=.65,ls=ls)
                ax.plot(x,z.median(axis=0),color=COLORS[arm],lw=1.6,ls=ls,marker=marker,ms=4)
        ax.set_xticks(range(3),["90°","180°","270°"])
        ax.set_xlabel("Target copy")
        ax.set_ylabel(yl)
        ax.set_xlim(-.21,2.21)
        ax.set_ylim(.35,.89)
    fig.legend(handles=[Line2D([0],[0],c=WORLD_COLORS[w],marker="o",ls="",label=l) for w,l in
                        (("s2","Half-turn"),("s4","Quarter-turn"))],
               loc="lower left",bbox_to_anchor=(.11,.015),ncol=2,fontsize=7.5)
    fig.legend(handles=[Line2D([0],[0],c=COLORS[w],lw=1.6,label=LABELS[w]) for w in ("shared","reflected")]
               + [Line2D([0],[0],c=INK,ls=ls,marker=m,ms=4,label=l) for ls,m,l in
                  (("-","o","Horizontal"),("--","^","Vertical"))],loc="lower right",
               bbox_to_anchor=(.98,.015),ncol=2,fontsize=7.5)
    save(fig,out,"fig_source_manifold")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    make(a.root,a.out)
