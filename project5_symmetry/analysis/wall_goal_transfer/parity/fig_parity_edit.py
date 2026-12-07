"""Plot the archived parity intervention with paired model seeds."""
import argparse
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Circle
import numpy as np
import pandas as pd

INK = "#17283b"
GRAY = "#64748b"
BLUE = "#2c6091"
TEAL = "#007a76"
RED = "#b65129"
PALETTE = (TEAL, BLUE, GRAY, RED)
LABELS = ("Full", "Odor-null", "Sham", "Reverse")


def heading(ax, letter, title):
    ax.text(-.06, 1.04, letter, fontsize=8, fontweight="bold", transform=ax.transAxes)
    ax.text(.09, 1.04, title, fontsize=7, fontweight="bold", transform=ax.transAxes)


def dots(ax, results, variable, ylabel):
    for world, marker, offset in (("s4","o",-.16),("s2","^",.16)):
        frame = results[results.world.eq(world)].pivot(
            index="seed", columns="edit", values=variable)
        frames = [frame["parity"],frame["odor_null"],
                  frame.filter(regex="^sham").median(axis=1),frame["reverse"]]
        for j, (values, color) in enumerate(zip(frames, PALETTE, strict=True)):
            data = (values-frame["native"]).to_numpy()
            jitter = np.linspace(-.071,.071,len(data))
            ax.scatter(j+offset+jitter,data,s=12,c=color,marker=marker,lw=0,
                       alpha=.75, zorder=3)
            ax.plot([j+offset-.075,j+offset+.075],
                    [np.median(data)]*2,color=INK,lw=1.2,zorder=4)
    ax.axhline(0,color=GRAY,alpha=.6,lw=.65,zorder=1)
    ax.set_xticks(range(4),LABELS)
    ax.set_xlim(-.48,3.48)
    ax.set_ylabel(ylabel,labelpad=3)
    ax.tick_params(axis="x",length=0,pad=4)
    ax.grid(False)


def schematic(ax):
    ax.set_axis_off()
    ax.set_xlim(0,1)
    ax.set_ylim(0,1)
    xs = (.14,.38,.62,.86)
    for i,x in enumerate(xs):
        edited = i % 2
        color = TEAL if edited else INK
        m = r"$h_{%s}$" % i
        ax.add_patch(Circle((x,.72),.080,facecolor="white",edgecolor=color,lw=.9))
        ax.text(x,.72,m,ha="center",va="center",color=color)
        ax.annotate("",(x,.44),(x,.61),arrowprops=dict(arrowstyle="-|>",lw=.8,color=color))
        ax.add_patch(Circle((x,.34),.080,
                            facecolor="#dcefeb" if edited else "white",
                            edgecolor=color,lw=.9))
        ax.text(x,.34,m,ha="center",va="center",color=color)
        if edited:
            ax.text(x,.16,r"$+2z$",ha="center",va="center",color=TEAL)
    ax.text(xs[0],.88,"Source",ha="center",va="center",fontweight="bold")
    ax.text(.5,.01,"Physical counterparts in four copies",ha="center",va="bottom")


def plot(root):
    mpl.rcParams.update({
        "font.family":"Arial","font.size":6.5,"text.color":INK,"axes.labelcolor":INK,
        "axes.spines.top":False,"axes.spines.right":False,"axes.linewidth":.7,
        "xtick.color":INK,"ytick.color":INK,"xtick.labelsize":6.2,"ytick.labelsize":6.2,
        "pdf.fonttype":42,"savefig.facecolor":"white",
    })
    x = pd.read_csv(root/"seed_means.csv")
    x = x[x.arm.eq("conflict_joint")]
    fig, axes = plt.subplots(1,3,figsize=(176/25.4,63/25.4),
                             gridspec_kw={"width_ratios":[1.1,1,1]})
    fig.subplots_adjust(left=.024,right=.986,bottom=.28,top=.82,wspace=.48)
    ax1,ax2,ax3 = axes
    heading(ax1,"a","Source-preserving edit")
    heading(ax2,"b","Goal shape in odd copies")
    heading(ax3,"c","Squared error in odd copies")
    schematic(ax1)
    dots(ax2,x,"pearson","Change in Pearson correlation")
    dots(ax3,x,"mse","Change in matched NMSE")
    fig.legend([Line2D([],[],color=INK,marker=mark,linestyle="None",markersize=3.7)
                for mark in ("o","^")], ["Quarter-turn","Half-turn"],ncol=2,
               frameon=False,loc="lower right",bbox_to_anchor=(.982,.015),
               borderpad=0,handletextpad=.1,columnspacing=1.1)
    fig.savefig(root/"fig_parity_edit.pdf")
    fig.savefig(root/"fig_parity_edit.png",dpi=240)
    plt.close(fig)


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    plot(p.parse_args().root)
