"""Figures for the source-matched transfer and fixed-readout intervention."""
import argparse
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import NullFormatter
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

INK = "#192338"
GRID = "#E3E9EF"
HALF = "#006B91"
QUARTER = "#9D3D25"
NULL = "#6B7487"
TEAL = "#167B70"
GOLD = "#E2A755"
PALE = "#CFD7E7"
COLORS = {"s2": HALF, "s4": QUARTER}
LABELS = {"s2": "Half-turn", "s4": "Quarter-turn"}

mpl.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8, "text.color": INK,
    "axes.labelcolor": INK, "axes.edgecolor": NULL, "axes.titlecolor": INK,
    "xtick.color": INK, "ytick.color": INK, "axes.linewidth": .6,
    "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42,
    "legend.frameon": False, "savefig.facecolor": "white", "mathtext.fontset": "dejavusans",
})


def head(ax, letter, title, *, y=1.07):
    ax.text(-.02, y, letter, transform=ax.transAxes, fontsize=11, weight="bold", va="bottom")
    ax.text(.115, y, title, transform=ax.transAxes, fontsize=8.7, weight="bold", va="bottom")


def axis(ax):
    ax.set_axisbelow(True)
    ax.yaxis.grid(True, color=GRID, linewidth=.6)
    ax.tick_params(length=2, pad=3)


def figure1(root, out):
    p = pd.read_csv(root / "scores.csv")
    p = p[p["eval"] & p.eligible]
    model = p.groupby(["world", "model", "seed", "step"], as_index=False)[
        ["source", "target", "target_shape", "null"]].mean()
    modes = pd.read_csv(root / "modes.csv").query('band == "1-12"').drop(columns="band")
    predictions = pd.read_csv(root / "predictions.csv").query('sample == "calibration_overlap"')
    predictions["se"] = (predictions.observed - predictions.predicted)**2
    rms = predictions.groupby(["world", "seed", "term"]).se.mean().pow(.5).unstack()
    fig, ax = plt.subplots(2, 3, figsize=(9, 6.35))
    fig.subplots_adjust(.085, .209, .975, .86, wspace=.53, hspace=.72)
    fig.text(.085, .973, "Training separates source fit from cross-copy transfer",
             fontsize=14, weight="bold", va="top")
    axmap = ax[0,0]
    head(axmap, "a", "Fit goals in one copy")
    spec = np.load(root / "raw/s4_design.npz")
    ids, goals, split, cuts = [spec[k] for k in ("ids", "goals", "splits", "cuts")]
    target = np.empty(324)
    target[ids] = goals[:, 24, None]
    axmap.imshow(target.reshape(18, 18).T, origin="lower", cmap="viridis",
                 interpolation="nearest", extent=(.5, 18.5, .5, 18.5))
    train, cal, test = np.split(split[0], cuts)
    phases = np.empty(324, dtype=int)
    phases[ids] = np.arange(ids.shape[1])
    phase_grid = phases.reshape(18, 18)
    for x in range(18):
        for y in range(18):
            if x and phase_grid[x,y] != phase_grid[x-1,y]:
                axmap.plot([x+.5,x+.5],[y+.5,y+1.5], color="white", lw=.65)
            if y and phase_grid[x,y] != phase_grid[x,y-1]:
                axmap.plot([x+.5,x+1.5],[y+.5,y+.5], color="white", lw=.65)
    for idx, marker, label in ((train, ".", "Fit"), (cal, "x", "Calibration")):
        x, y = np.divmod(ids[idx, 0], 18)
        axmap.scatter(x + 1, y + 1, c="white", marker=marker, s=11, lw=.65, label=label)
    for phase in range(1, ids.shape[1]):
        x, y = np.divmod(ids[:, phase], 18)
        axmap.text(x.mean()+1, y.mean()+1, "No labels", color="white", fontsize=6.8,
                   ha="center", va="center", bbox=dict(fc=INK, alpha=.75, ec="none", pad=1.3))
    axmap.set_xlim(.5,18.5)
    axmap.set_ylim(.5,18.5)
    axmap.set_xticks([])
    axmap.set_yticks([])
    for spine in axmap.spines.values():
        spine.set_visible(False)
    handles = [Line2D([0],[0],marker=m,ls="",color=INK,markersize=4,label=t)
               for m,t in ((".", "Fit"), ("x", "Calibration"))]
    axmap.legend(handles=handles, loc="upper center", bbox_to_anchor=(.5,-.04), ncol=2, fontsize=7)
    for plot, letter, title, metric, ylabel in zip(
        (ax[0,1], ax[0,2], ax[1,0]), "bcd",
        ("Held-out source fit", "Transfer error", "Transferred goal shape"),
        ("source", "target", "target_shape"), ("Normalized error", "Normalized error", "Pearson correlation"),
        strict=True,
    ):
        head(plot, letter, title)
        axis(plot)
        for world, shift in (("s2", -.045), ("s4", .045)):
            color = COLORS[world]
            z = model[model.world == world]
            t = z[z.model == "trained"].pivot(index="seed", columns="step", values=metric).to_numpy()
            res = z[z.model == "reservoir"][metric].to_numpy()
            x = np.arange(3)+shift
            plot.plot(x, t.T, color=color, alpha=.22, lw=.65)
            plot.plot(x, np.median(t, axis=0), color=color, lw=1.8, marker="o", ms=4)
            plot.scatter(3.15+shift*2+np.linspace(-.015,.015,len(res)),res, marker="D",
                         facecolors="none", edgecolors=color, s=17, linewidth=.7)
        plot.set_ylabel(ylabel)
        plot.set_xticks([0,1,2,3.15], ["5k","20k","80k","LESN"])
        plot.set_xlim(-.21,3.42)
        plot.set_xlabel("Weight updates")
        if metric=="target":
            plot.axhline(1,ls="--",color=NULL,lw=.8)
            plot.set_yscale("log")
            plot.set_yticks([.5,1,2,4], ["0.5","1","2","4"])
            plot.yaxis.set_minor_formatter(NullFormatter())
            plot.set_ylim(.48,4.45)
            plot.text(2.76,1.06,"Mean label",color=NULL,ha="right",fontsize=6.5)
        if metric=="source":
            plot.set_ylim(.065,.28)
        if metric=="target_shape":
            plot.set_ylim(0,.72)
    plot = ax[1,1]
    head(plot, "e", "What the top 12 PCs carry")
    axis(plot)
    pieces = ("invariant", "copy_offset", "interaction")
    colors = (TEAL, GOLD, PALE)
    for i, w in enumerate(("s2","s4")):
        m = modes.query('world == @w and model in ["trained", "reservoir"]')
        items = [m.query('model=="trained" and step==5000'), m.query('model=="trained" and step==80000'),
                 m.query('model=="reservoir"')]
        bottom = np.zeros(3)
        x = i*3.75 + np.arange(3)
        for name, color in zip(pieces,colors,strict=True):
            h = np.array([t[name].mean() for t in items])
            plot.bar(x, h, bottom=bottom, color=color, width=.72, linewidth=0)
            bottom += h
        plot.text(i*3.75+1,1.02,LABELS[w],color=COLORS[w],ha="center",fontsize=7)
    plot.set_xticks([0,1,2,3.75,4.75,5.75],["5k","80k","L","5k","80k","L"])
    plot.set_ylim(0,1.12)
    plot.set_yticks([0,.5,1],["0","50","100"])
    plot.set_ylabel("Mode energy (%)")
    plot.legend(handles=[Patch(facecolor=c,label=t) for c,t in zip(
        colors, ("Shared position","Copy mean","Copy × position"))], loc="upper center",
        bbox_to_anchor=(.5,-.20), ncol=1, fontsize=6.8, handlelength=1, labelspacing=.25)
    plot = ax[1,2]
    head(plot, "f", "Predicting held-out shape")
    terms = ("sham_signed","signed", "full_signed", "whole_projection")
    plot.axvline(0, ls="--", color=NULL, lw=.8)
    for j, term in enumerate(terms):
        delta = rms.baseline-rms[term]
        for w in COLORS:
            d = delta.loc[w].to_numpy()
            dy = -.14 if w=="s2" else .14
            plot.scatter(d, j+dy+np.linspace(-.07,.07,len(d)), color=COLORS[w], s=15, alpha=.74)
            plot.scatter(np.median(d),j+dy, marker="|", c=INK, s=48, linewidth=.9)
    plot.set_yticks(range(len(terms)), ["Shuffled", "Signed PCA", "Signed full", "Goal projection"])
    plot.set_xlabel("Reduction in RMSE")
    plot.set_xlim(-.058,.202)
    plot.set_xticks([0,.1,.2])
    plot.tick_params(length=2)
    plot.invert_yaxis()
    fig.legend(handles=[Line2D([0],[0],color=c,label=LABELS[w],marker="o",markersize=4)
                        for w,c in COLORS.items()] + [
               Line2D([0],[0],color=INK,label="Tuned LESN",marker="D",ls="",mfc="white",markersize=4)],
               loc="lower left", bbox_to_anchor=(.075,.012), ncol=3, fontsize=7)
    save(fig, out, "fig_matched_pca_transfer")


def figure2(root, out):
    d = pd.read_csv(root / "edit_scores.csv").query("eligible")
    metrics = d.groupby(["world","model","seed","edit"])[["target","shape"]].mean()
    archive = pd.read_csv(root / "error_terms.csv")
    fig, axes = plt.subplots(2,3,figsize=(9,6.2))
    fig.subplots_adjust(.085,.13,.920,.90,wspace=.53,hspace=.68)
    fig.text(.085,.967,"Reorienting target states recovers a goal the fixed readout missed",
             fontsize=14,weight="bold",va="top")
    spec = np.load(root / "edit/s4_design.npz")
    g, phase = 0, 1
    fields = np.load(root / "edit/s4_trained_0.npz")
    ids, truth = spec["ids"], spec["goals"][:,g]
    train, _, _ = np.split(spec["splits"][0],spec["cuts"])
    mean = truth[train].mean()
    x, y = np.divmod(ids[:,phase],18)
    shape = (x.max()-x.min()+1,y.max()-y.min()+1)
    ident = fields["identity"][0,:,phase,g]
    aligned = fields["aligned"][0,:,phase,g]
    # Use the common source calibration for the fixed example as in the quantitative panels.
    cal = np.stack([np.load(f)["source_cal"][0, :, g]
                    for f in sorted((root / "edit").glob("s4_*_[0-9]*.npz"))])
    common = np.max(cal[:,0]-2*cal[:,1]+cal[:,2])
    sq, cross, null = fields["source_cal"][0,:,g]
    delta = null-common
    gain = np.clip(delta / (cross + np.sqrt(max(0,cross**2-sq*delta))),0,1)
    ident, aligned = [mean+gain*(field-mean) for field in (ident,aligned)]
    lo = min(0,*ident,*aligned)
    hi = max(*truth,*ident,*aligned)
    for plot, l, label, values in zip(axes[0],"abc", ("True rotated goal","Fixed readout","After realignment"),
                                       (truth, ident, aligned),strict=True):
        head(plot,l,label)
        zz = np.full(shape,np.nan)
        zz[x-x.min(),y-y.min()] = values
        im = plot.imshow(zz.T, origin="lower", cmap="viridis", vmin=lo, vmax=hi,
                         interpolation="nearest")
        plot.set_xticks([])
        plot.set_yticks([])
        for spine in plot.spines.values():
            spine.set_visible(False)
    axes[0,0].text(.5,-.10,"Quarter-turn, one goal",transform=axes[0,0].transAxes,
                   ha="center",fontsize=7)
    cb = fig.colorbar(im,ax=axes[0,2],fraction=.026,pad=.038)
    cb.ax.tick_params(labelsize=6,length=2)
    cb.set_label("Goal value", fontsize=7)
    kinds = ("identity","sham","aligned")
    for plot,l,title,key,yl in zip(axes[1,:2],"de",
                                  ("Error on fresh goals","Goal shape on fresh paths"),("target","shape"),
                                  ("Normalized error","Pearson correlation"),strict=True):
        head(plot,l,title)
        axis(plot)
        for w, off in (("s2",-.065),("s4",.065)):
            data = metrics.loc[(w,"trained")][key].unstack()[list(kinds)].to_numpy()
            x = np.arange(3) + off
            plot.plot(x,data.T,color=COLORS[w],alpha=.25,lw=.75)
            plot.plot(x,np.median(data,0),color=COLORS[w],marker="o",ms=4,lw=1.8)
            z = metrics.loc[(w,"reservoir")][key].unstack()[list(kinds)].median().to_numpy()
            plot.scatter(x+.11,z,color=COLORS[w],marker="D",facecolors="white",s=21,lw=.8,zorder=4)
        plot.set_xticks(range(3),["Original","Sham","Aligned"])
        plot.set_ylabel(yl)
        if key=="shape":
            plot.set_ylim(-.12,1.02)
            plot.axhline(0,color=NULL,ls="--",lw=.6)
    ax = axes[1,2]
    head(ax,"f","Why squared error fell")
    axis(ax)
    t = archive.query('model=="trained"').groupby(["world","step"])[["bias","spread","direction"]].mean()
    xs = np.arange(4)+[0,0,.6,.6]
    z = t.reindex(pd.MultiIndex.from_product([["s2","s4"],[5000,80000]],names=["world","step"]))
    bottom=np.zeros(len(xs))
    for name,color in zip(("bias","spread","direction"),(HALF, GOLD, PALE),strict=True):
        ax.bar(xs,z[name],bottom=bottom,width=.70,color=color)
        bottom+=z[name].to_numpy()
    ax.set_xticks(xs,["5k","80k","5k","80k"])
    ax.set_ylabel("Normalized error")
    ax.set_ylim(0,3.2)
    ax.text(.5,3.03,"Half-turn",ha="center",fontsize=7,color=HALF)
    ax.text(3.1,3.03,"Quarter-turn",ha="center",fontsize=7,color=QUARTER)
    ax.legend(handles=[Patch(facecolor=c,label=t) for c,t in
                       ((HALF,"Mean bias"),(GOLD,"Spread mismatch"),(PALE,"Shape mismatch"))],
              loc="upper center",bbox_to_anchor=(.5,-.18),ncol=1,labelspacing=.2,fontsize=6.8)
    fig.legend(handles=[Line2D([0],[0],color=c,label=LABELS[w],marker="o",markersize=4)
                        for w,c in COLORS.items()] + [
               Line2D([0],[0],color=INK,label="Tuned LESN",marker="D",ls="",mfc="white",markersize=4)],
               loc="lower left",bbox_to_anchor=(.075,.015),ncol=3,fontsize=7)
    save(fig,out,"fig_target_pca_realignment")


def save(fig, out, name):
    fig.savefig(out/f"{name}.pdf")
    fig.savefig(out/f"{name}.png",dpi=210)
    plt.close(fig)


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("root",type=Path)
    parser.add_argument("out",type=Path)
    args=parser.parse_args()
    figure1(args.root,args.out)
    figure2(args.root,args.out)
