"""Plot held-out population trajectories, constant-drive queries, and fresh task behavior."""
import sys
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.collections import LineCollection

root=Path(sys.argv[1])
out=Path(sys.argv[2])
pop=pd.read_csv(root/"actor_cue_drive.csv.gz").query("objective=='ppo' and schedule=='sequential'")
timing=pd.read_csv(root/"actor_cue_timing.csv.gz").query("objective=='ppo' and schedule=='sequential' and updates==1200")
timing["correct"]=timing.target==timing.prediction
plt.rcParams.update({"font.size":9,"axes.spines.top":False,"axes.spines.right":False,
                     "axes.labelcolor":"#35475a","axes.edgecolor":"#b1bac4","xtick.color":"#455669",
                     "ytick.color":"#455669","axes.titlecolor":"#233648","figure.facecolor":"white"})
fig,axes=plt.subplots(3,3,figsize=(9,7.1),gridspec_kw={"height_ratios":[1.5,.95,1.]})
fig.subplots_adjust(hspace=.65,wspace=.31,left=.10,right=.98,top=.86,bottom=.10)
fig.text(.02,.97,"Where does a cue go while the network waits?",fontsize=17,weight="bold",va="top")
fig.text(.02,.923,"Three sequential PPO training seeds  ·  matched cue pairs  ·  32 recurrent units",fontsize=10,color="#455669")
colors=mpl.colormaps["viridis"]
for col,seed in enumerate((11,12,13)):
    b=pop[pop.seed==seed]
    native=b[b.drive=="native"]
    trace=native.groupby("frame")[["x","y"]].mean().to_numpy()
    cap=native.projected_squared_length.sum()/native.squared_length.sum()
    ax=axes[0,col]
    ax.axhline(0,c="#ccd2d8",lw=.7)
    ax.axvline(0,c="#ccd2d8",lw=.7)
    seg=LineCollection(np.stack((trace[:-1],trace[1:]),axis=1),cmap=colors,norm=mpl.colors.Normalize(0,23),lw=2)
    seg.set_array(np.arange(23))
    ax.add_collection(seg)
    ax.scatter(*trace.T,c=np.arange(24),cmap=colors,s=10,zorder=3)
    ax.scatter(*trace[0],c=[colors(0.)],s=32,marker="s",zorder=4)
    ax.scatter(*trace[-1],c=[colors(1.)],s=50,marker="*",edgecolor="#3f4c4f",lw=.6,zorder=4)
    ax.set(xlim=(-5.5,5.5),ylim=(-5.5,5.5),aspect="equal",xticks=[-4,0,4],yticks=[-4,0,4],
           xlabel="Population axis 1",title=f"Seed {seed}  ·  {100*cap:.0f}% captured")
    if col==0: ax.set_ylabel("Population axis 2")
    ax=axes[1,col]
    fixed=b[b.drive=="constant"].groupby("frame").margin.mean()
    ax.axhline(0,c="#a8b1ba",lw=.8)
    ax.plot(fixed.index,fixed,c="#96582a",lw=1.4)
    ax.axvline(23,c="#929aa2",ls=":",lw=1)
    ax.set(xlim=(0,87),ylim=(-6.3,6.3),xticks=[0,23,48,72],yticks=[-5,0,5],xlabel="Updates under constant input")
    if col==0: ax.set_ylabel("Correct-action\nlogit margin")
    ax=axes[2,col]
    s=timing[timing.seed==seed].groupby("age").correct.mean()
    ax.axhline(.5,c="#a8b1ba",ls="--",lw=1)
    ax.plot(s.index,s,c="#24807c",lw=2)
    trained=[0,2,4,8,16,24]
    ax.scatter(trained,s.loc[trained],s=25,c="#24807c",zorder=3)
    ax.set(xlim=(-.5,24.5),ylim=(-.06,1.07),xlabel="Cue age at the real decision",xticks=[0,8,16,24],
           yticks=[0,.5,1],yticklabels=["0%","50%","100%"])
    if col==0: ax.set_ylabel("Correct choices")
fig.text(.1,.023,"Top: mean cue difference, from square (cue) to star (prequery).  Bottom: dots mark training delays.",fontsize=9,color="#455669")
fig.savefig(out,dpi=200,bbox_inches="tight",pad_inches=.16)
plt.close(fig)
