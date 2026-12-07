"""Render local editable figure sources with a shared print-size style."""
import argparse
from pathlib import Path
import runpy
import re
import sys

import matplotlib as mpl
from matplotlib.figure import Figure
from matplotlib.text import Text

WIDTH = {
    "fig_twocue.pdf":90,
    "fig_cue_loss_control.pdf":135,
    "fig_cue_transfer.pdf":145,
    "fig_barrier_development.pdf":150,
}
REMOVE_HEADLINE = {
    "fig_matched_pca_transfer.pdf","fig_target_pca_realignment.pdf","fig_objective_transfer.pdf",
    "fig_objective_geometry.pdf","fig_source_manifold.pdf","fig_learning_operations.pdf",
    "fig_sensory_transfer.pdf","fig_rotation_modes.pdf",
}


def install_style():
    original=Figure.savefig

    def styled(fig,target,*args,**kw):
        if not isinstance(target,(str,Path)) or Path(target).suffix.lower()!=".pdf":
            return original(fig,target,*args,**kw)
        name=Path(target).name
        width=WIDTH.get(name,176)
        ow,oh=fig.get_size_inches()
        height=min(167,width*oh/ow)
        fig.set_size_inches(width/25.4,height/25.4,forward=True)
        mpl.rcParams["pdf.fonttype"]=42
        for t in fig.findobj(Text):
            raw=t.get_text()
            if not raw:
                continue
            if name in REMOVE_HEADLINE and t in fig.texts and t.get_fontsize()>=11 and t.get_position()[1]>.90:
                t.set_visible(False)
                continue
            if name=="fig_novel_goal_transfer.pdf" and re.match(r"^[ABCD] {2,}",raw):
                t.set_text(raw[0].lower() + raw[1:])
            if name=="fig_learning_operations.pdf" and raw in (
                "Measuring how a map forms and is used",
                "Use the same probe histories when comparing checkpoints",
            ):
                t.set_visible(False)
                continue
            bold=t.get_fontweight() in ("bold","heavy","semibold",700)
            panel=(len(raw)==1 and raw.lower() in "abcdefgh" and bold and t.get_fontsize()>=8)
            if panel:
                t.set_text(raw.lower())
            t.set_fontsize(8 if panel else min(7,max(5.5,t.get_fontsize())))
            t.set_fontfamily("Arial")
        for ax in fig.axes:
            if getattr(ax,"name",None)=="rectilinear":
                ax.grid(False,which="both")
        return original(fig,target,*args,**kw)

    Figure.savefig=styled


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("script",type=Path)
    p.add_argument("args",nargs=argparse.REMAINDER)
    a=p.parse_args()
    sys.path.insert(0,str(a.script.parent))
    sys.argv=[str(a.script),*a.args]
    install_style()
    runpy.run_path(str(a.script),run_name="__main__")
