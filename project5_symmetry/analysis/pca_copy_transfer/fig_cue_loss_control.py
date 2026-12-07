"""Reconstruct and plot the three registered paired cue-loss comparisons."""
import argparse
import hashlib
import json
from itertools import product
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from fig_pca_copy import HALF, QUARTER, axis, head, save


def make(source, dest):
    record = json.loads(source.read_text())
    outcomes = {}
    for row in record['networks']:
        key = (row['world'], row['arm'], row['seed'])
        assert key not in outcomes and row['part_exists']
        outcomes[key] = row['rho']
    contrasts = [
        ('y3_wall_n1_r1', 'orig', 'L', 'L>orig wall'),
        ('y3_odour_n1_r1', 'orig', 'L', 'L>orig odour'),
        ('y3_wall_n1_r1', 'E', 'orig', 'E<orig wall')
    ]
    checks = {"source_sha256": hashlib.sha256(source.read_bytes()).hexdigest()}
    for world, lo, hi, label in contrasts:
        d = np.array([outcomes[world,hi,j]-outcomes[world,lo,j] for j in range(23,32)])
        obs = d.mean()
        shuffles = np.array(list(product((-1,1),repeat=len(d))))
        p = (np.mean(shuffles*d,axis=1) >= obs-1e-12).mean()
        expected = next(x for x in record['primary'] if x['test']==label)
        np.testing.assert_allclose(np.median(d),expected['median_signed_diff'],atol=1e-14)
        assert p == expected['p'] and min(1,3*p) == expected['p_holm']
        checks[label] = {"median": float(np.median(d)), "p": float(p),
                         "positive": int(np.count_nonzero(d>0)), "n": len(d)}
    (dest / 'cue_control_verification.json').write_text(json.dumps(checks,indent=2))
    fig, panels = plt.subplots(1,2,figsize=(7.0,2.65))
    fig.subplots_adjust(.115,.28,.978,.87,wspace=.25)
    for ax,l,world,title,color,arms,names in zip(panels,'ab',
        ('y3_wall_n1_r1','y3_odour_n1_r1'),('Wall cue','Odour cue'),(HALF,QUARTER),
        (('E','orig','L'),('orig','L')), (('Lower input gain','Original','Higher loss weight'),
        ('Original','Higher loss weight')),strict=True
    ):
        axis(ax)
        head(ax,l,title)
        values = np.array([[outcomes[world,arm,i] for arm in arms] for i in range(23,32)])
        ax.plot(range(len(arms)),values.T,color=color,alpha=.25,lw=.8,marker='o',ms=2.5)
        ax.plot(range(len(arms)),np.median(values,0),color=color,lw=2.2,marker='o',ms=4.5)
        ax.set_xticks(range(len(arms)),names)
        ax.set_ylim(-.02,.78)
        ax.set_xlim(-.22,len(arms)-.78)
        ax.set_yticks([0,.2,.4,.6])
    panels[0].set_ylabel('Ideal-referenced retention score')
    fig.text(.11,.075,'Thin lines pair the same training seed. Thick lines show condition medians.',
             fontsize=7.4)
    save(fig,dest,'fig_cue_loss_control')


if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('source',type=Path)
    parser.add_argument('dest',type=Path)
    args=parser.parse_args()
    make(args.source,args.dest)
