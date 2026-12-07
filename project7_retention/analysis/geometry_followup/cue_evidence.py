"""Reconstruct delayed evidence and plot the checkpoint-level results from saved trials."""
import argparse
import csv
from io import BytesIO
from pathlib import Path
import tarfile

import numpy as np


def summarize(archive):
    for member in archive.getmembers():
        folder, _, filename=member.name.partition('/')
        if folder not in ('trace','round3trace','transfer','round3transfer') or not filename.endswith('.npz'):
            continue
        run=Path(filename).stem
        net=run.split('_')
        width=int(net[1][1:]) if run.startswith('m7_') else 500
        with np.load(BytesIO(archive.extractfile(member).read())) as z:
            assert len(set(z['path_id'].tolist()))==80
            for i,method in enumerate(z['method']):
                record=dict(folder=folder,run=run,width=width,seed=int(net[-1][1:]),
                            checkpoint=str(z['checkpoint_sha256']),key=int(z['key']),method=str(method),
                            short=str(z['short'][i]) if 'short' in z else 'physical')
                for source,name in [('at_cue','at_cue'),('in_room','in_room'),
                                    ('forecast' if 'forecast' in z else 'view','view')]:
                    x=z[source][i]
                    assert x.shape==(2,2,80) and np.isfinite(x).all()
                    opposite=np.concatenate([x[0,1],-x[1,0]])
                    same=np.concatenate([x[1,1],-x[0,0]])
                    record[name+'_switch']=np.mean(opposite>0)
                    record[name+'_congruent']=np.mean(same>0)
                    record[name+'_signed']=opposite.mean()
                    record[name+'_matched_signed']=same.mean()
                yield record


def site_rows(archive):
    for member in archive.getmembers():
        folder, _, filename=member.name.partition('/')
        if folder not in ('sites','round3sites','components','round3components') or not filename.endswith('.npz'):
            continue
        with np.load(BytesIO(archive.extractfile(member).read())) as z:
            assert len(set(z['path_id'].tolist()))==80
            for i,x in enumerate(z['view']):
                single='site' in z
                opposite=np.r_[x[0,1],-x[1,0]]
                same=np.r_[x[1,1],-x[0,0]]
                yield dict(cohort='round3' if folder.startswith('round3') else 'm7',run=Path(filename).stem,
                           assay='site' if single else 'crossed',key=int(z['key']),
                           history=int(z['site' if single else 'history'][i]),
                           image=int(z['site' if single else 'image'][i]),
                           compass=int(z['site' if single else 'compass'][i]),
                           condition=str(z['method' if single else 'condition'][i]),
                           cue_alignment=float(z['axis_cos' if single else 'alignment'][i]),
                           forecast=float(opposite.mean()),matched_forecast=float(same.mean()),
                           a_to_b=float(x[0,1].mean()),b_to_a=float(-x[1,0].mean()),
                           checkpoint=str(z['checkpoint_sha256']))


def phase_panel(ax,phase):
    shades={'four':'#254E72','bounded_null':'#4A7D68','random_null':'#8C758F'}
    labels={'four':'Four views','bounded_null':'Bounded transfer','random_null':'Random control'}
    for method,color in shades.items():
        use=phase['method']==method
        # Axes represent true linear projections in this checkpoint. Orient both
        # conflict polarities toward the new room and contrast against one view.
        def curve(metric):
            x=phase[metric][use]
            return (x[:,0,1].mean(1)+x[:,1,0].mean(1))/2
        x,y=curve('report_shift'),curve('cue_shift')
        ax.plot(x,y,color=color,lw=1.8,label=labels[method])
        ax.scatter(x[0],y[0],s=45,facecolor='white',edgecolor=color,zorder=3)
        ax.scatter(x[-1],y[-1],s=55,marker='D',color=color,zorder=4)
    ax.axvline(0,color='#909090',lw=.65,zorder=0)
    ax.axhline(0,color='#909090',lw=.65,zorder=0)
    ax.set_xlabel('Change in room log-odds toward the cue')
    ax.set_ylabel('Displacement along cue direction')
    ax.set_title('Hidden-state trajectory · seed 20',loc='left',weight='bold')
    ax.legend(frameon=False,fontsize=8,loc='best')


def figure(data,widths,out,phase):
    import matplotlib.pyplot as plt
    import pandas as pd
    df=pd.DataFrame(data)
    df=df[(df.folder=='trace')&(df.width==500)&(df.short=='physical')]
    colors=['#254E72','#CD682D','#4A7D68','#7E6291']
    fig,grid=plt.subplots(2,2,figsize=(10,7.6),layout='constrained')
    phase_panel(grid[0,0],phase)
    axes=[grid[0,1],grid[1,0],grid[1,1]]
    methods=['short','long','null_only','random_null']
    ticks=['One\nview','Four\nviews','Transfer,\nlogit fixed','Random,\nlogit fixed']
    for ax,key,title in zip(axes[:2],['in_room_switch','view_signed'],
                            ['Room report at 500 units','Visual forecast at 500 units']):
        mat=df.pivot(index='seed',columns='method',values=key)[methods]
        scale=100 if key=='in_room_switch' else 1
        ax.plot(np.arange(4),mat.T*scale,color='#A4ACB0',alpha=.48,lw=.85,zorder=1)
        for i,m in enumerate(methods):
            ax.scatter(np.full(len(mat),i),mat[m]*scale,color=colors[i],s=22,alpha=.65)
            ax.scatter(i,mat[m].mean()*scale,color=colors[i],s=85,marker='D',edgecolor='white',lw=.8)
        ax.set_xticks(range(4),ticks)
        ax.set_xlim(-.4,3.4)
        ax.set_title(title,loc='left',weight='bold')
    axes[0].set_ylabel('Conflicts reported as the cued room (%)')
    axes[0].set_ylim(-4,104)
    axes[1].set_ylabel('View contrast toward the cued room')
    axes[1].axhline(0,lw=.8,color='#555')
    ax=axes[2]
    mat=pd.read_csv(widths).query('intensity==1').pivot(index='seed',columns=['width','method'],values='switch')
    for j,(m,label,color,marker) in enumerate([('box_head','Report-changing','#254E72','o'),
                                              ('box_null','Report-preserving','#CD682D','s')]):
        series=mat.xs(m,axis=1,level=1)[[250,500,1000]]*100
        x=np.arange(3)+.07*(2*j-1)
        ax.plot(x,series.T,color=color,alpha=.20,lw=.8)
        ax.plot(x,series.mean(),marker=marker,color=color,label=label,lw=2)
    ax.set_xticks(range(3),['250','500','1,000'])
    ax.set_xlabel('Recurrent units')
    ax.set_ylabel('Conflicts reported as the cued room (%)')
    ax.set_title('Equal-length edits before the cue',loc='left',weight='bold')
    ax.set_ylim(-4,104)
    ax.legend(frameon=False,fontsize=9)
    for ax in axes:
        ax.spines[['top','right']].set_visible(False)
        ax.tick_params(axis='x',labelsize=9)
        ax.grid(axis='y',lw=.55,alpha=.2)
    fig.savefig(out,dpi=220,bbox_inches='tight')
    plt.close(fig)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('archive',type=Path)
    p.add_argument('width_rows',type=Path)
    p.add_argument('output',type=Path)
    p.add_argument('figure',type=Path)
    p.add_argument('--sites-output',type=Path)
    args=p.parse_args()
    with tarfile.open(args.archive) as archive:
        data=list(summarize(archive))
        with np.load(BytesIO(archive.extractfile('phase/m7_h500_w1_s20.npz').read())) as raw:
            phase={k:raw[k] for k in ('method','report_shift','cue_shift')}
        if args.sites_output:
            sites=list(site_rows(archive))
            with args.sites_output.open('x') as f:
                writer=csv.DictWriter(f,fieldnames=list(sites[0]))
                writer.writeheader()
                writer.writerows(sites)
    with args.output.open('x') as f:
        writer=csv.DictWriter(f,fieldnames=list(data[0]))
        writer.writeheader()
        writer.writerows(data)
    figure(data,args.width_rows,args.figure,phase)
