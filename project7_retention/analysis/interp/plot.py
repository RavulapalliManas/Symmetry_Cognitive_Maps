#!/usr/bin/env python3
"""Figure of the exploratory interpretability results (interp_20261122). Reads OUT/net/*.json and OUT/net_mac/*.json
(cpu-angad copy first) and writes OUT/fig_interp.png. Panels:
  A  dark dynamics: latent-pair separation along Q after 20 and 1,000 steps (obs = 0, mean action), against same-class
     control pairs; one point per network.
  B  reliability-weighted latent energy (class-mean residual energy x split-half cosine) by lag, relative to lag 1.
  C  stationarity: cosine between the latent code at lag 1 and at later lags (matched group-class rows).
  D  pose-code current shares (rec, obs, act) at lag bin 9-16, trained and step 0."""
import glob
import json
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

WORLDS = ['rooms_translation', 'compartments_full', 'cue_delay_10', 'y3_wall_n1_r1', 'y3_odour_n1_r1', 'y3_vision_patch',
          'matched_none', 'matched_junction']
SHORT = ['rooms', 'A2', 'A3', 'Y3 wall', 'Y3 odour', 'Y3 vision', 'M6 none', 'M6 junct.']
COL = ['#1b7837', '#5aae61', '#a6dba0', '#b2182b', '#d6604d', '#f4a582', '#2166ac', '#67a9cf']
BINS = [0, 1, 2, 3, 5, 9, 17, 33, 65]


def load(out):
    seen = {}
    for sub in ('net', 'net_mac'):
        for f in sorted(glob.glob(os.path.join(out, sub, '*.json'))):
            b = os.path.basename(f)
            if b not in seen:
                seen[b] = json.load(open(f))
    return seen


def main(out):
    nets = load(out)
    fig, ax = plt.subplots(1, 4, figsize=(18, 4.4))
    for wi, w in enumerate(WORLDS):
        for step, mk in (('80000', 'o'), ('0', 'x')):
            ds = [d for d in nets.values() if d['tag'] == w and str(d['step']) == step]
            for d in ds:
                dk = d['dark']
                lat, ctl = dk.get('pair_sep_ratio_median', {}), dk.get('ctrl_sep_ratio_median', {})
                if step == '80000':
                    ax[0].scatter(wi - 0.15, lat.get('20', np.nan), c=COL[wi], marker='o')
                    ax[0].scatter(wi + 0.15, ctl.get('20', np.nan), edgecolors=COL[wi], marker='o', facecolors='none')
                    ax[0].scatter(wi - 0.15, lat.get('1000', np.nan), c='k', marker='_', s=80)
                pb = {r['bin']: r for r in d['per_bin']}
                rel = []
                for b in BINS:
                    r = pb.get(b, {})
                    e, sh = r.get('latent_energy_h'), r.get('split_half_cos')
                    rel.append(np.nan if e is None or sh is None else e * max(sh, 0))
                if step == '80000' and np.isfinite(rel[1]) and rel[1] > 0 and pb.get(1, {}).get('split_half_cos', 0) > 0.3:
                    ax[1].plot(BINS[1:], np.array(rel[1:]) / rel[1], color=COL[wi], marker='.', alpha=0.8)
                st = d.get('stationarity', {})
                if step == '80000' and 1 in st.get('bins', []):
                    i1 = st['bins'].index(1)
                    xs = [b for b in st['bins'] if b > 1]
                    ys = [st['raw_cos'][i1][st['bins'].index(b)] for b in xs]
                    sh = [pb.get(b, {}).get('split_half_cos') for b in xs]
                    keep = [(x, y) for x, y, s in zip(xs, ys, sh) if y is not None and s is not None and s > 0.3]
                    if keep:
                        ax[2].plot([k[0] for k in keep], [k[1] for k in keep], color=COL[wi], marker='.', alpha=0.8)
                ps = pb.get(9, {}).get('pose_share_inP')
                if ps:
                    x = wi + (-0.2 if step == '80000' else 0.2)
                    ax[3].bar(x, ps['rec'], 0.09, color='0.4' if step == '80000' else '0.8')
                    ax[3].bar(x, ps['obs'], 0.09, bottom=ps['rec'], color='#4393c3' if step == '80000' else '#c6dbef')
                    ax[3].bar(x, ps['act'], 0.09, bottom=ps['rec'] + ps['obs'], color='#e08214' if step == '80000' else '#fdb863')
    ax[0].set_xticks(range(len(WORLDS)), SHORT, rotation=45, ha='right')
    ax[0].set_yscale('symlog', linthresh=1e-2)
    ax[0].set_ylabel('separation along Q / initial')
    ax[0].set_title('A  dark: latent pairs (filled, t=20; bar t=1000)\n vs same-class controls (open, t=20)', fontsize=9)
    ax[1].set_xscale('log'); ax[1].set_xlabel('lag since cue (bin start)'); ax[1].set_ylabel('reliable latent energy / lag 1')
    ax[1].set_ylim(0, 1.5)
    ax[1].set_title('B  class-mean latent code by lag (trained; M6 off-scale, unreliable)', fontsize=9)
    ax[2].set_xscale('log'); ax[2].set_xlabel('lag (bin start)'); ax[2].set_ylabel('cos(code at lag 1, code at lag)')
    ax[2].set_title('C  stationarity (bins with split-half > 0.3)', fontsize=9)
    ax[3].set_xticks(range(len(WORLDS)), SHORT, rotation=45, ha='right')
    ax[3].set_ylabel('share of pose-code current (lag 9-16)')
    ax[3].set_title('D  pose current: rec (grey) obs (blue) act (orange)\n left trained, right step 0', fontsize=9)
    for i, (s, c) in enumerate(zip(SHORT, COL)):
        ax[1].plot([], [], color=c, label=s)
    ax[1].legend(fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(os.path.join(out, 'fig_interp.png'), dpi=130)
    print(os.path.join(out, 'fig_interp.png'))


if __name__ == '__main__':
    main(sys.argv[1])
