"""Prepare every trajectory session of the deposit once: visits, time since entry, local state per sample, spikes by sample.

    python -I prep.py --raw DIR --out DIR     one npz per session and layout, plus prep.csv (counts)
Frozen choices: MIN_GAP_S, SPEED, bins and zones (frozen.json is written by plant.py from this module's constants).
A spike is kept if its earliest and latest feasible samples lie in one visit; it is placed at the sample half way. Cells
with more than 5% unmatched spikes are dropped. Place cells: harland_partner.is_place_cell on the same session.
Peak memory: one session (rats.py), under 0.5 GB."""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from project5_symmetry.analysis import harland_partner as HP  # noqa: E402
from project7_retention.analysis.animal_retention import rats as R  # noqa: E402

MIN_GAP_S = 1.0                       # an exit shorter than this does not restart the clock
SPEED = 3.0                           # cm/s
NU, NV = 6, 7                         # 6 x 6 cm position bins
EDGES = (0.0, 1.5, 3.0, 6.0, 12.0, 1e9)    # s since entry
NDIR = 4
MAX_UNMATCHED = 0.05


def kinematics(s, half=10):
    """Local velocity (cm/s) over +/- half samples inside one visit (NaN at visit ends is replaced by one-sided)."""
    T = len(s['col']); V = np.full((T, 2), np.nan)
    vid, Vs = R.visits(s['col'], MIN_GAP_S)
    tau = np.full(T, np.nan); texit = np.full(T, np.nan)
    for i, (c, a, b) in enumerate(Vs):
        m = np.flatnonzero(vid == i)
        tau[m] = (m - a) * R.DT; texit[m] = (b - m) * R.DT
        p = s['loc'][m]
        lo = np.maximum(np.arange(len(m)) - half, 0); hi = np.minimum(np.arange(len(m)) + half, len(m) - 1)
        dt = (m[hi] - m[lo]) * R.DT
        V[m] = (p[hi] - p[lo]) / np.maximum(dt, R.DT)[:, None]
    return vid, Vs, tau, texit, V


def prepare(s, place):
    vid, Vs, tau, texit, vel = kinematics(s)
    sp = np.hypot(vel[:, 0], vel[:, 1])
    inside = vid >= 0
    u = np.clip((s['loc'][:, 0] / HP.BOX_W * NU), 0, NU - 1e-6); v = np.clip((s['loc'][:, 1] / HP.BOX_H * NV), 0, NV - 1e-6)
    pb = np.where(inside, np.nan_to_num(u).astype(int) * NV + np.nan_to_num(v).astype(int), -1)
    ang = np.degrees(np.arctan2(vel[:, 1], vel[:, 0])) % 360
    dq = np.where(inside, ((np.nan_to_num(ang) + 45) // 90).astype(int) % 4, -1)      # 0 east, 1 inward (+v), 2 west, 3 toward the door
    tb = np.where(inside, np.digitize(np.nan_to_num(tau), EDGES) - 1, -1)
    ok = inside & (sp >= SPEED)
    sc, st, n_kept, drop = [], [], [], []
    keep_cells = []
    n_in, n_cross = 0, 0
    for j, (lo, hi) in enumerate(s['spikes']):
        frac = s['stats'][j]['unmatched'] / max(s['stats'][j]['n'], 1)
        if frac > MAX_UNMATCHED:
            drop.append(s['cells'][j]); continue
        a = inside[lo]
        same = a & (vid[lo] == vid[hi])
        n_in += int(a.sum()); n_cross += int((a & ~same).sum())
        mid = (lo[same] + hi[same]) // 2
        good = vid[mid] == vid[lo[same]]                   # the midpoint may fall in a short exit
        mid = np.where(good, mid, lo[same])
        st.append(mid); sc.append(np.full(len(mid), len(keep_cells))); keep_cells.append(j)
    st = np.concatenate(st); sc = np.concatenate(sc)
    ids = [s['cells'][j] for j in keep_cells]
    amb = np.concatenate([(s['spikes'][j][1] - s['spikes'][j][0]) for j in keep_cells]) * R.DT
    return dict(vid=vid.astype(np.int16), comp=np.array([v[0] for v in Vs]), t0=np.array([v[1] for v in Vs]), t1=np.array([v[2] for v in Vs]), tau=tau.astype(np.float32), texit=texit.astype(np.float32),
                pos=pb.astype(np.int16), dirq=dq.astype(np.int8), tb=tb.astype(np.int8), ok=ok, speed=sp.astype(np.float32), loc=s['loc'].astype(np.float32),
                ang=ang.astype(np.float32), spk_t=st.astype(np.int32), spk_c=sc.astype(np.int16), cells=np.array(ids), place=np.array([i in place for i in ids]),
                n_dropped=len(drop), n_spikes_in=n_in, n_spikes_cross=n_cross, amb02=float(np.mean(amb < 0.2)), amb1=float(np.mean(amb < 1.0)), dup=s['dup'], cost=s['cost'])


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--raw', required=True); ap.add_argument('--out', required=True)
    a = ap.parse_args(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    rows = []
    for rat, date, cfg, cells in HP.list_traj_sessions(a.raw):
        blk = HP.load_traj_block(rat, date, cfg, cells)
        place = {c['cell'] for c in blk['cells'] if HP.is_place_cell(c, 'traj')}
        s = R.load_session(rat, date, cfg, cells)
        d = prepare(s, place)
        alt = [R.align(s['raw'], R.door_flags(s['raw'], s['centres'], s['theta'], s['boxes']), **kw)[0] for kw in (dict(pen=1.0), dict(s_px=1.0), dict(s_px=2.0))]
        ref = s['col']; agree = []
        def bycol(col):
            vid, Vs = R.visits(col, MIN_GAP_S); t = np.full(len(col), np.nan)
            for i, (c, x, y) in enumerate(Vs):
                m = np.flatnonzero(vid == i); t[m] = (m - x) * R.DT
            return np.concatenate([t[col == c] for c in range(4)])
        t_ref = bycol(ref)
        agree = [float(np.mean(np.abs(bycol(c) - t_ref) < 0.5)) for c in alt]
        np.savez_compressed(out / f'{rat}_{date}_{cfg}.npz', rat=rat, date=date, cfg=cfg, **d)
        dur = (d['t1'] - d['t0']) * R.DT
        rows.append(dict(rat=rat, date=date, cfg=cfg, cells=len(cells), dropped=d['n_dropped'], place=int(d['place'].sum()), visits=len(dur), dur_med=float(np.median(dur)), dur_p90=float(np.percentile(dur, 90)),
                         spikes_in=d['n_spikes_in'], spikes_cross_visit=d['n_spikes_cross'], amb02=d['amb02'], amb1=d['amb1'], agree_pen1=agree[0], agree_s1=agree[1], agree_s2=agree[2], dup=d['dup'],
                         **{f'sec_bin{b}': float((d['ok'] & (d['tb'] == b)).sum() * R.DT) for b in range(len(EDGES) - 1)}))
        print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in rows[-1].items()}, flush=True)
    with open(out / 'prep.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


if __name__ == '__main__':
    main()
