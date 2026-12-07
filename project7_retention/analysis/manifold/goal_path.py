"""Ledger section 98 (register tests), follow-up: is the need-conditioned goal-view expectation a path or a direct bias?
Run in ~/symm/forage_route: python goal_path.py RUNS OUT.csv
Rings: places grouped by graph distance d to goal g (d = 0..8). For each silent step k and ring d, the need-specific pull
P[d, k] = mean over anchors and goals of (distance of the predicted view to the nearest view seen in ring d under the other
needs) minus (the same under need g), minus its value at the swap step. A path toward the goal pulls the far rings first and
the goal ring later: the ring of peak pull falls with k. A direct bias pulls ring 0 from the start: the peak stays at d = 0.
Known answers, built on the same templates: planted path (predicted view = mean seen view of the place reached by walking
the shortest path from the start, one place per step; other needs stay) and planted bias (view blended from the start view
toward the goal view with the same time course; other needs stay). Route measure (added after the ring measure failed its known answers): the same pull toward the j-th place on the start's own
shortest route to the needed goal; a path moves the peak outward along the route (slope near 1 place per step), a bias does not.
Summary: peak ring over steps 1-15, its slope on k,
and the share of pull at intermediate rings (2-4) against ring 0 at steps 3-8.
Peak: 400 windows x 400 steps x 500 x 4 B = 320 MB states per network (as forage_replay.py)."""
import sys, json, glob
from pathlib import Path
import numpy as np, pandas as pd, torch
sys.argv = sys.argv[:3]
import forage_replay as fr
from project7_retention import forage as F

DMAX, KS = 8, 41


def rings(Z, Mv, pc, gd):                 # (3, n, DMAX+1): distance of each view to the nearest template in each ring of each goal
    d = np.sqrt(np.maximum((Z ** 2).sum(1)[:, None] + (Mv ** 2).sum(1)[None] - 2 * Z @ Mv.T, 0))
    out = np.full((3, len(Z), DMAX + 1), np.nan)
    for g in range(3):
        for r in range(DMAX + 1):
            m = gd[g][pc] == r
            if m.any(): out[g, :, r] = d[:, m].min(1)
    return out


def pull(seqs, Mv, pc, gd):                # seqs[q][k] = (n, 147) predicted views under need q -> P (DMAX+1, KS)
    R = {q: np.stack([rings(seqs[q][k], Mv, pc, gd) for k in range(KS)]) for q in range(3)}      # (KS, 3 goals, n, rings)
    P = sum(np.nanmean(np.mean([R[q][:, g] for q in range(3) if q != g], 0) - R[g][:, g], 1) for g in range(3)) / 3
    return (P - P[:1]).T


JR = 8


def routes(P0, fw, gd):                    # (3, n, JR) places on the shortest route from P0 to each goal, step j = 1..JR (stays at the goal)
    out = np.zeros((3, len(P0), JR), int)
    for g in range(3):
        cur = P0.copy()
        for j in range(JR):
            nb = (fw.geo.dist[cur] == 1) | (np.arange(fw.geo.n)[None] == cur[:, None]); cur = np.where(nb, gd[g][None], 99).argmin(1); out[g, :, j] = cur
    return out


def route_pull(seqs, Cv, rt):              # (JR, KS): pull toward the j-th route place of the needed goal, minus step 0
    P = 0
    for g in range(3):
        T_ = np.nan_to_num(Cv[rt[g]])                                                    # (n, JR, 147)
        dist = {q: np.stack([np.linalg.norm(seqs[q][k][:, None] - T_, axis=2) for k in range(KS)]) for q in range(3)}   # (KS, n, JR)
        P = P + (np.mean([dist[q] for q in range(3) if q != g], 0) - dist[g]).mean(1)
    P = P / 3; return (P - P[:1]).T


def rsummary(P):
    k = np.arange(1, 16); pk = np.argmax(P[:, 1:16], 0) + 1
    return dict(route_peak_mean=float(pk.mean()), route_peak_slope=float(np.polyfit(k, pk, 1)[0]) if np.ptp(pk) > 0 else 0.0,
                route_peak_k2=int(pk[1]), route_peak_k5=int(pk[4]), route_peak_k10=int(pk[9]),
                route_near_over_far_k3=float(P[1, 3] / P[-1, 3]) if P[-1, 3] > 0 else np.nan)


def summary(P):
    k = np.arange(1, 16); pk = np.nanargmax(P[:, 1:16], 0)
    slope = float(np.polyfit(k, pk, 1)[0]) if np.ptp(pk) > 0 else 0.0
    mid = np.nanmean(P[2:5, 3:9]); zero = np.nanmean(P[0, 3:9])
    return dict(peak_ring_mean=float(pk.mean()), peak_ring_slope=slope, peak_first=int(pk[0]), peak_last=int(pk[-1]),
                mid_over_zero=float(mid / zero) if zero > 0 else np.nan, pull_ring0_k10=float(P[0, 10]), pull_max_k10=float(np.nanmax(P[:, 10])))


def main(runs, out):
    rows = []
    for cf in sorted(glob.glob(runs + '/*/*/seed_*/config.json')):
        rd = Path(cf).parent; c = json.loads(Path(cf).read_text())
        fw, rec = fr.make(c['world_params'], 0); gd = fr.goals(fw); cell = fw.geo.cell_of[rec['s'].astype(int)]
        x, a = fr.inputs(fw, rec); half = np.arange(fr.NE) % 2 == 0; rng = np.random.default_rng(0)
        ps = rec['s'][half][:, 51:x.shape[1]].astype(int).ravel(); xv = x[half][:, 51:, :147].numpy().reshape(-1, 147).astype(float)
        npz = np.bincount(ps, minlength=len(fw.geo.cell_of)); Mv = np.zeros((len(npz), 147)); np.add.at(Mv, ps, xv); pz = np.where(npz >= 5)[0]
        Mv = Mv[pz] / npz[pz, None]; pc = fw.geo.cell_of[pz]; del xv
        Cv = np.stack([Mv[pc == q].mean(0) if (pc == q).any() else np.full(147, np.nan) for q in range(fw.geo.n)])    # mean view of each place
        lg = json.loads((rd / 'training_log.json').read_text()); st_, pl = np.array(lg['steps']), np.array(lg['pred_loss'])
        cks = [k for k in sorted(int(p.stem[5:]) for p in rd.glob('ckpt_*.pt') if p.stem[5:].isdigit()) if k >= 1000]
        best = min(cks, key=lambda k: pl[(st_ >= .9 * k) & (st_ <= 1.1 * k)].mean())
        dm = np.stack([gd[g][cell] for g in range(3)]); hi = rec['needs'].max(-1) >= fw.P.go; ok = np.zeros((fr.NE, fr.L), bool)
        for t in range(100, fr.L - fr.SW - 1): ok[:, t] = hi[:, t] & (dm[:, :, t].min(0) >= 3) & (dm[:, :, t + fr.SW].min(0) >= 3)
        ok[half] = False; E, Tm = np.where(ok); s = rng.choice(len(E), min(600, len(E)), False); E, Tm = E[s], Tm[s]; N = len(E)
        base = dict(arm=c['world'], zero=c.get('rollout_actions', 'given') == 'zero', seed=c['seed'], best=best)
        if not rows:                                       # known answers, once (same world for every network)
            P0 = cell[E, Tm + fr.SW]; start = np.nan_to_num(Cv[P0]); RT = routes(P0, fw, gd)
            for kind in ('planted_path', 'planted_bias'):
                seqs = {}                          # under need q the view moves toward goal q
                for q in range(3):
                    w, V = [P0], []
                    for k in range(KS):
                        if kind == 'planted_path':
                            if k > 0:
                                cur = w[-1]; nb = (fw.geo.dist[cur] == 1) | (np.arange(fw.geo.n)[None] == cur[:, None]); w.append(np.where(nb, gd[q][None], 99).argmin(1))
                            V.append(np.nan_to_num(Cv[w[-1]]))
                        else:
                            goalv = np.nan_to_num(Cv[np.array([fw.patch_cells, fw.spout_cells, fw.home_cells][q])].mean(0))
                            lam = min(1.0, k / 10); V.append((1 - lam) * start + lam * goalv[None])
                    seqs[q] = V
                Pk = pull(seqs, Mv, pc, gd); rows.append(dict(arm=kind, zero=np.nan, seed=-1, best=-1, ck='known', **summary(Pk), **rsummary(route_pull(seqs, Cv, RT)),
                                                              **{f'P_d{d}_k{k}': Pk[d, k] for d in range(DMAX + 1) for k in (2, 5, 10, 20)}))
                print(kind, {k_: round(v, 3) for k_, v in rows[-1].items() if k_.startswith(('peak', 'route')) or k_ == 'mid_over_zero'}, flush=True)
        for ck in (0, best):
            core = fr.load(rd, ck, base['zero'])
            with torch.no_grad(): H = torch.cat([core._forward_main_trajectory(x[i:i + 50], a[i:i + 50], state=torch.zeros(len(x[i:i + 50]), 500) + .015) for i in range(0, fr.NE, 50)])
            seqs = {}
            for q in range(3):
                h = H[E, Tm]; nq = np.full(3, .1, np.float32); nq[q] = .9; V = []
                with torch.no_grad():
                    for j in range(1, fr.SW + 1):
                        xx = x[E, Tm + j].clone(); xx[:, 147:150] = torch.from_numpy(nq); h, _ = core.rnn.cell(torch.cat([xx, a[E, Tm + j]], 1), torch.zeros(N, 500), (h, 0))
                    for k in range(KS):
                        V.append(core.outlayer(h)[:, :147].double().numpy()); h, _ = core.rnn.cell(torch.zeros(N, x.shape[-1] + a.shape[-1]), torch.zeros(N, 500), (h, 0))
                seqs[q] = V
            Pk = pull(seqs, Mv, pc, gd)
            Rk = route_pull(seqs, Cv, routes(cell[E, Tm + fr.SW], fw, gd))
            rows.append(dict(base, ck='untrained' if ck == 0 else 'best', **summary(Pk), **rsummary(Rk), **{f'R_j{j + 1}_k{k}': Rk[j, k] for j in range(JR) for k in (2, 5, 10)}, **{f'P_d{d}_k{k}': Pk[d, k] for d in range(DMAX + 1) for k in (2, 5, 10, 20)}))
            print(base['arm'], base['seed'], rows[-1]['ck'], {k_: round(v, 3) for k_, v in rows[-1].items() if k_.startswith(('peak', 'route')) or k_ in ('mid_over_zero', 'pull_ring0_k10')}, flush=True)
            del H, core
        pd.DataFrame(rows).to_csv(out, index=False)


if __name__ == '__main__': main(sys.argv[1], sys.argv[2])
