"""Ledger section 86, F1. Run in ~/symm/forage_route: python forage_replay.py RUNS OUT.csv [plain|inv|view]
view (ledger section 98, test 4): place is read from the network's own predicted view (output layer), matched to the mean seen next view
of each pose (cell and heading), then read as that pose's cell. vdir needs no place decoder: the distance from the
predicted view to the nearest view seen at each goal; vcal checks on wake states that this distance rises with true distance; need inputs cannot enter except through what the network predicts it will see.
inv (section 86 amendment 4, exploratory rescore): place templates come from an additive fit of wake activity on place and on
each need in 6 quantile bins; the 15 fitted need directions are projected out of templates and queries.
leak: coefficient of need g on decoded distance to goal g, with true distance as covariate, held-out wake states, mean over g;
a decoder that does not read need gives 0.
Peak: 400 windows x 400 steps x 500 x 4 B = 320 MB states per network."""
import os
for v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'): os.environ[v] = '4'
import sys, glob, json
from pathlib import Path
import numpy as np, pandas as pd, torch
torch.set_num_threads(4)
from project7_retention import forage as F
from project7_retention.training import train as T_
from project7_retention.training.bridge import DECODE
NE, BURN, L, SW, SIL = 400, 500, 400, 10, 40


def make(params, seed):
    p = {k: v for k, v in params.items() if k != 'yoked_needs'}; fw, _ = F.from_document(p, '')
    f = Path(f'heldout_{int(fw.P.tau_thirst)}_{seed}.npy')
    if not f.exists(): np.save(f, np.stack([F.simulate(fw, BURN + L, [0x5EED86, seed, j])[BURN:] for j in range(NE)]))
    return fw, np.load(f)


def load(rd, step, zero):
    c = json.loads((rd / 'config.json').read_text()); ck = torch.load(rd / f'ckpt_{step}.pt', map_location='cpu', weights_only=False)
    core = T_.build_net(c['layout']['obs_dim'], c['layout']['act_dim'], c['k'], c['hidden'], 0, rollout_actions='zero' if zero else 'given').core
    core.load_state_dict(ck['model'], strict=False); return core.eval()


def inputs(fw, rec):
    e = F.encode(fw, rec, 8686, 0); x = np.concatenate([e['u8'].astype(np.float32) * np.float32(DECODE), e['extra']], -1)[:, :rec.shape[1] - 1]
    return torch.from_numpy(x), torch.from_numpy(e['act'])


def goals(fw):
    d = fw.geo.dist.astype(float); return np.stack([d[:, fw.patch_cells].min(1), d[:, fw.spout_cells].min(1), d[:, fw.home_cells].min(1)])   # (3, cells)


def directed(pos, gd):           # pos (3, n, k) decoded cell when need g is set -> (n, k)
    out = 0
    for g in range(3): out = out + (np.mean([gd[g][pos[q]] for q in range(3) if q != g], 0) - gd[g][pos[g]])
    return out / 3


INV = len(sys.argv) > 3 and sys.argv[3] == 'inv'
VIEW = len(sys.argv) > 3 and sys.argv[3] == 'view'


def main(runs, out):
    R = []
    for cf in sorted(glob.glob(runs + '/*/*/seed_*/config.json')):
        rd = Path(cf).parent; c = json.loads(Path(cf).read_text())
        if 'forage' not in c: continue
        zero = c.get('rollout_actions', 'given') == 'zero'; fw, rec = make(c['world_params'], 0); gd = goals(fw); cell = fw.geo.cell_of[rec['s'].astype(int)]
        yk = bool(c['world_params'].get('yoked_needs', False)); x, a = inputs(fw, rec); sh = fw.n_patch
        dm = np.stack([gd[g][cell] for g in range(3)]); nd = rec['needs']; post = F.water_ceiling(fw, rec)
        rng = np.random.default_rng(0); half = np.arange(NE) % 2 == 0
        lg = json.loads((rd / 'training_log.json').read_text()); st_, pl = np.array(lg['steps']), np.array(lg['pred_loss'])
        cks = sorted(int(p.stem[5:]) for p in rd.glob('ckpt_*.pt') if p.stem[5:].isdigit()); cks = [k for k in cks if k >= 1000]
        best = min(cks, key=lambda k: pl[(st_ >= .9 * k) & (st_ <= 1.1 * k)].mean())      # lowest training loss, section 86 amendment 2
        for step in dict.fromkeys((0, best, 80000)):
            core = load(rd, step, zero)
            with torch.no_grad(): H = torch.cat([core._forward_main_trajectory(x[i:i + 50], a[i:i + 50], state=torch.zeros(len(x[i:i + 50]), 500) + .015) for i in range(0, NE, 50)])
            hh = H[half][:, 50:].numpy().reshape(-1, 500).astype(float); cc = cell[half][:, 50:L].ravel(); mu, sd = hh.mean(0), hh.std(0); sd = np.where(sd > .01, sd, np.inf)      # units silent in wake do not enter
            n = np.bincount(cc, minlength=fw.geo.n); Zw = np.nan_to_num((hh - mu) / sd, posinf=0, neginf=0); idx = np.where(n >= 20)[0]; Pj = np.eye(500)
            if INV:      # joint fit Z = A[cell] + needs @ B; within-cell demeaning gives B, then project its 3 directions out
                Nr = x[half][:, 50:, 147:150].numpy().reshape(-1, 3).astype(float); qs = [np.quantile(Nr[:, g], np.linspace(0, 1, 7)[1:-1]) for g in range(3)]
                Nw = np.concatenate([np.eye(6)[np.searchsorted(qs[g], Nr[:, g])][:, 1:] for g in range(3)], 1)      # each need in 6 quantile bins, additive
                def cm(V): S = np.zeros((fw.geo.n, V.shape[1])); np.add.at(S, cc, V); return S / np.maximum(n, 1)[:, None]
                B = np.linalg.lstsq(Nw - cm(Nw)[cc], Zw - cm(Zw)[cc], rcond=None)[0]; Q, sv, _ = np.linalg.svd(B.T, full_matrices=False); Q = Q[:, sv > 1e-6 * sv.max()]; Pj = Pj - Q @ Q.T; Zw = Zw - Nw @ B
            M = np.zeros((fw.geo.n, 500)); np.add.at(M, cc, Zw); M = (M[idx] / n[idx, None]) @ Pj; m2 = (M ** 2).sum(1)[None]; del Zw
            def dc(h):
                Z = np.nan_to_num((h.numpy() - mu) / sd, posinf=0, neginf=0) @ Pj; d = (Z ** 2).sum(1)[:, None] + m2 - 2 * Z @ M.T; return idx[d.argmin(1)], np.sqrt(np.maximum(d.min(1), 0))
            if VIEW:     # decode the network's own predicted view against the mean seen view of each place (views only, no need inputs)
                ps = rec['s'][half][:, 51:x.shape[1]].astype(int).ravel(); xv = x[half][:, 51:, :147].numpy().reshape(-1, 147).astype(float)     # seen next view by pose
                npz = np.bincount(ps, minlength=len(fw.geo.cell_of)); Mv = np.zeros((len(npz), 147)); np.add.at(Mv, ps, xv); pz = np.where(npz >= 5)[0]
                Mv = Mv[pz] / npz[pz, None]; mv2 = (Mv ** 2).sum(1)[None]; pc = fw.geo.cell_of[pz]; del xv
                GV = [Mv[np.isin(pc, cs)] for cs in (fw.patch_cells, fw.spout_cells, fw.home_cells)]
                def gview(h):     # (n, 3): distance from the predicted view to the nearest view seen at each goal
                    with torch.no_grad(): Z = core.outlayer(h)[:, :147].double().numpy()
                    return np.stack([np.sqrt(np.maximum((Z ** 2).sum(1)[:, None] + (G_ ** 2).sum(1)[None] - 2 * Z @ G_.T, 0)).min(1) for G_ in GV], 1)
                def dc(h):
                    with torch.no_grad(): Z = core.outlayer(h)[:, :147].double().numpy()
                    d = (Z ** 2).sum(1)[:, None] + mv2 - 2 * Z @ Mv.T; return pc[d.argmin(1)], np.sqrt(np.maximum(d.min(1), 0))
            te = H[~half][:, 50:]; pick = rng.choice(te.shape[0] * te.shape[1], 3000, False); p, o = dc(te.reshape(-1, 500)[pick]); tc = cell[~half][:, 50:L].ravel()[pick]
            base = dict(arm=c['world'], zero=zero, yoked=yk, seed=c['seed'], step=step, best=step == best, lr_scale=c.get('lr_scale', 1.0), acc=float((p == tc).mean()), err=float(fw.geo.dist[p, tc].mean())); ow = float(np.median(o))
            if VIEW:
                from scipy.stats import spearmanr
                gvw = gview(te.reshape(-1, 500)[pick]); base['vcal'] = float(np.mean([spearmanr(gvw[:, g], gd[g][tc])[0] for g in range(3)]))
            ntc = x[~half][:, 50:, 147:150].numpy().reshape(-1, 3)[pick]; base['leak'] = float(np.mean([np.linalg.lstsq(np.c_[ntc[:, g], gd[g][tc], np.ones(len(tc))], gd[g][p], rcond=None)[0][0] for g in range(3)]))
            for kind in ('low', 'high'):
                hi = nd.max(-1) >= fw.P.go; ok = np.zeros((NE, L), bool)
                for t in range(100, L - SW - 1):
                    u = (~hi[:, t] & (rec['mode'][:, t] == F.EXPLORE)) if kind == 'low' else hi[:, t]
                    ok[:, t] = u & (dm[:, :, t].min(0) >= 3) & (dm[:, :, t + SW].min(0) >= 3)
                ok[half] = False; E, Tm = np.where(ok); s = rng.choice(len(E), min(1000, len(E)), False); E, Tm = E[s], Tm[s]; N = len(E)
                pos, off, swap0 = [], [], []
                for g in range(3):
                    h = H[E, Tm]; q = np.full(3, .1, np.float32); q[g] = .9
                    with torch.no_grad():
                        for j in range(1, SW + 1):
                            xx = x[E, Tm + j].clone(); xx[:, 147:150] = torch.from_numpy(q); h, _ = core.rnn.cell(torch.cat([xx, a[E, Tm + j]], 1), torch.zeros(N, 500), (h, 0))
                        P, O, GVs = [], [], []
                        for j in range(SIL + 1):
                            u, e = dc(h); P.append(u); O.append(e)
                            if VIEW: GVs.append(gview(h))
                            h, _ = core.rnn.cell(torch.zeros(N, x.shape[-1] + a.shape[-1]), torch.zeros(N, 500), (h, 0))
                    pos.append(np.array(P).T); off.append(np.array(O).T); swap0.append(np.array(GVs))
                pos = np.array(pos); off = np.array(off); D = directed(pos, gd); d0 = float(D[:, 0].mean()); D = D - D[:, :1]
                r = dict(base, kind=kind, n=N, dir0_raw=d0, start_err=float(fw.geo.dist[pos[0][:, 0], cell[E, Tm + SW]].mean()))
                if VIEW:     # vdir: predicted view nearer goal g under need g than under the other needs (positive = toward), minus step 0
                    V_ = np.array(swap0); Dv = sum(V_[[q for q in range(3) if q != g]][:, :, :, g].mean(0) - V_[g][:, :, g] for g in range(3)) / 3; Dv = Dv - Dv[:1]
                    for k in (5, 10, 20, 40): r |= {f'vdir{k}': float(Dv[k].mean()), f'vdir{k}_se': float(Dv[k].std() / np.sqrt(N))}
                for k in (5, 10, 20, 40): r |= {f'dir{k}': float(D[:, k].mean()), f'dir{k}_se': float(D[:, k].std() / np.sqrt(N)), f'move{k}': float(fw.geo.dist[pos[:, :, 0], pos[:, :, k]].mean()), f'off{k}': float(np.median(off[:, :, k]) / ow)}
                b = post[E, Tm] > .5; sd_ = fw.geo.dist[:, fw.spout_cells]; pw = pos[1][:, 20]; tr, fl = sd_[pw, b.astype(int)], sd_[pw, 1 - b.astype(int)]; mv = tr != fl
                r |= dict(water_true=float((tr < fl)[mv].mean()) if mv.sum() > 20 else np.nan, water_n=int(mv.sum())); R.append(r)
            g_ = torch.Generator().manual_seed(86); h = H[~half][:, 200][:100]; q = []
            for _ in range(200):
                with torch.no_grad(): h, _ = core.rnn.cell(torch.zeros(len(h), x.shape[-1] + a.shape[-1]), .03 * torch.randn(len(h), 500, generator=g_), (h, 0))
                q.append(dc(h))
            o = np.array([k[1] for k in q]).T; q = np.array([k[0] for k in q]).T; d = fw.geo.dist[q[:, :-1], q[:, 1:]]; mv = d > 0
            for z in R[-2:]: z |= dict(sq_distinct=float(np.median([len(np.unique(s)) for s in q])), sq_moved=float(mv.mean()), sq_adj=float((d[mv] <= 1).mean()) if mv.sum() > 20 else np.nan, sq_off=float(np.median(o) / ow))
        if len(R) == 2:      # known answers: shortest path to the goal, and stay
            P0 = cell[E, Tm + SW]; pl = []
            for g in range(3):
                w = [P0]
                for _ in range(SIL):
                    cur = w[-1]; nb = (fw.geo.dist[cur] == 1) | (np.arange(fw.geo.n)[None] == cur[:, None]); w.append(np.where(nb, gd[g][None], 99).argmin(1))
                pl.append(np.array(w).T)
            D = directed(np.array(pl), gd); print('planted path', D[:, [0, 5, 10, 20]].mean(0), 'planted stay', directed(np.array([np.array(pl)[0] * 0 + P0[:, None]] * 3), gd).mean(), flush=True)
        print(c['world'], zero, c['seed'], {k: round(v, 2) for k, v in R[-2].items() if k in ('acc', 'dir10', 'move10', 'off10')}, flush=True); pd.DataFrame(R).to_csv(out, index=False)


if __name__ == '__main__': main(sys.argv[1], sys.argv[2])
