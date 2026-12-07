"""Ledger section 98, test 2 (exploratory): does the first gradient in the new world predict the fast recurrent change?
Run in robust_20261124/EM/ED: python gradient_modes.py OUTDIR W_CROSS_RUNS W_OWN_RUNS LANE NLANES
Reuses wall_change.py (worlds, anchors, decoder, blind measure; its code above 'S = []' runs unchanged).
For each network, P = step 0 (the parent). G = mean gradient of the k-step prediction loss on the recurrent weights over
the 600 held-out paths of the training world (eval mode: no dropout, no state noise). Gp = G / sqrt(mean per-batch g^2),
the direction of the first RMSprop steps from a fresh optimiser state. dW(s) = recurrent weights at step s minus P.
Measures: overlap of the top-4 left and right singular subspaces (1 = same, chance 4/500 = 0.008); cosine of -G and -Gp
with dW; share of squared norm in the top 4 singular values; and the blind stop of P plus a rank-4 step along -G, -Gp,
a random direction, or dW(245), each scaled to the norm of rank-4 dW(245).
Peak: as wall_change.py (240 MB states per world) plus 12 per-batch gradients of 500 x 500 x 4 B = 12 MB."""
import sys
_src = open(__file__.replace('gradient_modes.py', 'wall_change.py')).read().split('\nS = []\n')[0]
exec(compile(_src, 'wall_change.py', 'exec'))
from project7_retention.training import train as T_
from project7_retention.analysis.features import common as Cm

K4, LATE = 4, 245


def sd_of(rd, step): return torch.load(rd / f'ckpt_{step}.pt', map_location='cpu', weights_only=False)['model']


def core_of(sd):
    core = T_.build_net(147, 5, 5, 500, 0).core; core.load_state_dict(sd, strict=False); return core.eval()


def grads(sd, q):
    core = core_of(sd); g = []
    for lo, b, x, a in q['B']:
        core.zero_grad()
        pred, _, tgt = core(torch.from_numpy(x), torch.from_numpy(a), state=Cm.h0_of(core, len(x), b))
        ((pred - tgt) ** 2).mean().backward(); g.append(core.rnn.cell.weight_hh.grad.detach().clone().double())
    g = torch.stack(g); return g.mean(0), g.pow(2).mean(0).sqrt()


def top(M, k=K4):
    U, S, V = torch.linalg.svd(M); return U[:, :k], S, V[:k].T


def ov(A, B): return float((A.T @ B).pow(2).sum() / A.shape[1])


def blind(core, q, dc, H3):
    out = {}
    for md, An in q['anch'].items():
        p, t, tg, pp, n_, k = map(np.array, zip(*An)); h = H3[p, t]
        seq = [oh(1, tg)] * 4 if md == 'face' else [oh(0, pp), oh(1, tg)] + [oh(1, tg)] * 4
        for ac in seq:
            with torch.no_grad(): h, _ = core.rnn.cell(torch.cat([torch.zeros(len(p), 147), ac], 1), torch.zeros(len(p), 500), (h, 0))
        ds = ((q['xy'][dc(h.numpy())] - q['xy'][q['cell'][p, t]]) * dv[tg]).sum(1)
        for kk in ('barrier', 'outer', 'free'): out[(md, kk)] = float(ds[k == kk].mean())
    return out


NETS = []
for arm, root in (('cross', sys.argv[2]), ('own', sys.argv[3])):
    for cf in sorted(glob.glob(root + '/*/seed_*/config.json')): NETS.append((arm, json.loads(Path(cf).read_text()), Path(cf).parent))
lane, nl = int(sys.argv[4]), int(sys.argv[5]); R, M_ = [], []
gen = torch.Generator().manual_seed(95)
for arm, cfg, rd in NETS[lane::nl]:
    test, seed = cfg['world'], cfg['seed']; q = W[test]; P = sd_of(rd, 0); Wp = P['rnn.cell.weight_hh'].double()
    G, Vs = grads(P, q); Gp = G / (Vs + 1e-12)
    UG, SG, VG = top(-G); UP, SP, VP = top(-Gp)
    base = dict(arm=arm, world=test, seed=seed)
    for s in sorted(int(p.stem[5:]) for p in rd.glob('ckpt_*.pt') if p.stem[5:].isdigit()):
        if s == 0 or s > 2000: continue
        dW = sd_of(rd, s)['rnn.cell.weight_hh'].double() - Wp; UD, SD, VD = top(dW)
        M_.append(dict(base, step=s, dw_norm=float(dW.norm()), dw_top4_share=float((SD[:K4] ** 2).sum() / (SD ** 2).sum()),
                       cos_G=float((-G * dW).sum() / G.norm() / dW.norm()), cos_Gp=float((-Gp * dW).sum() / Gp.norm() / dW.norm()),
                       ovL_G=ov(UG, UD), ovR_G=ov(VG, VD), ovL_Gp=ov(UP, UD), ovR_Gp=ov(VP, VD),
                       G_top4_share=float((SG[:K4] ** 2).sum() / (SG ** 2).sum()), Gp_top4_share=float((SP[:K4] ** 2).sum() / (SP ** 2).sum())))
    dW = sd_of(rd, LATE)['rnn.cell.weight_hh'].double() - Wp; UD, SD, VD = top(dW); r4 = (UD * SD[:K4]) @ VD.T; nrm = r4.norm()
    Rn = torch.randn(500, 500, generator=gen, dtype=torch.float64); UR, SR, VR = top(Rn)
    steps = dict(P=None, dW_r4=r4, G_r4=(UG * SG[:K4]) @ VG.T, Gp_r4=(UP * SP[:K4]) @ VP.T, rand_r4=(UR * SR[:K4]) @ VR.T)
    for name, D in steps.items():
        sd = {k: v.clone() for k, v in P.items()}
        if D is not None: sd['rnn.cell.weight_hh'] = sd['W'] = (Wp + D * (nrm / D.norm())).float()
        core = core_of(sd); H3 = run(core, q); Pa, Pb, dc, acc, err = codes(q, H3); o = blind(core, q, dc, H3)
        for (md, kk), d in o.items(): R.append(dict(base, variant=name, acc=acc, anchor=md, kind=kk, disp=d))
        del core, H3
    print(arm, test, seed, flush=True)
    pd.DataFrame(R).to_csv(OUT / f'gmodes_blind_{lane}.csv', index=False); pd.DataFrame(M_).to_csv(OUT / f'gmodes_align_{lane}.csv', index=False)
