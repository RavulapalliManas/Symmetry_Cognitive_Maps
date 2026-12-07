"""Ledger section 85 D. Run in robust_20261124/EM/ED: python offline_adaptation.py LANE NLANES OUTDIR"""
import sys
import pandas as pd
from geometry_census import *
lane, nl, out = int(sys.argv[1]), int(sys.argv[2]), Path(sys.argv[3]); out.mkdir(exist_ok=True)
for wn, seed, rd in jobs()[lane::nl]:
    f = out / f'{wn}__s{seed}.json'
    if f.exists(): continue
    cfg, w, I, K, xy, cell, hd = prep(rd); r = I.read; G = graph(cell, xy, K); A, D = G[:2]; c = cell[:, :r].ravel(); rows = []
    half = np.repeat(np.arange(NP) % 2 == 0, r); B_ = [(lo, b) + I.encode(lo, b) for lo, b in I.batches()]
    for step in (0, 80000):
        core = C.load(rd, str(step))[0]; H3 = torch.cat([C.forward(core, x[:, :T], a, b) for lo, b, x, a in B_]); H = H3[:, :r].numpy().reshape(-1, 500).astype(float)
        mu, sd = H.mean(0), H.std(0) + 1e-4; M = tabs((H[half] - mu) / sd, c[half], np.zeros(half.sum(), int), K, 1)[0][:, 0]; idx = np.where(np.isfinite(M).all(1))[0]; M = M[idx]; m2 = (M ** 2).sum(1)[None]
        def dc(a): Z = (a - mu) / sd; d = (Z ** 2).sum(1)[:, None] + m2 - 2 * Z @ M.T; return idx[d.argmin(1)], np.sqrt(np.maximum(d.min(1), 0))
        ow = float(np.median(dc(H[np.random.default_rng(0).choice(np.where(~half)[0], 3000, False)])[1])); n = 100; rng = np.random.default_rng(seed)
        for sg, b in ((.03, 0.), (.03, .1), (.03, .3), (.03, 1.), (.03, 3.)):
            g = torch.Generator().manual_seed(85); h = H3[1::2, 100][:n]; ad = torch.zeros_like(h); q, o = [], []
            for _ in range(200):
                with torch.no_grad(): h, _ = core.rnn.cell(torch.zeros(n, cfg_dim := B_[0][2].shape[-1] + B_[0][3].shape[-1]), sg * torch.randn(n, 500, generator=g) - b * ad, (h, 0))
                ad = ad + (h - ad) / 10; u, e = dc(h.numpy()); q.append(u); o.append(e)
            q, o = np.array(q).T, np.array(o).T; d = D[q[:, :-1], q[:, 1:]]; mv = d > 0; a_, b_ = q[:, :-1][mv], q[:, 1:][mv]
            nu = D[a_, rng.permutation(b_)] if mv.any() else np.array([])
            rows.append(dict(world=wn, seed=seed, step=step, b=b, K=K, distinct=float(np.median([len(np.unique(s)) for s in q])), moved=float(mv.mean()), adj=float((d[mv] <= 1).mean()) if mv.sum() > 20 else np.nan,
                             adj_null=float((nu[nu > 0] <= 1).mean()) if (nu > 0).sum() > 20 else np.nan, off=float(np.median(o) / ow), net20=float(D[q[:, :-20], q[:, 20:]].mean()), visited=float(len(np.unique(q)) / K), revisit2=float((q[:, :-2] == q[:, 2:]).mean())))
    f.write_text(json.dumps(rows)); print(wn, seed, flush=True)
(out / f'DONE_{lane}').touch()
