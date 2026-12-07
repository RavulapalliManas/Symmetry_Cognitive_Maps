"""Parent: is the odd (distinct) part of the C2 code just the heading input, or a position-dependent one? odd(x,h) = heading part mean over x + rest. Cross-half products."""
import sys, numpy as np, torch, json
SP = sys.argv[1]; sys.path.insert(0, SP + '/robust/K/K1/scripts'); import k1_lib as L
ar = L.Arena('s2'); P, ACT, H0 = L.simulate(ar, 900, 930021); hf = np.arange(900) % 2; g = ar.g2; hd = ar.S[:, 2]
def codes(W, sig):
    S = np.zeros((2, ar.N, L.H)); C = np.zeros((2, ar.N))
    for sl, z in L.forward_batches(ar, P, ACT, H0, sig, W, batch=100):
        z = np.asarray(z)
        for b, p in enumerate(range(sl.start, sl.stop)): np.add.at(S[hf[p]], P[p, 20:], z[b, 20:]); np.add.at(C[hf[p]], P[p, 20:], 1)
    M = S / np.maximum(C, 1)[..., None]; ok = (C > 2).all(0); ok &= ok[g]; M -= M[:, ok].mean(1, keepdims=True); return M, ok
def parts(M, ok):
    od = (M - M[:, g]) / 2; cr = lambda A, B: float((A[ok] * B[ok]).sum())
    tot = cr(M[0], M[1]); o = cr(od[0], od[1])
    hp = np.zeros_like(od)
    for h in range(4):
        k = ok & (hd == h)
        hp[:, k] = od[:, k].mean(1, keepdims=True)
    hpart = cr(hp[0], hp[1]); rest = cr(od[0] - hp[0], od[1] - hp[1])
    # position-only odd component (mean over headings at a cell)
    cell = ar.cell; pp = np.zeros_like(od)
    for c in np.unique(cell):
        k = ok & (cell == c)
        if k.any(): pp[:, k] = od[:, k].mean(1, keepdims=True)
    ppart = cr(pp[0], pp[1])
    return dict(share=o / tot, heading_only=hpart / tot, rest=rest / tot, position_only=ppart / tot)
for kind, sig in (('trained', 'full'), ('trained', 'parity'), ('step0', 'full'), ('step0', 'parity')):
    for s in range(3):
        W = L.load_weights(f'{L.ROOT}/ckpt/s2/{sig}/seed_{s:02d}/ckpt_final.pt', sig, 's2')[0] if kind == 'trained' else L.step0_weights('s2', sig, s)
        print(kind, sig, s, {k: round(v, 4) for k, v in parts(*codes(W, sig)).items()}, flush=True)
for k in ('T_k1', 'T_k5'):
    for sig in ('full', 'parity'):
        ck = torch.load(f'{SP}/geom/x/{k}/{sig}/seed_20/ckpt.pt', map_location='cpu', weights_only=False)['model']
        print(k, sig, {a: round(v, 4) for a, v in parts(*codes((ck['rnn.cell.weight_ih'].float(), ck['rnn.cell.weight_hh'].float(), ck['rnn.cell.bias'].float()), sig)).items()}, flush=True)
