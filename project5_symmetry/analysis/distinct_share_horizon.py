"""Parent recompute: distinct share (odd part under the half-turn, cross-half) of C2 networks with horizon 0, 1, 5 (full and flip), final 80,000. ~300 MB."""
import sys, numpy as np, torch, glob, json
SP = sys.argv[1]; sys.path.insert(0, SP + '/robust/K/K1/scripts'); import k1_lib as L
ar = L.Arena('s2'); P, ACT, H0 = L.simulate(ar, 900, 930021); hf = np.arange(900) % 2; g = ar.g2; res = []
for k in ('T_k0', 'T_k1', 'T_k5'):
    for sig in ('parity', 'full'):
        sh = []
        for s in (20, 21, 22):
            try:
                ck = torch.load(f'{SP}/geom/x/{k}/{sig}/seed_{s}/ckpt.pt', map_location='cpu', weights_only=False); m = ck['model']
                W = (m['rnn.cell.weight_ih'].float(), m['rnn.cell.weight_hh'].float(), m['rnn.cell.bias'].float())
            except Exception as e: print('skip', k, sig, s, repr(e)[:100]); continue
            S = np.zeros((2, ar.N, L.H)); C = np.zeros((2, ar.N))
            for sl, z in L.forward_batches(ar, P, ACT, H0, sig, W, batch=100):
                z = np.asarray(z)
                for b, p in enumerate(range(sl.start, sl.stop)): np.add.at(S[hf[p]], P[p, 20:], z[b, 20:]); np.add.at(C[hf[p]], P[p, 20:], 1)
            M = S / np.maximum(C, 1)[..., None]; ok = (C > 2).all(0); ok &= ok[g]; M -= M[:, ok].mean(1, keepdims=True)
            od = (M - M[:, g]) / 2; cr = lambda A: float((A[0][ok] * A[1][ok]).sum())
            sh.append(cr(od) / cr(M))
        if sh: print(k, sig, 'n', len(sh), ['%.4f' % x for x in sh], flush=True); res.append((k, sig, sh))
json.dump(res, open(SP + '/geom/horizon.json', 'w'))
