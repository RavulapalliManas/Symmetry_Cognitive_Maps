"""Parent: half-turn member decoded from the state, whole paths held out, all orbits seen (path-only), logistic C=0.01, 1,200 fresh paths, steps 10..190 by 10. Peak 60 MB per network."""
import sys, numpy as np, json, os
SP = sys.argv[1]; sys.path.insert(0, SP + '/robust/K/K1/scripts'); import k1_lib as L
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
def ckpt(cond, sig, s):
    for r in (f'{L.ROOT}/ckpt/{cond}/{sig}/seed_{s:02d}/ckpt_final.pt', f'{L.ROOT}/ckpt_c1/{sig}/seed_{s:02d}/ckpt_final.pt', f'{SP}/geom/ck/{cond}/{sig}/seed_{s:02d}/ckpt_final.pt'):
        if os.path.exists(r) and (cond != 's1' or 'ckpt_c1' in r or '/ck/s1' in r): return r
out = []
for cond, sig, n in (('s1', 'axis', 10), ('s1', 'const', 10), ('s1', 'parity', 10), ('s1', 'full', 10), ('s2', 'parity', 10), ('s2', 'full', 10), ('s4', 'parity', 8), ('s4', 'full', 8)):
    ar = L.Arena(cond); P, ACT, H0 = L.simulate(ar, 1200, 930011); tt = np.arange(10, 200, 10); pid = np.repeat(np.arange(1200), len(tt))
    ps = P[:, tt].ravel(); y = ar.mem2[ps]; tr, te = pid < 600, pid >= 600
    # exact input limit on the test rows: majority member within (view, heading signal) over all poses, uniform pose weights
    sg = L.MAT[sig].T[ar.S[:, 2]]; key = np.array([hash((int(ar.obs_id[i]), tuple(np.round(sg[i], 3)))) for i in range(ar.N)])
    lim = {}
    for k in np.unique(key): m = key == k; lim[k] = max((ar.mem2[m] == 0).mean(), (ar.mem2[m] == 1).mean())
    il = np.mean([lim[key[p]] for p in ps])
    for kind in ('trained',):
        for s in (range(n) if cond != 's4' else [0, 1, 2, 3, 6, 7, 8, 9]):
            f = ckpt(cond, sig, s)
            if f is None: print('missing', cond, sig, s); continue
            W = L.load_weights(f, sig, cond)[0]
            Z = [np.asarray(z)[:, tt].copy() for sl, z in L.forward_batches(ar, P, ACT, H0, sig, W, batch=100)]
            Z = np.concatenate(Z).reshape(-1, L.H); sc = StandardScaler().fit(Z[tr]); m = LogisticRegression(C=.01, max_iter=400).fit(sc.transform(Z[tr]), y[tr])
            acc = float((m.predict(sc.transform(Z[te])) == y[te]).mean())
            yy = (m.predict(sc.transform(Z[te])) == y[te]); u = ar.obs_id[ps[te]]; amb = np.array([lim[key[p]] < 1 - 1e-9 for p in ps[te]])
            out.append(dict(cond=cond, sig=sig, seed=s, acc=acc, input_limit=float(il), acc_amb=float(yy[amb].mean()), frac_amb=float(amb.mean())))
    r = [o for o in out if o['cond'] == cond and o['sig'] == sig]
    a = np.array([o['acc'] for o in r]); print(cond, sig, len(r), 'acc %.4f [%.4f, %.4f]' % (a.mean(), a.min(), a.max()), 'input %.4f' % il, 'share %.3f' % ((a - il) / (1 - il)).mean(), 'amb frac %.3f acc %.4f' % (np.mean([o['frac_amb'] for o in r]), np.mean([o['acc_amb'] for o in r])), flush=True)
json.dump(out, open(SP + '/geom/gap_all.json', 'w'))
