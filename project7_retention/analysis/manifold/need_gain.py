"""Ledger section 85 E. Run in ~/symm/repo on cpu-angad: python -m project7_retention.analysis.manifold.need_gain OUT (or by path).
Held-out gain (bits) from the need state about the place k steps ahead given pose (count models, add-0.1 backoff). 400 episodes."""
import sys, json
import numpy as np
sys.path.insert(0, '/home/manasvenkatasairavulapalli/symm/repo')
from project7_retention import forage as F
root = '/home/manasvenkatasairavulapalli/symm/results/project7/part4_20261120/stores/'
R = {}
for st in ('shift_tau600', 'not_driven', 'base'):
    S = np.load(root + st + '/episodes_000000.npy', mmap_mode='r'); E = np.array(S[:400, 500:])
    P = F.params_of(json.load(open('/home/manasvenkatasairavulapalli/symm/repo/project7_retention/predictions/N7.json'))['entries']['N7_tau600']['document']['params'] if 0 else {})
    fw = F.ForageWorld(P); cell = fw.geo.cell_of[E['s'].astype(int)]; nc = fw.geo.n; s = E['s'].astype(int); ns = fw.N
    nd = E['needs']; top = nd.argmax(-1); need = np.where(nd.max(-1) >= P.go, top + 1, 0)           # 0 none above threshold
    shuf = need[np.random.default_rng(0).permutation(len(need))]
    tr = np.arange(len(E)) % 2 == 0
    for k in (1, 5, 10, 20, 40):
        a, y = s[:, :-k], cell[:, k:]
        def ll(ctx, nctx):
            n = np.zeros((nctx, nc)); np.add.at(n, (ctx[tr].ravel(), y[tr].ravel()), 1)
            b = np.zeros((ns, nc)); np.add.at(b, (a[tr].ravel(), y[tr].ravel()), 1); m = b.sum(0) + .1; m /= m.sum(); bb = (b + 5 * m) / (b.sum(1, keepdims=True) + 5)
            c_, a_, y_ = ctx[~tr].ravel(), a[~tr].ravel(), y[~tr].ravel(); tot = n.sum(1)
            base = bb[a_, y_]; return np.log2(base).mean(), np.log2((n[c_, y_] + 20 * base) / (tot[c_] + 20)).mean()
        b0, b1 = ll(a * 4 + need[:, :-k], ns * 4); _, b2 = ll(a * 4 + shuf[:, :-k], ns * 4); md = E['mode'][:, :-k].astype(int) * 4 + E['target'][:, :-k] + 1; _, b3 = ll(a * 20 + np.clip(md, 0, 19), ns * 20)
        R[f'{st}_{k}'] = dict(entropy_pose=-b0, gain_need=b1 - b0, gain_shuffled=b2 - b0, gain_mode=b3 - b0)
    # with actions: deterministic
    x = s[:, 0].copy(); ok = True
    for t in range(s.shape[1] - 1): x = fw.nxt[E['a'][:, t].astype(int), x]; ok &= bool((x == s[:, t + 1]).all())
    R[st + '_actions_determine_pose'] = ok
json.dump(R, open(sys.argv[1], 'w'), indent=1); print(json.dumps(R, indent=0))
