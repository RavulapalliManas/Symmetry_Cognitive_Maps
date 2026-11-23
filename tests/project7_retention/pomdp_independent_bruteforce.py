"""Independent reconstruction of the filter and the per-latent quantities from the docstrings
of model.py and oracle.py, by dense enumeration of every state and action path. Written on
17 November 2026 by a reviewer who did not read oracle.py's own brute-force test; kept as a
second, separately derived check (test_pomdp_model.py runs it). On 18 November 2026 the rule of
lag_moved changed from a total variation above 1e-9 to a KL above kl_eps; `twin_kl` and the
lags at every threshold were rewritten from that definition, the rest is unchanged.
Peak memory: one joint tensor N * (A N)^T * 8 bytes = 10 * 30^4 * 8 = 65 MB, a few copies.
Usage: python pomdp_independent_bruteforce.py [n_worlds] [first_seed] [lag]
"""
import sys
import numpy as np
from project7_retention.pomdp.model import World, Latent
from project7_retention.pomdp.channels import TableChannel, CategoricalChannel, ActionCategorical
from project7_retention.pomdp import oracle

TOL, EPS = 1e-9, 1e-12
KL_EPS = (0.01, 0.001, 0.1)                           # nats; the first is the primary threshold
LAG =len(sys.argv) > 3 and sys.argv[3] == 'lag'      # lag-heavy worlds, stacked paths, chunk 2


def make_world(seed):
    r = np.random.default_rng([seed, 1])
    N, A = int(r.integers(4, 11)), int(r.integers(2, 4))
    Td = np.zeros((A, N, N))
    for a in range(A):
        for s in range(N):
            k = int(r.integers(1, 4))
            nxt = r.choice(N, size=k, replace=False)
            Td[a, s, nxt] = r.dirichlet(np.ones(k))
        Td[a] /= Td[a].sum(1, keepdims=True)
    pi = r.dirichlet(np.ones(A), size=N)
    for s in range(N):
        if r.random() < 0.3:
            pi[s, r.integers(A)] = 0.0
            if pi[s].sum() == 0:
                pi[s] = 1.0
    pi /= pi.sum(1, keepdims=True)
    start = r.dirichlet(np.ones(N) * 0.7)
    zero = r.random(N) < 0.2
    zero[r.integers(N)] = False
    start[zero] = 0
    start /= start.sum()
    # twin classes of size 1..3
    perm = r.permutation(N)
    base = np.empty(N, int); label = np.empty(N, int)
    i = c = 0
    while i < N:
        m = min(int(r.integers(1, 4)), N - i)
        base[perm[i:i + m]] = c
        label[perm[i:i + m]] = r.permutation(3)[:m]
        i += m; c += 1
    lat = Latent('z', ('u', 'v', 'w'), label, base, 'fixed_per_episode')

    def cat_rows(M, class_const):
        rows = r.dirichlet(np.ones(M), size=N)
        if r.random() < 0.3:                       # zero probabilities
            rows[r.random(rows.shape) < 0.25] = 0
            rows[rows.sum(1) == 0] = 1.0
        rows /= rows.sum(1, keepdims=True)
        if class_const:
            rows = rows[np.array([np.flatnonzero(base == b)[0] for b in base])]
        return rows

    chans = {}
    chans['cA'] = CategoricalChannel('cA', cat_rows(int(r.integers(2, 5)), r.random() < (0.85 if LAG else 0.5)),
                                     predicted=bool(r.random() < 0.3))
    if r.random() < 0.5:
        chans['cB'] = CategoricalChannel('cB', cat_rows(int(r.integers(2, 4)), r.random() < 0.3),
                                         predicted=bool(r.random() < 0.3))
    D = int(r.integers(1, 4))
    mean = r.normal(size=(N, D))
    if r.random() < (0.85 if LAG else 0.4):
        mean = mean[np.array([np.flatnonzero(base == b)[0] for b in base])]
    elif r.random() < 0.3:
        mean[r.integers(N)] = mean[r.integers(N)]
    sigma = float(r.uniform(0.3, 1.5))
    chans['g'] = TableChannel('g', mean, sigma, predicted=True)
    M = int(r.integers(2, 4))
    u = r.random()
    if u < 0.15:
        C = np.eye(A, max(A, M))
    else:
        C = r.dirichlet(np.ones(M), size=A)
        if u < 0.45:
            C[r.random(C.shape) < 0.3] = 0
            C[C.sum(1) == 0] = 1.0
        C /= C.sum(1, keepdims=True)
    ach = {'eff': ActionCategorical('eff', C)}
    pose = np.stack([np.arange(N), np.zeros(N, int), np.zeros(N, int)], 1)
    w = World('rand', dict(seed=seed), tuple(f'a{a}' for a in range(A)), list(Td), start, pose,
              {'z': lat}, chans, ach)
    return w, Td, pi, sigma, mean, C


def sample(seed, j, Td, pi, start, T):
    r = np.random.default_rng([seed, 2, j])
    N, A = pi.shape
    s = r.choice(N, p=start); S = [s]; Ac = []
    for t in range(T):
        a = r.choice(A, p=pi[s]); s = r.choice(N, p=Td[a, s]); Ac.append(a); S.append(s)
    return np.array(S), np.array(Ac)


def path_tensor(start, pi, Td, Ls, las, t):
    """Dense joint over (s0, a0, s1, ..., s_t); Ls[i], las[i] may be None (not conditioned)."""
    X = start.copy()
    if Ls[0] is not None:
        X = X * Ls[0]
    for i in range(t):
        f = pi[:, :, None] * Td.transpose(1, 0, 2)
        if las[i] is not None:
            f = f * las[i][None, :, None]
        if Ls[i + 1] is not None:
            f = f * Ls[i + 1][None, None, :]
        X = X[..., None, None] * f
    return X


def marg(X, N):
    return X.reshape(-1, N).sum(0)


def reset(b, w, base):
    out = b.copy()
    for c in np.unique(base):
        m = base == c
        if m.sum() > 1 and w[m].sum() > 0:
            out[m] = b[m].sum() * w[m] / w[m].sum()
    return out


def tv(a, b):
    return 0.5 * np.abs(a - b).sum()


def twin_kl(b, pred, base):
    """KL(b || q) in nats, summed state by state over the states with b > 0. q keeps the mass b
    has in every twin class and splits it as pred does: q(s) = (mass of b in the class of s)
    x pred(s) / (mass of pred in the class of s)."""
    total = 0.0
    for s in range(len(b)):
        if b[s] > 0:
            mates = [u for u in range(len(b)) if base[u] == base[s]]
            q = sum(b[u] for u in mates) * pred[s] / sum(pred[u] for u in mates)
            total += b[s] * np.log(b[s] / q)
    return total


def pred_means(b, la, pi, Td, O, k):
    f = pi[:, :, None] * Td.transpose(1, 0, 2)
    X = b[:, None, None] * f
    if la is not None:
        X = X * la[None, :, None]
    X = X / X.sum()
    out = []
    for j in range(k):
        out.append(marg(X, len(b)) @ O)
        X = X[..., None, None] * f
    return out


def brute(world, Td, pi, sigma, gmean, C, S, obs, ks=(1, 2)):
    N, A = pi.shape
    T = len(S) - 1
    lat = world.latents['z']
    base, label = lat.base, lat.label
    start = world.start
    Ls = []
    for t in range(T + 1):
        L = np.ones(N)
        for name in sorted(world.channels):
            if name not in obs:
                continue
            o = obs[name][t]
            if name == 'g':
                L = L * np.exp(-((o[None, :] - gmean) ** 2).sum(1) / (2 * sigma ** 2))
            else:
                L = L * world.channels[name].P[:, int(o)]
        Ls.append(L)
    las = [C[:, int(obs['eff'][t])] if 'eff' in obs else None for t in range(T)]
    Olist = [world.channels[n].mean() for n in sorted(world.channels)
             if n in obs and world.channels[n].predicted]
    O = np.hstack(Olist) if Olist else np.zeros((N, 0))
    D = O.shape[1]
    none = [None] * (T + 1)
    out = dict(post=np.zeros((T + 1, 3)), bound=np.zeros(T + 1), maxpost=np.zeros(T + 1),
               lag_moved_eps={e: np.zeros(T + 1, int) for e in KL_EPS},
               lag_discriminating=np.zeros(T + 1, int),
               value={k: np.zeros(T + 1) for k in ks}, kl=np.zeros(T + 1), tvd=np.zeros(T + 1))
    last_m = {e: -1 for e in KL_EPS}
    last_d = -1
    for t in range(T + 1):
        Lpred = Ls[:t] + [None]
        pred = marg(path_tensor(start, pi, Td, Lpred, las, t), N)
        pred = pred / pred.sum()
        b = marg(path_tensor(start, pi, Td, Ls[:t + 1], las, t), N)
        b = b / b.sum()
        p = marg(path_tensor(start, pi, Td, none, none, t), N)
        post = np.array([b[label == k].sum() for k in range(3)])
        out['post'][t] = post
        out['bound'][t] = post[label[S[t]]]
        out['maxpost'][t] = post.max()
        kl = twin_kl(b, pred, base)
        forgot = reset(pred, p, base)
        seen = forgot * Ls[t]; seen = seen / seen.sum()
        tvd = tv(seen, reset(seen, p, base))
        out['kl'][t], out['tvd'][t] = kl, tvd
        for e in KL_EPS:
            if kl > e:
                last_m[e] = t
            out['lag_moved_eps'][e][t] = t - last_m[e] if last_m[e] >= 0 else -1
        if tvd > TOL:
            last_d = t
        out['lag_discriminating'][t] = t - last_d if last_d >= 0 else -1
        br = reset(b, p * Ls[t], base)
        la = las[t] if t < T else None
        if D:
            m1 = pred_means(b, la, pi, Td, O, max(ks))
            m2 = pred_means(br, la, pi, Td, O, max(ks))
            acc = 0.0
            for j in range(max(ks)):
                acc += ((m1[j] - m2[j]) ** 2).sum()
                if j + 1 in ks:
                    out['value'][j + 1][t] = acc / (D * (j + 1))
    pay = out['value'][1] > EPS
    out['next_payoff'] = np.array([next((u for u in range(t, T + 1) if pay[u]), -1)
                                   for t in range(T + 1)])
    out['lag_moved'] = out['lag_moved_eps'][KL_EPS[0]]
    return out


def main():
    n_worlds = int(sys.argv[1]) if len(sys.argv) > 1 else 200
    first = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    moved = [f'lag_moved_eps{e:g}' for e in KL_EPS]
    fields = ['post', 'bound', 'maxpost', 'kl', 'lag_moved', *moved, 'lag_discriminating', 'value1',
              'value2', 'next_payoff']
    worst = {f: (0.0, None) for f in fields}
    mism = []
    stats = dict(paths=0, steps=0, moved_events=0, disc_events=0, lag_differs=0, pay=0, dropped=0,
                 D0=0, lagpos=0)
    edges = sorted(KL_EPS)
    bands = np.zeros(len(edges) + 1, int)       # steps with the KL below, between and above the thresholds
    nearest = np.inf                            # smallest |KL - threshold| over all steps
    for seed in range(first, first + n_worlds):
        world, Td, pi, sigma, gmean, C = make_world(seed)
        r = np.random.default_rng([seed, 3])
        for j in range(3):
            T = 4 if LAG else int(r.integers(2, 5))
            S, Ac = sample(seed, j, Td, pi, world.start, T)
            full = world.observe(S[None], Ac[None], seed=seed, batch=j)
            obs = dict(full)
            for name in list(obs):
                if name != 'cA' and r.random() < 0.15:
                    del obs[name]; stats['dropped'] += 1
            if LAG:      # same result when the path is filtered with two others, chunk 2
                S3 = np.stack([S, *[sample(seed, 10 + i, Td, pi, world.start, T)[0] for i in range(2)]])
                A3 = np.stack([Ac, *[sample(seed, 10 + i, Td, pi, world.start, T)[1] for i in range(2)]])
                o3 = world.observe(S3, A3, seed=seed, batch=100 + j)
                o3 = {k: np.concatenate([obs[k], v[1:]]) for k, v in o3.items() if k in obs}
                r3 = oracle.run(world, pi, S3, o3, ks=(1, 2), chunk=2, kl_eps=KL_EPS)['z']
                res = {k: ({kk: vv[:1] for kk, vv in v.items()} if isinstance(v, dict) else v[:1])
                       for k, v in r3.items() if k != 'kl_eps'}
            else:
                res = oracle.run(world, pi, S[None], obs, ks=(1, 2), kl_eps=KL_EPS)['z']
            bf = brute(world, Td, pi, sigma, gmean, C, S, {k: v[0] for k, v in obs.items()})
            got = dict(post=res['post'][0], bound=res['bound'][0], maxpost=res['maxpost'][0],
                       kl=res['kl'][0],
                       lag_moved=res['lag_moved'][0], lag_discriminating=res['lag_discriminating'][0],
                       value1=res['value'][1][0], value2=res['value'][2][0],
                       next_payoff=res['next_payoff'][0],
                       **{f: res['lag_moved_eps'][e][0] for f, e in zip(moved, KL_EPS)})
            exp = dict(bf, value1=bf['value'][1], value2=bf['value'][2],
                       **{f: bf['lag_moved_eps'][e] for f, e in zip(moved, KL_EPS)})
            bands += np.bincount(np.searchsorted(edges, bf['kl']), minlength=len(bands))
            nearest = min(nearest, np.abs(bf['kl'][:, None] - np.array(edges)).min())
            stats['paths'] += 1; stats['steps'] += T + 1
            stats['moved_events'] += int((bf['lag_moved'] == 0).sum())
            stats['disc_events'] += int((bf['lag_discriminating'] == 0).sum())
            stats['lag_differs'] += int((bf['lag_moved'] != bf['lag_discriminating']).sum())
            stats['lagpos'] += int((bf['lag_moved'] > 0).sum() + (bf['lag_discriminating'] > 0).sum())
            stats['pay'] += int((bf['value'][1] > EPS).sum())
            for f in fields:
                d = np.abs(np.asarray(got[f], float) - np.asarray(exp[f], float))
                if d.max() > worst[f][0]:
                    worst[f] = (float(d.max()), (seed, j))
                if d.max() > 1e-9:
                    mism.append((f, seed, j, T, float(d.max()), np.asarray(got[f]).tolist(),
                                 np.asarray(exp[f]).tolist(), bf['kl'].tolist(), bf['tvd'].tolist()))
    print('worlds', n_worlds, 'first seed', first, 'stats', stats)
    print('steps by KL, bands split at', edges, 'nats:', bands.tolist(), 'of', int(bands.sum()),
          '; smallest |KL - threshold|: %.3e' % nearest)
    print('empty KL bands:', int((bands == 0).sum()))
    for f in fields:
        print(f'{f:20s} max abs diff {worst[f][0]:.3e} at (seed, path) {worst[f][1]}')
    print('mismatches above 1e-9:', len(mism))
    for m in mism[:40]:
        print(m)


if __name__ == '__main__':
    main()
