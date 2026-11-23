"""Derived relevant distinctions (master spec Part 3.3, experiment L2): a partition of hidden
states that is computed from the world and the policy, not chosen by hand.

    derive(world, probs, T, m)       aliased pairs, predictive distinctness h, bisimulation classes
    derived_latent(d)                the partition as a registry entry the oracle can filter
    trace(world, probs, states, obs, specs, onsets)
                                     per-step bound, information, both retrospective lags,
                                     information field and policy leakage, by one exact filter

Definitions. N states, policy probabilities pi(a | s), P = sum_a diag(pi(., a)) T_a.

  label        The emission code of a state: states with equal `mean()` rows in every predicted
               channel (`predicted=True`) share a code. Every channel of the package has state-
               independent noise (Gaussian of fixed sigma, or a symbol table whose row is the
               mean), so equal means are equal emission distributions. Input-only channels (cue,
               head direction) are left out; `include_inputs=True` gives the variant with them.
  aliased, m   Two reachable states are aliased at window m when the distribution of the last m
               observations given the state is equal. m = 1: equal means in every state channel
               (all inputs, predicted or not). m > 1: the window holds the m state-channel codes
               and the m - 1 efference symbols between them (`window_code`). The backward kernel
               uses the time-averaged state marginal over a path of T steps,
               q(u, a | s) ∝ pbar(u) pi(a | u) T_a(u, s), pbar = mean_{t < T} p_t, p_t the marginal
               with no observations. This is an approximation of the time average of the exact
               window distribution, which differs for paths shorter than the mixing time. Windows
               are full: the first m - 1 steps of a path are not modelled.
  h            For an aliased pair, the first step h >= 1 at which the distributions of the
               predicted observation h steps ahead, e_s P^h Λ and e_s' P^h Λ (Λ: one-hot codes),
               differ. Tested on N_PROJ random projections, z_h = P^h y, y uniform in [0, 1) per
               code: a pair differs at h when max |z_h(s) - z_h(s')| > eps. A difference δ in
               probability is detected when δ |Δy| > eps; equal distributions give equal z up to
               rounding (1e-15). -1: no difference through H_MAX (predictively equivalent).
  bisimulation Probabilistic bisimulation (Larsen and Skou 1991) of the chain P with state
               labels `label`. Round 0: blocks of equal label. Round r: two states share a block
               when they share a block at round r - 1 and send equal mass (rounded to multiples
               of eps) into every block of round r - 1. `labelled=True` is the action-labelled
               version: equal mass pi(a | s) T_a(s, .) into every block, per action. A pair in one
               block at round r has equal observation distributions at every step <= r, so the
               round r at which it splits satisfies r <= h; the converse fails (bisimulation is
               finer than equality of per-step distributions), and the pairs with r finite and h
               = -1 are counted.
  derived partition
               The bisimulation blocks at the last round (refinement stopped, or H_MAX), restricted
               to the relevant states: states in at least one aliased pair with finite h.

Why the derived lags are retrospective. The derived latent pairs states that are aliased now
(its twin classes are the alias groups). Inside an alias group every input channel has the same
likelihood, so the forward lags of oracle.run (a KL or a total variation inside the twin class
at the step of the observation) are -1 at every step. The information about which aliased state
is true arrives earlier, at states outside the group. The class at step t is therefore scored
retrospectively: an observation at t' <= t is an event for step t when it changes the posterior
on the class of s_t inside the alias group of s_t, computed from the whole history to t.

  primary      (lag_moved) the observation at t' moved the belief about the class the agent is in
               at t: b_t' and pred_t' = the belief before o_t', each propagated to t with the
               efference observations only (open loop) and restricted to the alias group of s_t,
               give class posteriors whose KL exceeds KL_EVENT nats. For a latent whose twins
               persist (side) this is the forward rule of oracle.run, as long as the information
               survives the open-loop propagation. A counterfactual that removes o_t' from the
               whole history was tried first and rejected: with redundant views (the junction
               seen on several steps) removing any one view changes nothing, and it found an
               event at 97 of 1,131 onsets of `side` in the translated rooms against 913 for
               the forward rule.
  secondary    (lag_discriminating) for an observer that forgot everything at t': two filters
               started at t' from p_t' L_t' and from p_t' and run on the same later observations;
               the total variation between their posteriors on c_t exceeds TV_TOL.
  lag          t minus the latest event origin t'; -1 with no event; -2 when no event is found
               and an unconverged filter of this path was dropped at the D_MAX look-back, so the
               lag may exceed D_MAX (censored).
The open-loop rows of the last D_MAX origins are kept. A forgot pair is dropped once its two
filters agree (L1 < CONVERGED); afterwards both receive the same observations and stay equal.
The same rule applied to a named latent (its
own twin classes) gives a retrospective version of its forward lags, used as a cross-check.

Information field. Named latents: iota_c(t) = KL(b_c || reset(b_c, w = pred_t)), b_c = pred_t
L_c(t) normalised: what channel c alone at step t told about which twin is true (the oracle's
KL rule with one channel). Derived latents: iota_c(t') = KL(post_u(pred_t' L_c(t')) || post_u(pred_t')), the open-loop
class posteriors of the primary lag with channel c alone added, at the next payoff onset u >= t'
(onsets given by the caller); iota_all uses b_t'. The payoff field psi_k(t) is
the oracle's value[k](t).

Peak memory (stated before launch). `derive`: the projections (H_MAX + 1) x N x N_PROJ x 8
bytes (23 MB at N = 22,340), the bisimulation rounds (H_MAX + 1) x N x 8, the pair arrays in
chunks of PAIR_CHUNK pairs (PAIR_CHUNK x (H_MAX + 1) x N_PROJ x 8 = 132 MB at 10^6), and the
window dictionaries (at most 5^(m - 1) windows per state; m = 4, N = 22,340: about 2.8 million
entries, 0.3 GB). `trace`: per chunk of paths the main filter (about 10 arrays of chunk x N x 8)
and the retrospective filters: rows x N x 8 bytes, rows <= chunk x D_MAX x (n_channels + 3);
the caller bounds rows with `max_rows` (an error is raised above it).
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field, replace

import numpy as np
import scipy.sparse as sp

from project7_retention.pomdp import oracle

EPS = 1e-9            # tolerance on probabilities and on emission means
H_MAX = 32            # look-ahead of h and the round cap of the bisimulation
N_PROJ = 4            # random projections of the h test
KL_EVENT = oracle.KL_EPS[0]   # 0.01 nats: the primary event threshold (D5)
TV_TOL = 1e-9         # the secondary event threshold, as oracle.run's tol
D_MAX = 256           # look-back of the retrospective filters, in steps
CONVERGED = 1e-12     # L1 distance at which a perturbed filter equals the full one
PAIR_CHUNK = 200_000


# ---------------------------------------------------------------- codes and marginals
def channel_names(world, include_inputs: bool = False) -> list:
    """Predicted state channels, or all state channels with include_inputs."""
    return sorted(n for n, c in world.channels.items() if include_inputs or c.predicted)


def emission_code(world, names, eps: float = EPS) -> np.ndarray:
    """(N,) int: equal code <=> equal `mean()` rows (to eps) in every channel of `names`."""
    if not names:
        return np.zeros(world.N, np.int64)
    M = np.hstack([np.asarray(world.channels[n].mean(), float).reshape(world.N, -1) for n in names])
    return np.unique(np.round(M / eps).astype(np.int64), axis=0, return_inverse=True)[1].ravel()


def marginals(world, probs, T: int):
    """(pbar, pbar_prev): the state marginal with no observations averaged over t = 0..T and over
    t = 0..T-1."""
    PT = world.policy_matrix(probs).T.tocsr()
    p = np.asarray(world.start, float).copy()
    acc, prev = p.copy(), np.zeros(world.N)
    for _ in range(T):
        prev += p
        p = PT @ p
        acc += p
    return acc / (T + 1), prev / max(T, 1)


def _probs(world, probs) -> np.ndarray:
    return np.ascontiguousarray(np.broadcast_to(np.asarray(probs, float), (world.N, world.A)))


# ---------------------------------------------------------------- bisimulation
def _onehot(y: np.ndarray, K: int | None = None) -> sp.csr_matrix:
    K = int(y.max()) + 1 if K is None else K
    return sp.csr_matrix((np.ones(len(y)), (np.arange(len(y)), y)), shape=(len(y), K))


def _row_keys(R, eps: float) -> np.ndarray:
    """(N, 2w) int64: per row the column indices and the values in multiples of eps, padded."""
    R = sp.csr_matrix(R)
    R.sum_duplicates()
    R.data = np.round(R.data / eps)
    R.eliminate_zeros()
    R.sort_indices()
    N = R.shape[0]
    nnz = np.diff(R.indptr)
    w = int(nnz.max()) if N and nnz.size else 0
    cols, vals = np.full((N, w), -1, np.int64), np.zeros((N, w), np.int64)
    row = np.repeat(np.arange(N), nnz)
    pos = np.arange(len(R.indices)) - R.indptr[row]
    cols[row, pos], vals[row, pos] = R.indices, R.data.astype(np.int64)
    return np.hstack([cols, vals])


def bisimulation(world, probs, label, h_max: int = H_MAX, eps: float = EPS, labelled: bool = False) -> dict:
    """Partition refinement (module docstring). Returns rounds ((R+1, N) int: the blocks after
    r rounds, r = 0..R), n_blocks per round, stable_round (the last round that split a block;
    the partition is final from then on) and converged (False when round h_max still split)."""
    probs = _probs(world, probs)
    if labelled:
        mats = [(sp.diags(probs[:, a]) @ Ta).tocsr() for a, Ta in enumerate(world.transition)]
    else:
        mats = [world.policy_matrix(probs)]
    block = np.unique(np.asarray(label), return_inverse=True)[1].ravel()
    rounds, stable = [block], None
    for r in range(1, h_max + 1):
        B = _onehot(block)
        key = np.hstack([block[:, None]] + [_row_keys(M @ B, eps) for M in mats])
        new = np.unique(key, axis=0, return_inverse=True)[1].ravel()
        if new.max() == block.max():
            stable = r - 1
            break
        rounds.append(new)
        block = new
    rounds = np.stack(rounds)
    return dict(rounds=rounds, n_blocks=[int(b.max()) + 1 for b in rounds],
                stable_round=len(rounds) - 1 if stable is None else stable, converged=stable is not None,
                labelled=labelled)


def split_round(rounds: np.ndarray, s0: np.ndarray, s1: np.ndarray) -> np.ndarray:
    """First round at which s0[i] and s1[i] are in different blocks, -1 if never."""
    diff = rounds[:, s0] != rounds[:, s1]
    return np.where(diff.any(0), diff.argmax(0), -1)


# ---------------------------------------------------------------- predictive distinctness
def step_projections(world, probs, label, h_max: int = H_MAX, n_proj: int = N_PROJ, seed: int = 0) -> np.ndarray:
    """(h_max + 1, N, n_proj): z_h = P^h y, y uniform in [0, 1) per code of `label`."""
    P = world.policy_matrix(probs)
    codes = np.unique(np.asarray(label), return_inverse=True)[1].ravel()
    z = np.empty((h_max + 1, world.N, n_proj))
    z[0] = np.random.default_rng(seed).random((codes.max() + 1, n_proj))[codes]
    for h in range(1, h_max + 1):
        z[h] = P @ z[h - 1]
    return z


def first_difference(z: np.ndarray, s0: np.ndarray, s1: np.ndarray, eps: float = EPS) -> np.ndarray:
    """Smallest h with max |z_h(s0) - z_h(s1)| > eps, or -1."""
    diff = np.abs(z[:, s0] - z[:, s1]).max(-1) > eps
    return np.where(diff.any(0), diff.argmax(0), -1)


# ---------------------------------------------------------------- aliasing windows
def _efference(world) -> list:
    """Per action, a list of (symbol id, probability) of the joint efference observation."""
    out = []
    for a in range(world.A):
        dist = {(): 1.0}
        for name in sorted(world.action_channels):
            C = world.action_channels[name].C
            dist = {k + (x,): p * C[a, x] for k, p in dist.items() for x in np.flatnonzero(C[a] > 0)}
        out.append(dist)
    ids = {k: i for i, k in enumerate(sorted({k for d in out for k in d}))}
    return [[(ids[k], p) for k, p in d.items()] for d in out]


def window_code(world, probs, code: np.ndarray, m: int, prev: np.ndarray, eps: float = EPS) -> np.ndarray:
    """(N,) int: equal <=> equal distribution of the window of m state codes and m - 1 efference
    symbols ending at the state (module docstring). States with no predecessor mass (prev = 0
    everywhere before them) all share one code; the caller masks unreachable states."""
    code = np.asarray(code)
    if m == 1:
        return np.unique(code, return_inverse=True)[1].ravel()
    probs = _probs(world, probs)
    eff = _efference(world)
    preds = [[] for _ in range(world.N)]
    for a, Ta in enumerate(world.transition):
        Tc = Ta.tocsc()
        for s in range(world.N):
            lo, hi = Tc.indptr[s], Tc.indptr[s + 1]
            for u, tp in zip(Tc.indices[lo:hi], Tc.data[lo:hi]):
                w = prev[u] * probs[u, a] * tp
                if w > 0:
                    preds[s].append((int(u), a, w))
    intern = {}

    def wid(key):
        return intern.setdefault(key, len(intern))

    W = [{wid((int(c),)): 1.0} for c in code]
    for _ in range(m - 1):
        new = []
        for s in range(world.N):
            d = defaultdict(float)
            tot = sum(w for _, _, w in preds[s])
            for u, a, w in preds[s]:
                for x, px in eff[a]:
                    for k, pk in W[u].items():
                        d[wid((k, x, int(code[s])))] += w / tot * px * pk
            new.append(d)
        W = new
    sigs = {}
    out = np.empty(world.N, np.int64)
    for s, d in enumerate(W):
        sig = tuple(sorted((k, int(q)) for k, v in d.items() if (q := round(v / eps)) != 0))
        out[s] = sigs.setdefault(sig, len(sigs))
    return out


# ---------------------------------------------------------------- the derivation
def _pairs(group: np.ndarray, chunk: int = PAIR_CHUNK):
    """All pairs inside each group >= 0, as (s0, s1) chunks."""
    ok = np.flatnonzero(group >= 0)
    order = ok[np.argsort(group[ok], kind='stable')]
    buf0, buf1, size = [], [], 0
    for g in np.split(order, np.flatnonzero(np.diff(group[order])) + 1):
        if len(g) < 2:
            continue
        i, j = np.triu_indices(len(g), 1)
        buf0.append(g[i]); buf1.append(g[j]); size += len(i)
        if size >= chunk:
            yield np.concatenate(buf0), np.concatenate(buf1)
            buf0, buf1, size = [], [], 0
    if size:
        yield np.concatenate(buf0), np.concatenate(buf1)


def _hist(x: np.ndarray, top: int) -> list:
    """Counts of x = -1, 0, 1, .., top (index 0 is -1)."""
    return np.bincount(x + 1, minlength=top + 2)[: top + 2].tolist()


@dataclass
class Derived:
    m: int
    alias: np.ndarray            # (N,) alias group at window m, -1 for unreachable states
    cls: np.ndarray              # (N,) bisimulation block at the last round (primary label)
    relevant: np.ndarray         # (N,) bool: in at least one aliased pair with finite h
    reach: np.ndarray            # (N,) bool: pbar > 0
    bisim: dict                  # primary chain bisimulation (rounds, stable_round, converged)
    variants: dict               # 'labelled' and 'inputs' bisimulations (rounds dropped)
    pairs: dict                  # counts and histograms
    named: dict = field(default_factory=dict)   # per named latent: pair tables (named_tables)
    settings: dict = field(default_factory=dict)


def derive(world, probs, T: int, m: int = 1, h_max: int = H_MAX, eps: float = EPS, seed: int = 0,
           named: bool = True, alias1: np.ndarray | None = None) -> Derived:
    """The derivation of the module docstring for window m. `alias1` (the m = 1 groups of the same
    world) adds the count of m = 1 pairs that the m-window resolves. `named` adds the pair tables
    of every registry latent (`named_tables`)."""
    probs = _probs(world, probs)
    pbar, prev = marginals(world, probs, T)
    reach = pbar > 0
    lab = emission_code(world, channel_names(world), eps)
    lab_in = emission_code(world, channel_names(world, True), eps)
    raw = window_code(world, probs, lab_in, m, prev, eps)
    alias = np.full(world.N, -1, np.int64)
    alias[reach] = np.unique(raw[reach], return_inverse=True)[1].ravel()
    bis = bisimulation(world, probs, lab, h_max, eps)
    lab_b = bisimulation(world, probs, lab, h_max, eps, labelled=True)
    in_b = bisimulation(world, probs, lab_in, h_max, eps)
    z = step_projections(world, probs, lab, h_max, seed=seed)
    cls = bis['rounds'][-1]
    relevant = np.zeros(world.N, bool)
    acc = dict(n_aliased=0, n_relevant=0, n_equivalent=0, n_equivalent_bisim_split=0,
               n_equivalent_labelled_split=0, n_split_after_h=0, n_h0=0, n_relevant_same_block=0,
               n_inputs_same_block=0, n_resolved_by_window=0)
    hh = np.zeros(h_max + 2, np.int64)
    rh = np.zeros(h_max + 2, np.int64)
    tables = {}
    for s0, s1 in _pairs(alias):
        h = first_difference(z, s0, s1, eps)
        r = split_round(bis['rounds'], s0, s1)
        rl = split_round(lab_b['rounds'], s0, s1)
        ri = split_round(in_b['rounds'], s0, s1)
        rel = h > 0
        acc['n_aliased'] += len(h)
        acc['n_relevant'] += int(rel.sum())
        acc['n_equivalent'] += int((h < 0).sum())
        acc['n_equivalent_bisim_split'] += int(((h < 0) & (r >= 0)).sum())
        acc['n_equivalent_labelled_split'] += int(((h < 0) & (rl >= 0)).sum())
        acc['n_split_after_h'] += int((rel & ((r < 0) | (r > h))).sum())
        acc['n_h0'] += int((h == 0).sum())
        acc['n_relevant_same_block'] += int((rel & (cls[s0] == cls[s1])).sum())
        acc['n_inputs_same_block'] += int((ri < 0).sum())
        hh += np.bincount(h + 1, minlength=h_max + 2)
        rh += np.bincount(r + 1, minlength=h_max + 2)
        relevant[s0[rel]] = True
        relevant[s1[rel]] = True
        if named:
            _accumulate_named(world, tables, s0, s1, h, r, ri, h_max)
    pairs = dict(acc, h_hist=hh.tolist(), split_round_hist=rh.tolist(),
                 hist_index='index 0 counts -1 (never), index i counts value i - 1',
                 n_alias_groups=int(alias.max()) + 1,
                 n_groups_multi=int((np.bincount(alias[alias >= 0]) > 1).sum()),
                 largest_group=int(np.bincount(alias[alias >= 0]).max()),
                 n_relevant_states=int(relevant.sum()),
                 n_derived_classes=int(len(np.unique(cls[relevant]))),
                 n_reachable=int(reach.sum()))
    if alias1 is not None and m > 1:
        n1 = 0
        for s0, s1 in _pairs(alias1):
            n1 += int((alias[s0] != alias[s1]).sum())
        pairs['n_resolved_by_window'] = n1
    d = Derived(m=m, alias=alias, cls=cls, relevant=relevant, reach=reach,
                bisim=dict(bis), pairs=pairs,
                variants={k: {kk: v for kk, v in b.items() if kk != 'rounds'}
                          for k, b in (('labelled', lab_b), ('inputs', in_b))},
                settings=dict(eps=eps, h_max=h_max, n_proj=N_PROJ, seed=seed, T_marginal=T, m=m,
                              label_channels=channel_names(world), input_channels=channel_names(world, True),
                              action_channels=sorted(world.action_channels)))
    d.bisim['n_blocks_final'] = int(cls.max()) + 1
    if named:
        d.named = {k: _finish_named(v) for k, v in tables.items()}
    return d


TABLE_K = 8    # pair tables by value only for latents with at most this many values


def _accumulate_named(world, tables, s0, s1, h, r, ri, h_max):
    H = h_max + 2
    for name, lat in world.latents.items():
        K = lat.K
        t = tables.setdefault(name, dict(values=list(map(str, lat.values)),
                                         cells=np.zeros((K * K, H), np.int64) if K <= TABLE_K else None,
                                         twin=dict(n_aliased=0, n_relevant=0, n_equivalent=0,
                                                   n_same_block=0, n_inputs_same_block=0,
                                                   h_hist=np.zeros(H, np.int64))))
        if t['cells'] is not None:
            v0, v1 = lat.label[s0], lat.label[s1]
            key = np.minimum(v0, v1) * K + np.maximum(v0, v1)
            t['cells'] += np.bincount(key * H + h + 1, minlength=K * K * H).reshape(K * K, H)
        tw = lat.base[s0] == lat.base[s1]
        t['twin']['n_aliased'] += int(tw.sum())
        t['twin']['n_relevant'] += int((tw & (h > 0)).sum())
        t['twin']['n_equivalent'] += int((tw & (h < 0)).sum())
        t['twin']['n_same_block'] += int((tw & (r < 0)).sum())
        t['twin']['n_inputs_same_block'] += int((tw & (ri < 0)).sum())
        t['twin']['h_hist'] += np.bincount(h[tw] + 1, minlength=h_max + 2)


def _median_h(hist) -> float:
    """Median of the finite h in a histogram of `_hist` layout; nan with none."""
    finite = np.asarray(hist[1:])
    if finite.sum() == 0:
        return float('nan')
    c = np.cumsum(finite)
    return float(np.searchsorted(c, (c[-1] + 1) / 2))


def _finish_named(t):
    K = len(t['values'])
    cells = None
    if t['cells'] is not None:
        cells = []
        for kk in np.flatnonzero(t['cells'].sum(1)):
            lo, hi = divmod(int(kk), K)
            c = t['cells'][kk]
            cells.append(dict(value_0=t['values'][lo], value_1=t['values'][hi], n_aliased=int(c.sum()),
                              n_relevant=int(c[2:].sum()), n_equivalent=int(c[0]), median_h=_median_h(c)))
    tw = dict(t['twin'], median_h=_median_h(t['twin']['h_hist']), h_hist=t['twin']['h_hist'].tolist())
    return dict(values=t['values'], pair_table=cells, twin_pairs=tw)


def twin_pair_check(world, d: Derived, d_inputs: dict | None = None) -> dict:
    """For every registry latent: all its twin pairs (same `base`, both reachable), whether each
    is aliased at d.m, in one primary bisimulation block, and (with d_inputs, the rounds of the
    input-label variant) in one block of that variant. The quotient check reads this for the
    symmetry latents."""
    out = {}
    for name, lat in world.latents.items():
        n = al = same = same_in = 0
        for s0, s1 in oracle._twin_pairs(lat.base, PAIR_CHUNK):
            ok = d.reach[s0] & d.reach[s1]
            s0, s1 = s0[ok], s1[ok]
            n += len(s0)
            al += int((d.alias[s0] == d.alias[s1]).sum())
            same += int((d.cls[s0] == d.cls[s1]).sum())
            if d_inputs is not None:
                same_in += int((d_inputs[s0] == d_inputs[s1]).sum())
        out[name] = dict(n_twin_pairs=n, frac_aliased=al / n if n else float('nan'),
                         frac_same_block=same / n if n else float('nan'),
                         frac_same_block_inputs=(same_in / n if n else float('nan')) if d_inputs is not None else None)
    return out


# ---------------------------------------------------------------- the partition as a latent
@dataclass(frozen=True)
class PartitionLatent:
    """A registry entry for a computed partition. Same fields as model.Latent, without its check
    that twins differ in value: two states of one alias group may share a class (they are
    predictively equivalent), and a reset that moves mass between them changes no prediction.

    label  the class index inside the twin class (local), so K is the largest number of classes
           in one alias group, not the number of classes.
    glabel the global class (the bisimulation block); bounds are scored on it.
    base   the alias group; an unreachable state is its own singleton."""
    name: str
    values: tuple
    label: np.ndarray
    base: np.ndarray
    glabel: np.ndarray
    dynamics: str = 'derived'
    note: str = ''

    @property
    def K(self) -> int:
        return len(self.values)


def derived_latent(d: Derived, name: str | None = None) -> PartitionLatent:
    N = len(d.alias)
    base = np.where(d.alias >= 0, d.alias, d.alias.max() + 1 + np.arange(N))
    base = np.unique(base, return_inverse=True)[1].ravel()
    pair = np.unique(np.stack([base, d.cls], 1), axis=0, return_inverse=True)[1].ravel()
    order = np.lexsort((d.cls, base))
    label = np.empty(N, np.int64)
    first = np.r_[True, base[order][1:] != base[order][:-1]]
    newcls = np.r_[True, (pair[order][1:] != pair[order][:-1])]
    rank = np.cumsum(newcls) - 1
    start = np.maximum.accumulate(np.where(first, rank, 0))
    label[order] = rank - start
    K = int(label.max()) + 1
    return PartitionLatent(name or f'derived_m{d.m}', tuple(range(K)), label, base, d.cls.copy(),
                           note=f'bisimulation classes inside alias groups at window m = {d.m}')


def with_latents(world, extra: dict):
    """The world with extra registry entries (model.World checks only their shape)."""
    return replace(world, latents={**world.latents, **extra})


# ---------------------------------------------------------------- the filter pass
def _members(base) -> dict:
    """States sorted by twin class, with the start and size of each class."""
    order = np.argsort(base, kind='stable')
    count = np.bincount(base, minlength=int(base.max()) + 1)
    return dict(order=order, start=np.r_[0, np.cumsum(count)[:-1]], count=count)


def _local_post(F, tb, gtrue):
    """(rows, K) posterior over the label inside the twin class gtrue[i] of each row of F (F may
    be a broadcast view). Reads only the members of each row's class."""
    mem, K = tb['members'], tb['K']
    R = len(gtrue)
    cnt = mem['count'][gtrue]
    ri = np.repeat(np.arange(R), cnt)
    pos = np.arange(cnt.sum()) - np.repeat(np.cumsum(cnt) - cnt, cnt) + np.repeat(mem['start'][gtrue], cnt)
    cols = mem['order'][pos]
    post = np.bincount(ri * K + tb['label'][cols], weights=F[ri, cols], minlength=R * K).reshape(R, K)
    tot = post.sum(1, keepdims=True)
    return post / np.where(tot > 0, tot, 1.0)


_COMBINED = {}


def _predict_rows(TT, probs, F, la):
    """oracle._predict for many rows, without its per-action transposed copies: the rows are
    propagated as columns. With state-independent action probabilities, rows that share an
    action-likelihood row l use one matrix sum_a pi(a) l(a) T_a' (cached per l). Same result as
    oracle._predict(TT, PT, probs, F, la) (tested)."""
    FT = np.ascontiguousarray(F.T)
    if not np.all(probs == probs[:1]):
        acc = np.zeros(FT.shape)
        for a, Ta in enumerate(TT):
            y = Ta @ (FT * probs[:, a:a + 1])
            acc += y if la is None else y * la[:, a][None, :]
    else:
        pa = probs[0]
        L = np.ones((1, len(pa))) if la is None else la
        pats, inv = np.unique(L, axis=0, return_inverse=True)
        inv = inv.ravel() if la is not None else np.zeros(FT.shape[1], np.int64)
        acc = np.empty(FT.shape)
        for k, l in enumerate(pats):
            key = (id(TT), pa.tobytes(), l.tobytes())
            M = _COMBINED.get(key)
            if M is None:
                if len(_COMBINED) > 64:
                    _COMBINED.clear()
                M = _COMBINED[key] = sum(Ta * (pa[a] * l[a]) for a, Ta in enumerate(TT)).tocsr()
            cols = np.flatnonzero(inv == k)
            acc[:, cols] = M @ FT[:, cols] if len(pats) > 1 else M @ FT
    acc /= acc.sum(0, keepdims=True)
    return acc.T


def _kl_rows(p, q):
    ok = (p > 0) & (q > 0)
    return (p * np.log(np.divide(p, q, out=np.ones(p.shape), where=ok))).sum(1)


def trace(world, probs, states, obs, specs: dict, onsets: dict | None = None, chunk: int = 16,
          d_max: int = D_MAX, max_rows: int = 20_000, retro_channels: bool = True) -> dict:
    """One exact filter over n paths (the recursion of oracle.run) and, per latent in `specs`:

      bound           (n, T+1) posterior mass on the global class of the true state
      within_bound    posterior on the true label inside the twin class of the true state
      within_chance   the same under the no-observation marginal p_t
      mi_within       KL(within posterior || within prior), nats (an estimate of I(Y; H | twin class))
      mi_total        KL(posterior on the global class || its marginal under p_t), nats
      twin_step       bool: the twin class of the true state holds at least two labels
      iota            {channel: (n, T+1)} forward field (named) or retrospective field (derived)
      lag_primary, lag_secondary   retrospective lags (when spec['retro'])
    plus 'leakage' (n, T): I(A_t; S_t | H_t) in nats, and 'stats' (rows, drops, censoring).

    specs[name] = dict(label, base, glabel, retro (bool), field ('forward' or 'retro')).
    onsets[name]: (n, T+1) bool payoff onsets for the retrospective field. Peak memory: module
    docstring."""
    probs = _probs(world, probs)
    states = np.asarray(states)
    n, T = states.shape[0], states.shape[1] - 1
    N, A = world.N, world.A
    P = world.policy_matrix(probs)
    PT = P.T.tocsr()
    TT = [Ta.T.tocsr() for Ta in world.transition]
    chans = [world.channels[c] for c in sorted(world.channels) if c in obs]
    achans = [world.action_channels[c] for c in sorted(world.action_channels) if c in obs]
    C = len(chans)
    names = list(specs)
    tabs = {}
    for name, s in specs.items():
        lab = np.asarray(s['label'])
        K = int(lab.max()) + 1
        g = np.asarray(s.get('glabel', lab))
        tabs[name] = dict(label=lab, base=np.asarray(s['base']), glabel=g, K=K, Kg=int(g.max()) + 1,
                          Yg=_onehot(g, int(g.max()) + 1),
                          oracle=oracle._tables(_Duck(lab, np.asarray(s['base']), K)),
                          retro=bool(s.get('retro')), field=s.get('field', 'forward'),
                          multi=_multi_label(np.asarray(s['base']), lab), members=_members(np.asarray(s['base'])))
    out = {name: dict(bound=np.zeros((n, T + 1)), within_bound=np.full((n, T + 1), np.nan),
                      within_chance=np.full((n, T + 1), np.nan), mi_within=np.zeros((n, T + 1)),
                      mi_total=np.zeros((n, T + 1)), twin_step=np.zeros((n, T + 1), bool),
                      iota={c.name: np.zeros((n, T + 1)) for c in chans},
                      iota_all=np.zeros((n, T + 1)),
                      lag_primary=np.full((n, T + 1), -1, np.int64),
                      lag_secondary=np.full((n, T + 1), -1, np.int64)) for name in names}
    leak = np.zeros((n, T))
    stats = dict(max_rows=0, cap_drops=0, censored_steps=dict.fromkeys(names, 0))
    p = np.empty((T + 1, N))
    p[0] = world.start
    for t in range(T):
        p[t + 1] = PT @ p[t]
    any_retro = any(tb['retro'] or tb['field'] == 'retro' for tb in tabs.values())
    with np.errstate(divide='ignore', invalid='ignore'):
        logpi = np.where(probs > 0, np.log(probs), 0.0)

    if any_retro:     # rows per path: D_MAX + 2 open-loop rows, up to as many forgot pairs and Q rows
        chunk = max(1, min(chunk, max_rows // ((d_max + 2) * (3 + (C if retro_channels and C > 1 else 0)))))
    stats['chunk'] = chunk
    for lo in range(0, n, chunk):
        sl = slice(lo, min(lo + chunk, n))
        S = states[sl]
        mc = len(S)
        rows = np.arange(mc)
        pred = np.broadcast_to(world.start, (mc, N)).copy()
        # retrospective filters. R: one open-loop row per origin t' (b_t' propagated with the
        # efference observations only), blocks of mc rows in path order, origins consecutive; the
        # first block is the start distribution (origin -1). Q: pred_t' L_c(t') per channel,
        # open-loop, kept until the next payoff onset. G0/G1: the forgot pair (p_t' and p_t' L_t',
        # filtered with the later observations).
        R = np.broadcast_to(world.start, (mc, N)).copy()
        Rb0 = -1                                   # origin of the first block of R
        Q = np.zeros((0, N)); Qo = np.zeros(0, np.int64); Qc = np.zeros(0, np.int64); Qp = np.zeros(0, np.int64)
        G0 = np.zeros((0, N)); G1 = np.zeros((0, N)); Go = np.zeros(0, np.int64); Gp = np.zeros(0, np.int64)
        last_onset = {name: np.full(mc, -1, np.int64) for name in names}
        per_channel = retro_channels and C > 1
        capped_g = np.zeros(mc, bool)
        for t in range(T + 1):
            Ls = [c.likelihood(obs[c.name][sl, t]) for c in chans]
            L = np.ones((mc, N)) if not Ls else np.prod(Ls, axis=0)
            b = pred * L
            z = b.sum(1)
            if np.any(z <= 0) or np.any(b[rows, S[:, t]] <= 0):
                raise AssertionError(f'filter lost the true state at t={t}')
            b /= z[:, None]
            la = oracle._likelihood(achans, obs, sl, t, (mc, A)) if t < T and achans else None
            truth = S[:, t]
            # ---- per-latent forward quantities
            for name in names:
                tb, r = tabs[name], out[name]
                gl = tb['glabel']
                r['bound'][sl, t] = (b * (gl[None, :] == gl[truth][:, None])).sum(1)
                postg = (sp.csr_matrix(b) @ tb['Yg']).toarray()
                priorg = tb['Yg'].T @ p[t]
                r['mi_total'][sl, t] = _kl_rows(postg, np.broadcast_to(priorg, postg.shape))
                btrue = tb['base'][truth]
                post = _local_post(b, tb, btrue)
                prior = _local_post(np.broadcast_to(p[t], (mc, N)), tb, btrue)
                yt = tb['label'][truth]
                r['within_bound'][sl, t] = post[rows, yt]
                r['within_chance'][sl, t] = prior[rows, yt]
                r['mi_within'][sl, t] = _kl_rows(post, prior)
                r['twin_step'][sl, t] = tb['multi'][truth]
                if tb['field'] == 'forward':
                    for c, Lc in zip(chans, Ls):
                        bc = pred * Lc
                        bc /= bc.sum(1, keepdims=True)
                        r['iota'][c.name][sl, t] = oracle._kl(bc, oracle._reset(bc, tb['oracle'], pred))
                    r['iota_all'][sl, t] = oracle._kl(b, oracle._reset(b, tb['oracle'], pred))
            # ---- policy leakage I(A_t; S_t | H_t)
            if t < T:
                pibar = b @ probs
                with np.errstate(divide='ignore', invalid='ignore'):
                    lr = np.where(probs[None] > 0, logpi[None] - np.log(np.maximum(pibar[:, None, :], 1e-300)), 0.0)
                leak[sl, t] = np.einsum('ms,sa,msa->m', b, probs, lr)
            # ---- retrospective filters
            if any_retro:
                if len(G0):
                    G0 *= L[Gp]; G0 /= G0.sum(1, keepdims=True)
                    G1 *= L[Gp]; G1 /= G1.sum(1, keepdims=True)
                R = np.concatenate([R, b])
                if per_channel:
                    q = np.concatenate([pred * Lc for Lc in Ls])
                    Q = np.concatenate([Q, q / q.sum(1, keepdims=True)])
                    Qo = np.concatenate([Qo, np.full(C * mc, t)])
                    Qc = np.concatenate([Qc, np.repeat(np.arange(C), mc)])
                    Qp = np.concatenate([Qp, np.tile(rows, C)])
                g1 = np.broadcast_to(p[t], (mc, N)) * L
                G0 = np.concatenate([G0, np.broadcast_to(p[t] / p[t].sum(), (mc, N))])
                G1 = np.concatenate([G1, g1 / g1.sum(1, keepdims=True)])
                Go = np.concatenate([Go, np.full(mc, t)])
                Gp = np.concatenate([Gp, rows])
                nb = len(R) // mc
                Rp = np.tile(rows, nb)
                origins = Rb0 + np.arange(nb)
                for name in names:
                    tb, r = tabs[name], out[name]
                    if not (tb['retro'] or tb['field'] == 'retro'):
                        continue
                    btrue = tb['base'][truth]
                    post = _local_post(R, tb, btrue[Rp]).reshape(nb, mc, -1)
                    Kp = post.shape[2]
                    kl = _kl_rows(post[1:].reshape(-1, Kp), post[:-1].reshape(-1, Kp)).reshape(nb - 1, mc)
                    if tb['retro']:
                        ev = kl > KL_EVENT
                        lastp = np.where(ev.any(0), origins[1:][::-1][np.argmax(ev[::-1], 0)], -1)
                        p0 = _local_post(G0, tb, btrue[Gp])
                        p1 = _local_post(G1, tb, btrue[Gp])
                        evg = 0.5 * np.abs(p0 - p1).sum(1) > TV_TOL
                        lasts = np.full(mc, -1, np.int64)
                        np.maximum.at(lasts, Gp[evg], Go[evg])
                        capped = Rb0 > -1
                        lp = np.where(lastp >= 0, t - lastp, -2 if capped else -1)
                        ls = np.where(lasts >= 0, t - lasts, np.where(capped_g, -2, -1))
                        r['lag_primary'][sl, t] = lp
                        r['lag_secondary'][sl, t] = ls
                        stats['censored_steps'][name] += int((lp == -2).sum())
                    if tb['field'] == 'retro' and onsets is not None:
                        on = onsets[name][sl, t]
                        if on.any():
                            for i in np.flatnonzero(on):
                                sel = (origins[1:] > last_onset[name][i]) & (origins[1:] >= 0)
                                o = origins[1:][sel]
                                r['iota_all'][lo + i, o] = kl[sel, i]
                                if C == 1:
                                    r['iota'][chans[0].name][lo + i, o] = kl[sel, i]
                            if per_channel and len(Q):
                                qs = on[Qp] & (Qo > last_onset[name][Qp]) & (Qo - 1 >= Rb0)
                                if qs.any():
                                    pq = _local_post(Q[qs], tb, btrue[Qp[qs]])
                                    ref = post[Qo[qs] - 1 - Rb0, Qp[qs]]
                                    vals = _kl_rows(pq, ref)
                                    for c in range(C):
                                        m = Qc[qs] == c
                                        r['iota'][chans[c].name][lo + Qp[qs][m], Qo[qs][m]] = vals[m]
                            last_onset[name] = np.where(on, t, last_onset[name])
                # drop: Q rows of paths whose latest onset (any retro-field latent) has passed them,
                # converged forgot pairs, and everything past the look-back
                if per_channel and len(Q):
                    done = np.ones(len(Q), bool)
                    for name in names:
                        if tabs[name]['field'] == 'retro':
                            done &= Qo <= last_onset[name][Qp]
                    keepQ = ~done & ((t - Qo) < d_max)
                    stats['cap_drops'] += int(((t - Qo) >= d_max).sum())
                    Q, Qo, Qc, Qp = Q[keepQ], Qo[keepQ], Qc[keepQ], Qp[keepQ]
                keepG = np.abs(G0 - G1).sum(1) >= CONVERGED
                oldG = (t - Go) >= d_max
                if (oldG & keepG).any():
                    capped_g[Gp[oldG & keepG]] = True
                    stats['cap_drops'] += int((oldG & keepG).sum())
                keepG &= ~oldG
                G0, G1, Go, Gp = G0[keepG], G1[keepG], Go[keepG], Gp[keepG]
                if nb > d_max + 1:
                    R = R[(nb - d_max - 1) * mc:]
                    Rb0 += nb - d_max - 1
                nrows = len(R) + len(Q) + 2 * len(G0)
                stats['max_rows'] = max(stats['max_rows'], nrows)
                if nrows > max_rows:
                    raise MemoryError(f'{nrows} retrospective filters exceed max_rows = {max_rows}')
                if t < T:
                    R = _predict_rows(TT, probs, R, None if la is None else la[np.tile(rows, len(R) // mc)])
                    if len(Q):
                        Q = _predict_rows(TT, probs, Q, None if la is None else la[Qp])
                    if len(G0):
                        G = _predict_rows(TT, probs, np.concatenate([G0, G1]), None if la is None else la[np.r_[Gp, Gp]])
                        G0, G1 = G[:len(Gp)], G[len(Gp):]
            pred = oracle._predict(TT, PT, probs, b, la)
    return dict(latents=out, leakage=leak, stats=stats, channels=[c.name for c in chans])


class _Duck:
    """What oracle._tables reads from a latent."""

    def __init__(self, label, base, K):
        self.label, self.base, self.K = label, base, K


def _multi_label(base, label) -> np.ndarray:
    """(N,) bool: the twin class of the state holds at least two distinct labels."""
    key = np.unique(np.stack([base, label], 1), axis=0)
    nlab = np.bincount(key[:, 0], minlength=int(base.max()) + 1)
    return nlab[base] > 1


def spec_of(world, name: str, retro: bool = False, field: str = 'forward') -> dict:
    """The `trace` spec of a registry latent (named or PartitionLatent)."""
    lat = world.latents[name]
    return dict(label=np.asarray(lat.label), base=np.asarray(lat.base),
                glabel=np.asarray(getattr(lat, 'glabel', lat.label)), retro=retro, field=field)


# ---------------------------------------------------------------- the secondary lag alone
SECONDARY_MAX_GB = 1.0      # default memory bound of lag_secondary_steps (per process, excluding the caller's obs)


def lag_secondary_steps(world, latent, states, obs, probs, chunk: int | None = None, d_max: int = D_MAX,
                        max_gb: float = SECONDARY_MAX_GB) -> np.ndarray:
    """The retrospective secondary lag of `trace` (module docstring) for one latent, without the
    rest of `trace`: (n, T+1) int64, steps since the last observation that tells the twin states of
    the class at t apart for an observer that forgot everything before it; -1 before the first
    event (or with none); -2 when no event is found and an unconverged forgot pair of this path was
    dropped at the d_max look-back. Bit for bit equal to trace(...)['latents'][name]['lag_secondary']
    for a spec with retro=True on the same paths, observations, probs and d_max (tested).

    latent  a registry name of `world` or a latent object with `label` and `base` (model.Latent,
            PartitionLatent). For derived_m4: d = derive(world, probs, T, 4, alias1=...);
            lat = derived_latent(d, 'derived_m4').
    states  (n, T+1) true states; obs: channel name -> array for these n paths, as World.observe
            returns (the caller may pass any number of paths; pass them chunk by chunk to bound
            the memory of obs, which this function does not hold twice).
    probs   (A,) or (N, A) action probabilities of the policy that generated the paths.

    Peak memory per internal chunk of m paths (stated before use): the forgot pairs, at most
    2 (d_max + 1) m rows of N float64, and about four transient copies of them in the predict step,
    so 8 N x 8 (d_max + 1) m bytes; plus (T + 1) N x 8 bytes of no-observation marginals and m x N
    likelihood arrays. chunk=None picks m so that the rows stay under max_gb:
    m = max_gb / (64 N (d_max + 1)), e.g. 33 paths at N = 616 (rooms_contrast) and 14 at N = 1,440
    (cue lag 8) for max_gb = 1; the marginals add 1.2 MB (N = 616, T = 200) to 11.5 MB (N = 1,440,
    T = 1,000). Pairs usually converge within a few steps, so the realised rows are far fewer."""
    lat = world.latents[latent] if isinstance(latent, str) else latent
    label, base = np.asarray(lat.label), np.asarray(lat.base)
    probs = _probs(world, probs)
    states = np.asarray(states)
    n, T = states.shape[0], states.shape[1] - 1
    N, A = world.N, world.A
    tb = dict(label=label, K=int(label.max()) + 1, members=_members(base))
    PT = world.policy_matrix(probs).T.tocsr()
    TT = [Ta.T.tocsr() for Ta in world.transition]
    chans = [world.channels[c] for c in sorted(world.channels) if c in obs]
    achans = [world.action_channels[c] for c in sorted(world.action_channels) if c in obs]
    p = np.empty((T + 1, N))
    p[0] = world.start
    for t in range(T):
        p[t + 1] = PT @ p[t]
    if chunk is None:
        chunk = int(max(1, max_gb * 2 ** 30 // (64 * N * (d_max + 1))))
    out = np.full((n, T + 1), -1, np.int64)
    for lo in range(0, n, chunk):
        sl = slice(lo, min(lo + chunk, n))
        S = states[sl]
        mc = len(S)
        rows = np.arange(mc)
        G0 = np.zeros((0, N)); G1 = np.zeros((0, N)); Go = np.zeros(0, np.int64); Gp = np.zeros(0, np.int64)
        capped_g = np.zeros(mc, bool)
        for t in range(T + 1):
            Ls = [c.likelihood(obs[c.name][sl, t]) for c in chans]
            L = np.ones((mc, N)) if not Ls else np.prod(Ls, axis=0)
            la = oracle._likelihood(achans, obs, sl, t, (mc, A)) if t < T and achans else None
            if len(G0):
                G0 *= L[Gp]; G0 /= G0.sum(1, keepdims=True)
                G1 *= L[Gp]; G1 /= G1.sum(1, keepdims=True)
            g1 = np.broadcast_to(p[t], (mc, N)) * L
            G0 = np.concatenate([G0, np.broadcast_to(p[t] / p[t].sum(), (mc, N))])
            G1 = np.concatenate([G1, g1 / g1.sum(1, keepdims=True)])
            Go = np.concatenate([Go, np.full(mc, t)])
            Gp = np.concatenate([Gp, rows])
            btrue = base[S[:, t]]
            p0 = _local_post(G0, tb, btrue[Gp])
            p1 = _local_post(G1, tb, btrue[Gp])
            evg = 0.5 * np.abs(p0 - p1).sum(1) > TV_TOL
            lasts = np.full(mc, -1, np.int64)
            np.maximum.at(lasts, Gp[evg], Go[evg])
            out[sl, t] = np.where(lasts >= 0, t - lasts, np.where(capped_g, -2, -1))
            keepG = np.abs(G0 - G1).sum(1) >= CONVERGED
            oldG = (t - Go) >= d_max
            if (oldG & keepG).any():
                capped_g[Gp[oldG & keepG]] = True
            keepG &= ~oldG
            G0, G1, Go, Gp = G0[keepG], G1[keepG], Go[keepG], Gp[keepG]
            if t < T and len(G0):
                G = _predict_rows(TT, probs, np.concatenate([G0, G1]), None if la is None else la[np.r_[Gp, Gp]])
                G0, G1 = G[:len(Gp)], G[len(Gp):]
    return out
