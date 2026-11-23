"""Clone-structured cognitive graph (CSCG; George et al. 2021, Nat Commun 12:2392) on a `World`, through the authors'
code: `chmm_actions` of https://github.com/vicariousinc/naturecomm_cscg at commit
66c81ea061314d85dd305cfc7deced5b573296dd (MIT licence; sha256 of chmm_actions.py 27d7bf4a...), installed in
~/symm/venv by a .pth entry (docs/REUSE.md). Nothing of the model is reimplemented here: this module turns paths
into the model's symbol and action sequences and reads its forward messages.

    symbols(world)                 state -> symbol: one symbol per distinct (noise-free view, heading) pair, the
                                   input the network receives (147 view values and the heading block); the view
                                   noise is 0 in every world used here, so the symbol is exact
    sequence(sym, states, actions) the CSCG sequence of a set of paths: paths joined end to end; the action after
                                   the last step of a path is RESET (= world.A), so the join gets its own
                                   transition matrix and does not enter the movement transitions
    new, em, viterbi               the authors' protocol (intro.ipynb): CHMM(pseudocount 2e-3), learn_em_T, then
                                   learn_viterbi_T at pseudocount 0; smoothed_T restores 2e-3 before held-out use
    posterior(chmm, x, a)          forward (filtering) messages as (cols (L, k) clone ids, vals (L, k)), one row
                                   per step: the clone posterior given the past only (what the population shows
                                   online); dense(cols, vals) keeps the clones that carry mass
    smoothed_clones(chmm, x, a)    MAP clone per step from the authors' decode (max-product, uses the future)

Memory (fit): T and C, (A + 1) x S x S x 4 bytes, S = n_clones x n_symbols (5 x 1,280^2 x 4 = 33 MB each);
messages L x n_clones x 4 bytes each (forward and backward; L = 1.6 M, 5 clones: 32 MB each). posterior: 2 x L x k x 8
(80,400 x 10 x 16 = 13 MB); dense: L x U x 4 over the U clones used (U <= 2,560: at most 823 MB, in practice U is
near the number of states).
"""
from __future__ import annotations

import contextlib
import io

import numpy as np

import chmm_actions as ca

PSEUDOCOUNT = 2e-3


def symbols(world, u8_table: np.ndarray) -> np.ndarray:
    """(N,) int64 symbol of each state from the (N, D) noise-free view table and the heading of each state."""
    rows = np.concatenate([np.asarray(u8_table, np.int64), np.asarray(world.pose[:, 2], np.int64)[:, None]], 1)
    return np.unique(rows, axis=0, return_inverse=True)[1].ravel().astype(np.int64)


def sequence(sym: np.ndarray, states: np.ndarray, actions: np.ndarray, reset: int):
    """(x, a) int64 of paths (states (n, T + 1), actions (n, T)) joined end to end."""
    n, T1 = states.shape
    x = sym[states].ravel().astype(np.int64)
    a = np.concatenate([actions.astype(np.int64), np.full((n, 1), reset, np.int64)], 1).ravel()
    return x, a


def _quiet(f, *args, **kw):
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        return f(*args, **kw)


def new(x, a, n_symbols: int, n_clones: int, seed: int = 42):
    nc = np.full(n_symbols, n_clones, np.int64)
    return _quiet(ca.CHMM, n_clones=nc, x=x, a=a, pseudocount=PSEUDOCOUNT, seed=seed)


def em(chmm, x, a, n_iter: int, term_early: bool = True) -> list:
    """learn_em_T for n_iter iterations; returns the bits-per-step trace."""
    chmm.pseudocount = PSEUDOCOUNT
    chmm.update_T()
    return _quiet(chmm.learn_em_T, x, a, n_iter=n_iter, term_early=term_early)


def fit_restarts(x, a, n_symbols: int, n_clones: int, seeds=(0, 1, 2), n_iter: int = 1000):
    """EM from each init seed (term_early); returns (best model by final training bits per step, per-seed final
    bits per step, per-seed number of iterations). EM in this code reaches the merged solution from some inits: in
    the cue-outcome toy (tests) 6 clones stayed at 0.333 bits per step for 3 of 3 seeds, 20 clones reached 0.17
    (the optimum, 1/6) for 2 of 3."""
    best, bps, its = None, [], []
    for sd in seeds:
        ch = new(x, a, n_symbols, n_clones, seed=sd)
        tr = em(ch, x, a, n_iter)
        bps.append(float(tr[-1]))
        its.append(len(tr))
        if best is None or bps[-1] < min(bps[:-1]):
            best = ch
    return best, bps, its


def viterbi(chmm, x, a, n_iter: int = 100) -> list:
    chmm.pseudocount = 0.0
    out = _quiet(chmm.learn_viterbi_T, x, a, n_iter=n_iter)
    return out


def smoothed_T(chmm):
    """Restore pseudocount 2e-3 on the current counts so that held-out paths keep non-zero likelihood (a
    transition unseen in training would stop the forward pass at pseudocount 0)."""
    chmm.pseudocount = PSEUDOCOUNT
    chmm.update_T()


def posterior(chmm, x, a):
    """Forward messages: P(clone | x_0..t, a_0..t-1) is vals[t] on clones cols[t] (the clones of x_t; zero on
    every other clone). Also the held-out bits per step (-mean log2 likelihood)."""
    nc = chmm.n_clones
    k = int(nc[0])
    if not (nc == k).all():
        raise ValueError('posterior assumes one clone count for every symbol')
    ll, mess = ca.forward(chmm.T.transpose(0, 2, 1), chmm.Pi_x, nc, x, a, store_messages=True)
    loc = np.concatenate([[0], np.cumsum(nc)])
    return loc[x][:, None] + np.arange(k)[None, :], mess.reshape(len(x), k), float(-ll.mean())


def dense(cols, vals, thr: float = 1e-3):
    """(H (L, U) float32, used clone ids (U,)): the posterior over the clones whose mass exceeds thr at some step.
    A dropped clone is below thr everywhere, so the measures (activity rule, decoders) lose almost nothing."""
    keep = vals > thr
    used = np.unique(cols[keep])
    idx = np.searchsorted(used, cols)
    H = np.zeros((len(cols), len(used)), np.float32)
    rows = np.broadcast_to(np.arange(len(cols))[:, None], cols.shape)
    H[rows[keep], idx[keep]] = vals[keep]
    return H, used


def smoothed_clones(chmm, x, a) -> np.ndarray:
    return _quiet(chmm.decode, x, a)[1]
