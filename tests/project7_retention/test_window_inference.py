"""Known answer of the windowed Bayes filter (analysis/weights/window_inference.py): a ring of n positions in two
copies (side 0 and 1), deterministic step +1, a cue that shows the side only at position 0, a blank view elsewhere.
At lag l (steps since the cue) the window-m posterior on side is certain when l < m and 1/2 when l >= m."""
import numpy as np
import scipy.sparse as sp

from project7_retention.analysis.weights import window_inference as wi


def _ring(n=7):
    N = 2 * n
    nxt = np.array([s - s % n + (s % n + 1) % n for s in range(N)])
    Ta = sp.csr_matrix((np.ones(N), (np.arange(N), nxt)), shape=(N, N))
    emit = np.array([1 + s // n if s % n == 0 else 0 for s in range(N)])         # 0 blank, 1 cue A, 2 cue B
    side = np.arange(N) // n
    YT = sp.csr_matrix((np.ones(N), (side, np.arange(N))), shape=(2, N))
    return N, Ta, emit, side, YT


def test_window_known_answer():
    n, T = 7, 30
    N, Ta, emit, side, YT = _ring(n)
    start = np.zeros(N); start[[3, n + 3]] = 0.5                                   # position 3, side unknown
    probs = np.ones((N, 1))
    PT, TT = Ta.T.tocsr(), [Ta.T.tocsr()]
    p = np.empty((T, N)); p[0] = start
    for t in range(T - 1):
        p[t + 1] = PT @ p[t]
    paths = np.array([3, n + 3])                                                   # one path per side
    S = np.stack([[(s0 - s0 % n) + (s0 % n + t) % n for t in range(T)] for s0 in paths])
    L = (emit[S][..., None] == emit[None, None, :]).astype(float)
    la = np.ones((2, T - 1, 1))
    for i in range(2):
        for t in range(T):
            pos = S[i, t] % n
            lag = pos if t >= 4 else None                                           # first cue at t = 4
            for m in (1, 2, 4, 8, 16, 32):
                post = wi.windowed_post(start, p, L, la, TT, PT, probs, YT, [i], [t], m)[0]
                if lag is None or lag >= m:
                    assert np.allclose(post, 0.5, atol=1e-12), (i, t, m, post)
                else:
                    assert np.isclose(post[side[S[i, t]]], 1.0, atol=1e-12), (i, t, m, post)
