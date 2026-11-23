# Predictive distance: definition, computation, limits

Owner of Part 2 theory (full-paper brief, 20 November 2026). Code: `project7_retention/analysis/geometry_g3.py`
(`world_distances`). Checks: `tests/project7_retention/test_geometry_g.py`. Status: draft; the statements
marked "checked" have a numerical test; the others are derivations not yet tested.

## 1. Setting

A world is a finite partially observable Markov chain (`pomdp/model.py`): states $s \in \{1..N\}$, a policy
$\pi(a \mid s)$, the policy matrix $P = \sum_a \mathrm{diag}(\pi(\cdot, a))\, T_a$, and state channels with
emission distributions $p_c(o \mid s)$. Write $O \in \mathbb{R}^{N \times D}$ for the stacked emission means of
the channels a learner receives, and $\Lambda \in \{0,1\}^{N \times C}$ for the one-hot emission code (states
with equal emission distributions share a code).

The ideal observer holds a belief $b_t$ over states. Its prediction of the observation $k$ steps ahead is
$b_t P^k \Lambda$ (a distribution over codes); its mean is $b_t P^k O$.

## 2. Definition

For two beliefs $b, b'$ (a known state is $e_s$):

$$
d_k(b, b') = \lVert (b - b') P^k O \rVert_2 ,
\qquad
\mathrm{TV}_k(b, b') = \tfrac{1}{2} \lVert (b - b') P^k \Lambda \rVert_1 .
$$

$d_k$ is the linear-kernel maximum mean discrepancy (MMD; Gretton et al. 2012) between the two $k$-step predictive
distributions. It is the quantity a squared-error predictor is sensitive to: if a network outputs the predicted
mean, the excess loss of confusing $b$ with $b'$ at horizon $k$ is $d_k(b, b')^2 / D$ (the oracle's $V_k$ in
`pomdp/oracle.py` is this quantity for a reset belief). A learner trained on horizons $1..H$ with equal weight
sees the aggregate $D_H^2 = \frac{1}{H}\sum_{k=1}^{H} d_k^2$. With one-hot features ($O = \Lambda$), $d_k$ is the
$L_2$ distance between the code distributions and is zero only when they are equal.

Computation for any layout: build $P$ from the transition tables and the policy, multiply $O$ by $P$ $k$ times
(sparse, $k \cdot \mathrm{nnz}(P) \cdot D$ operations), and take pairwise distances of the rows. For beliefs, take
the same rows weighted by the belief. Memory: $N \times D$ per horizon, plus the pairwise output.

## 3. Relations

- **Predictive equivalence (the zero point).** If $\mathrm{TV}_k(s, s') = 0$ for every $k \ge 0$, the two states
  are predictively equivalent: every future observation stream has the same distribution. If a permutation $g$ of
  the states commutes with $P$ and preserves the emission ($g P = P g$, $\Lambda_{g s} = \Lambda_s$), then
  $d_k(s, gs) = \mathrm{TV}_k(s, gs) = 0$ for all $k$. This is the quotient law. Checked: twins of the half turn in
  the s2 arena with a constant compass have $d_0 = d_1 = d_5 = \mathrm{TV}_5 = 0$; the full compass separates them.
- **Bisimulation.** Probabilistic bisimulation (Larsen and Skou 1991) of $P$ with labels $\Lambda$ refines
  equality of $\mathrm{TV}_k$ for all $k$ (`pomdp/derived.py`). Bisimulation metrics (Ferns et al. 2004) are a
  stricter, recursive version; $d_k$ is the simpler per-horizon quantity the predictive loss sees.
- **Successor representation.** The discounted sum $\sum_k \gamma^k P^k O = M O$, with $M = (I - \gamma P)^{-1}$,
  holds successor features of the observations. When every state has its own observation ($O = I$), the
  discounted predictive distance equals the SR distance $\lVert M_s - M_{s'} \rVert$ (Dayan 1993; Stachenfeld et
  al. 2017). So the SR is the predictive distance of a fully observed world: it keeps every distinction the
  transitions make and ignores aliasing.

## 4. Limits

**Slowly changing views (short range).** Let $O$ be Lipschitz along the state graph with constant $L_O$:
$\lVert O_s - O_{s'} \rVert \le L_O\, d_G(s, s')$. By Kantorovich–Rubinstein duality, for every unit vector $u$,
$|u^\top (e_s - e_{s'}) P^k O| \le L_O\, W_1(e_s P^k, e_{s'} P^k)$, so

$$
d_k(s, s') \le L_O \, W_1(e_s P^k, e_{s'} P^k) \le L_O \,(1 - \kappa)^k \, d_G(s, s')
$$

when the chain has Ollivier–Ricci curvature at least $\kappa \ge 0$ (Ollivier 2009). Where views change slowly
and smoothly, predictive distance is bounded by, and locally proportional to, graph distance: the two hypotheses
agree. They come apart where $L_O$ is large locally (a boundary, an occluder, a landmark edge) and where distant
states share views (aliasing). A test of the rule needs layouts that have both; the arenas used here do
(world-side Spearman between $d_5$ and Euclidean distance is 0.17 to 0.25 on 22 worlds,
`geometry_20261120/worlds.json`). Not yet checked numerically.

**Long horizons.** For an ergodic, aperiodic chain with stationary distribution $\mu$,
$e_s P^k \to \mu$ for every $s$, so $d_k(s, s') \to 0$ uniformly. If $P$ is diagonalisable with eigenvalues
$1 = \lambda_1 > |\lambda_2| \ge \dots$, right eigenvectors $\phi_j$ and left eigenvectors $\psi_j$,

$$
(e_s - e_{s'}) P^k O = \sum_{j \ge 2} \lambda_j^k \,(\phi_j(s) - \phi_j(s'))\, \psi_j^\top O ,
$$

so $d_k = O(|\lambda_2|^k)$, and after division by $|\lambda_2|^k$ the distance is set by the slowest modes that
modulate the observations ($\psi_j^\top O \ne 0$). At long horizons predictive distance therefore collapses onto a
few eigenvector coordinates of the chain: the same low-frequency geometry as the SR's leading eigenvectors, but
weighted by how strongly each mode changes what is seen. A learner whose horizon is long compared with the mixing
time $1 / (1 - |\lambda_2|)$ has little predictive signal to separate places, and what remains is coarse.
A periodic chain (for example a deterministic loop) does not converge; its distance oscillates with period.
Not yet checked numerically.

## 5. What the experiments test

- G3: the network's representational distance follows $d_k$ more closely than Euclidean, geodesic,
  transition-graph and SR distances, and more than plain visual similarity ($d_0$ on vision alone), by partial
  correlation and by prediction on held-out layout families.
- G1 and G2: the shape changes that move boundaries (stretching, a barrier, the Lee et al. partitions) move $d_k$;
  boundary-vector-cell models predict the same direction from distances to walls. The comparison asks which
  similarity matrix the networks follow.
- G4: field size against the scene's correlation length along the path (the $L_O$ above, in reverse).
- G5: which places merge is predicted by $d_k$ alone, with no geometric term.

## References (to check against the sources before the paper)

Dayan 1993 (Neural Computation 5: 613-624); Ferns, Panangaden and Precup 2004 (UAI); Gretton et al. 2012 (JMLR 13:
723-773); Larsen and Skou 1991 (Information and Computation 94: 1-28); Ollivier 2009 (Journal of Functional
Analysis 256: 810-864); Stachenfeld, Botvinick and Gershman 2017 (Nature Neuroscience 20: 1643-1653).
