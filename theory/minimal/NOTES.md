# L5: the minimal linear model of retention

This file holds the derivations for experiment L5 of the master spec (Part 8, "L5 The minimal model")
and of `docs/build_prompts.md`, Stage 6. Code: `process.py` (generative process), `modes.py` (per-mode
equations), `rnn.py` (simulation), `sweep.py` (grid), `analysis.py` (comparison, phase diagram, collapse
test). Tests: `tests/project7_retention/test_minimal_model.py`. Section 5 records the runs.

## 1. Sources and the exact equations used

Both papers were read from the primary source on 19 November 2026.

- Proca, Dominé, Shanahan, Mediano. "Learning dynamics in linear recurrent neural networks." ICML 2025,
  PMLR 267:49860–49902. PDF: `https://raw.githubusercontent.com/mlresearch/v267/main/assets/proca25a/proca25a.pdf`
  (landing page `https://proceedings.mlr.press/v267/proca25a.html`).
  - Section 2.1, Eqs. (1)–(4): the model $h_{t+1} = W_h h_t + W_x x_t$, $\hat y = W_y h_{t+1}$,
    $h_1 = 0$, the unrolled form $h_{t+1} = \sum_i W_h^{t-i} W_x x_i$, and the squared-error loss.
  - Section 2.2, Assumptions 1–3: whitened input ($\Sigma_{X_tX_t} = I$, $\Sigma_{X_tX_{t'}} = 0$),
    constant singular vectors of every $\Sigma_{YX_t}$, and a model aligned to them at initialisation.
  - Appendix M, Eq. (144): the T-output (autoregressive) loss. Eqs. (152), (154), (155): per-mode
    gradient flow for $a, b, c$. Eq. (156): the per-mode energy
    $E = \frac{1}{2\tau}\sum_\alpha\sum_t\sum_{i\le t}(s_{\alpha,t,i} - c_\alpha b_\alpha^{t-i} a_\alpha)^2$.
    Eq. (157): the exact input-output mode $u = ac$ with $b$ frozen and $a = c$ (the T-output form of
    Appendix C, Eq. (47)).
- Fokam, Akpevwoghene, Dawson. "How Temporal Correlations Shape Memory in Linear Recurrent Neural
  Networks." arXiv:2609.00420v1, 31 August 2026 (`https://arxiv.org/abs/2609.00420`). It is about memory in
  linear RNNs, as the spec says. It extends Proca et al. to inputs with a temporal covariance
  $\Sigma_{X_iX_j} = C_{ij} I$.
  - Assumptions 1–4 (Mathematical Setup). Eqs. (5)–(7): per-mode flow with the covariance inside the
    residual. Lemma 1, Eq. (8), and Appendix B, Eq. (B.4): the per-mode energy
    $E = \frac12\sum_i (s_i^2 - 2 s_i c b^{T-i} a) + \frac12 c^2a^2 \sum_{i,j} b^{T-i} C_{ij} b^{T-j}$.
    The expansion behind Eq. (B.4) holds for any $C$; stationarity ($C_{ij} = C_{|i-j|}$) is used only
    for Lemma 2.
  - Lemma 2, Eq. (9) (the memory boundary $s_{T-1}/s_T > C_{T-1,T}/C_{T,T}$) needs $s_T > 0$, a task that
    reads the newest input. In this process the newest input carries no payoff demand when $D \ge 1$, so
    Lemma 2 does not apply and is not used.

What is taken from each paper. From Proca et al.: the per-mode reduction and the T-output sum over
output steps (Eq. 156), and the closed form (Eq. 157). From Fokam et al.: the replacement of the identity
input covariance by a general diagonal $C$ (Eq. B.4). Our process needs that replacement because the cue
step has variance $1 + \mu^2$ and every other step has variance $\sigma^2$. The combination of the two
(the T-output sum with a non-identity $C$) is our adaptation; neither paper states it.

## 2. The generative process

Indices are 0-based. One episode has $T = 16$ input steps, $t = 0, \dots, 15$, and observations
$o_0, \dots, o_{16}$. The cue step is $t_0 = 2$.

1. Position. Actions $a_t \in \{-1, +1\}$, each with probability 1/2, independent and known to the
   network. $p_0 = 0$, $p_{t+1} = p_t + a_t$. The position channel reports $q_t = p_t / \sqrt{T}$.
2. Hidden variable. $z \in \{-1, +1\}$ with probability 1/2, drawn once per episode.
3. Cue (precision $d'$). $u_{t_0} = \mu z + \xi$ with $\xi \sim N(0, 1)$ and $\mu = d'/2$, so the two
   classes of $z$ are $d'$ noise standard deviations apart. At every other step $u_t = \sigma \xi_t$.
4. Payoff (effect size $v$, delay $D$). $w_{t_0+D+1} = v z + \sigma\eta$. At every other step
   $w_t = \sigma\eta_t$. All $\xi, \eta$ are independent $N(0,1)$.
5. Network input $x_t = (q_t, a_t, u_t, w_t)$. Target $y_t = o_{t+1} = (q_{t+1}, u_{t+1}, w_{t+1})$:
   next-step prediction of every observation channel.

How position enters. The position target is $q_{t+1} = q_t + a_t/\sqrt{T}$. A linear network predicts it
exactly through the feedthrough path $W_yW_x$ (lag 0). Position is independent of $z$, $u$ and $w$.

The output at step $t$ reads inputs $x_0..x_t$; the input at step $i$ reaches it through $W_h^{t-i}$
(lag $t - i$). The payoff observation is the target of output $t_0 + D$, so the cue reaches it at lag $D$.
$D = 0$ means the payoff is the next observation after the cue, and no recurrence is needed.

Value. The ideal linear observer predicts $w_{t_0+D+1}$ from $u_{t_0}$ with gain
$\beta^* = v\mu/(1+\mu^2)$. Its payoff error drops by $v^2\mu^2/(1+\mu^2)$, so value is proportional to
$v^2$ as the spec requires. The one nonzero input-output correlation of the $z$ part is
$s = E[w_{t_0+D+1}\,u_{t_0}] = v\mu$.

### 2.4 Memory of z at payoff time, and the split time

Memory. $g_k = (W_yW_h^kW_x)_{w,u}$ is the network's lag-$k$ gain from the cue channel to the payoff
channel. The network's payoff prediction carries $E[\hat y_{t_0+D}\,z] = g_D\,\mu$, and the ideal linear
observer's carries $\beta^*\mu$. The memory of $z$ at payoff time is $M = g_D/\beta^*$: the fraction of
the ideal observer's use of $z$ that the network's own readout achieves. It is computed from the weights.
`test_generator_known_answer` checks the correlations it relies on.

Why not a free linear probe on the hidden state. The spec wording is "decodable from the hidden state".
A least-squares probe is invariant to the scale of the hidden state, and a linear RNN state is a linear
map of the input history. With 16 hidden units and small weights the probe recovers $z$ at the
ideal-observer accuracy $\Phi(\mu)$ at initialisation and when $v = 0$ (measured, section 5.4). So a free
probe cannot show "no memory when $v = 0$". We report the probe as a diagnostic and use $M$.

Split time. The first training time at which $M \ge \theta$ and stays there for 3 consecutive logged
samples, with linear interpolation at the crossing (`modes.split_time`). Training time is
$t_\theta = \text{lr} \times \text{step}$ (gradient-flow units, $\tau = 1$).

- Primary threshold: $\theta = 0.5\,M_\infty$, half of the per-mode model's asymptote (section 3.6),
  which depends on $D, d', \sigma$ and not on $v$.
- Secondary threshold: $\theta = 0.05$ (5 % of the ideal observer).

Why not a fixed threshold of 0.5. At $d' = 2$, $\sigma = 0$, $M_\infty = 0.250$ at $D = 1$ and $0.149$ at
$D = 2$ (`modes.asymptote`), so a threshold of 0.5 is never reached for any $D \ge 1$. A fixed low threshold
fails at $D = 0$: the initial value $M_0 = \epsilon^2/\beta^*$ exceeds 0.05 when $\beta^* < 0.2$. Cells
whose threshold is met at initialisation get split time 0 and are excluded from the collapse test.

## 3. Derivation of the per-mode equations

### 3.1 The loss

With $h_0 = 0$, $\hat y_t = \sum_{i=0}^{t} M_{t-i} x_i$ with $M_k = W_y W_h^k W_x$ (Proca Eq. 3, Fokam
Eq. 2). The training loss per network is the batch mean of $\frac12\sum_t \lVert y_t - \hat y_t\rVert^2$.
Its expectation is

$$
\mathcal L = \tfrac12\sum_t E\lVert y_t\rVert^2 - \sum_t\sum_{i\le t}\operatorname{tr}\!\left(M_{t-i}^\top \Sigma_{Y_tX_i}\right)
+ \tfrac12\sum_t E\Big\lVert \sum_{i\le t} M_{t-i}x_i\Big\rVert^2 ,
$$

with $\Sigma_{Y_tX_i} = E[y_t x_i^\top]$. Gradient descent with step lr on the batch loss is a stochastic
estimate of gradient flow on $\mathcal L$ with $\tau = 1$.

### 3.2 The statistics of the process

Input-output correlations. The $(w, u)$ entry of $\Sigma_{Y_tX_i}$ is $s = v\mu$ at $(t, i) = (t_0 + D, t_0)$
and 0 elsewhere. The position target correlates with the $q$ and $a$ inputs only. Every other entry is 0.

Input covariance. On the $u$ coordinate, $E[u_iu_j] = C_{ii}\delta_{ij}$ with $C_{ii} = \sigma^2$ for
$i \ne t_0$ and $C_{t_0t_0} = 1 + \mu^2$. The $u$ coordinate is uncorrelated with $q$ and $a$ at every
pair of times. One cross-channel correlation remains: $E[u_{t_0}w_{t_0+D+1}] = v\mu$ when the payoff
observation is fed back as an input (it is, unless `w_input=False`).

### 3.3 Assumptions, named

- A1, constant singular vectors (Proca Assumption 2, case 1; Fokam Assumption 1). The $(w,u)$ block of every
  $\Sigma_{Y_tX_i}$ is rank one with the fixed directions $e_w$ and $e_u$. Holds exactly.
- A2, input covariance on the mode (Fokam Assumptions 2–3, generalised). The $u$ coordinate has diagonal
  covariance $C$ over time and no correlation with any other input coordinate. Holds, with one violation:
  V1, the payoff input $w_{t_0+D+1}$ correlates with $u_{t_0}$. V1 does not enter the per-mode energy
  below, but it couples the $u \to w$ mode to a $w \to w$ path in the full network (section 3.7).
  Fokam's stationarity ($C_{ij} = C_{|i-j|}$) does not hold, because $C_{t_0t_0} \ne C_{ii}$. Eq. (B.4)
  does not need it.
- A3, aligned initialisation (Proca Assumption 3; Fokam Assumption 4). Holds at initialisation in
  `init='aligned'` (hidden unit 0 carries the mode, $a = b = c = \epsilon$, every other entry touching unit
  0, the $u$ input or the $w$ output is 0). Does not hold in `init='random'`.
- A4, gradient flow. Simulations use lr $\le 0.02$ and lr $\cdot 2s \le 0.02$.
- A5, population gradient. Simulations use fresh minibatches of 128 episodes, so the gradient is stochastic.
- A6, balanced modes $a = c$. Used only for the closed form of section 3.5.
- A7, decoupling. The position block shares no input or output coordinate with the mode and is independent
  of $z$, so under A3 its parameters live on other hidden units and do not enter the mode's energy.

### 3.4 The per-mode energy

Under A1–A3 and A7, $M_k$ restricted to $(w, u)$ is $c\,b^k a$. Insert it into the loss of 3.1. The data
term keeps the single pair $(t_0+D, t_0)$: $-s\,c\,a\,b^D$. The quadratic term is
$\frac12 c^2a^2\sum_t\sum_{i\le t} b^{2(t-i)} C_{ii}$, the T-output form (Proca Eq. 156) of Fokam's
regularisation term (Eq. B.4) with diagonal $C$. Collect equal lags $k = t - i$:

$$
E(a,b,c) = -s\,c\,a\,b^{D} + \tfrac12 (ca)^2 G(b), \qquad
G(b) = \sum_{k=0}^{T-1} w_k\, b^{2k}, \qquad
w_k = \sum_{i=0}^{T-1-k} C_{ii} = \sigma^2 (T-k) + (1+\mu^2-\sigma^2)\,\mathbf 1[k \le T-1-t_0].
$$

$w_k$ counts, for each lag, the variance of every cue-channel input that some output reads at that lag.
$G(b)$ is the price of holding the cue: any recurrence leaks the cue and the cue-channel noise into the
payoff-channel prediction at every lag, and the target there is noise of mean 0.
`test_energy_equals_population_loss_of_aligned_network` checks this formula against a Monte Carlo loss
(400,000 episodes, within 1 %).

### 3.5 The flow equations

$$
\dot a = c\,\big(s\,b^D - c\,a\,G(b)\big), \qquad
\dot c = a\,\big(s\,b^D - c\,a\,G(b)\big), \qquad
\dot b = s\,c\,a\,D\,b^{D-1} - \tfrac12 (ca)^2 G'(b).
$$

These are Proca Eqs. (152), (154), (155) for this $s_{t,i}$, with Fokam's covariance weights.
`modes.integrate` solves them with LSODA (relative tolerance $10^{-9}$).

Closed form with $b$ frozen and $a = c$ (A6). $\dot u = 2u(S - uG)$ with $S = s\,b^D$ and $G = G(b)$, so

$$
u(t) = \frac{S\,e^{2St}}{S/u_0 - G + G\,e^{2St}}
$$

(Proca Eq. 157 with $\sum_{t,i} b^{t-i}s_{t,i} \to S$ and $\sum_{t,i} b^{2(t-i)} \to G$).

### 3.6 Asymptotes

At fixed $b$ the energy is minimised by $u = ca = s\,b^D/G(b)$, giving $E = -s^2 b^{2D}/(2G(b))$. The
per-mode asymptote is

$$
M_\infty = \frac{u\,b^D}{\beta^*} = (1+\mu^2)\,\max_b \frac{b^{2D}}{G(b)} ,
$$

which does not depend on $v$: value sets how fast the mode learns, not where it ends. At $D = 0$ the
maximiser is $b = 0$ and $M_\infty = (1+\mu^2)/(1+\mu^2+\sigma^2(T-1))$, equal to 1 at $\sigma = 0$.

Unconstrained kernel. One real mode forces the kernel $g_k = u\,b^k$, so holding the cue to lag $D$ also
leaks it at every other lag. A full linear RNN with $N_h \ge D+1$ units can realise other kernels, for
example a delay line (a nilpotent, non-normal $W_h$), which lies outside A1–A3. If the kernel $g_k$ is
free, the loss in $g$ is $-s\,g_D + \frac12\sum_k w_k g_k^2$, minimised by $g_D = s/w_D$ and $g_k = 0$
otherwise:

$$
M_W = (1+\mu^2)/w_D ,
$$

equal to 1 at $\sigma = 0$ for every $D$. We call it the Wiener asymptote.

### 3.7 The two trivial limits

$v = 0$. Then $s = 0$, so $\dot u = -2u^2 G(b) \le 0$ and $u(t) = u_0/(1 + 2u_0Gt)$ at fixed $b$; also
$\dot b = -\frac12u^2G'(b)$ pulls $b$ toward 0. Nothing builds memory. In the full network the cue
channel predicts nothing, so the gradient on every cue-to-payoff path is minus a positive multiple of
that path; the same holds without A3.

$D = 0$. The payoff is read through $M_0 = W_yW_x$, which does not contain $W_h$. In the per-mode model
$\dot b = -\frac12u^2G'(b)$ only shrinks $b$, and $u$ follows the closed form with $b = 0$. Training
or freezing $W_h$ gives the same split time.

V1 and the full network. When the payoff observation is an input, $w_{t_0+D+1}$ correlates with the cue
leaked into later outputs (lags $k > D$). The gradient on the $w$-input to $w$-output path is then
nonzero even under A3, so the full network can leave the one-mode solution. The diagnostic run
`diag_no_w_input_aligned` removes V1 (`w_input=False`) to test whether this, rather than minibatch noise,
drives the departure measured in section 5.

### 3.8 Small initialisation and the split time

Rescale time by $1/s$ and write $\tilde u = u\,w_0/s$ and $r = s/w_0$. With $G(b) \approx w_0$ near the
origin,

$$
\frac{d\tilde u}{d\tau} = 2\tilde u\,(b^D - \tilde u), \qquad
\frac{db}{d\tau} = r\Big(D\,\tilde u\,b^{D-1} - \tfrac{w_1}{w_0}\,\tilde u^2\, b\Big),
\qquad \tilde u_0 = \epsilon^2/r,\; b_0 = \epsilon .
$$

So $s\,T_{\text{split}} = \Phi_D(r, \epsilon)$: $v$ enters both the clock ($s$) and the drive-to-cost
ratio $r$, and the function $\Phi_D$ differs between delays. Nothing in this form makes $\log T$
additive in $v$ and $D$. It does not by itself give a single combination either; section 4 tests that
numerically.

For $D \ge 3$, $b_0^D < \tilde u_0$ when $r < \epsilon^{2-D}$, so $\tilde u$ first decays,
$\tilde u \approx 1/(2\tau)$. Then $db/d\tau \approx rD\,b^{D-1}/(2\tau)$, which integrates to
$b^{2-D} = b_0^{2-D} - \tfrac12 rD(D-2)\ln(\tau/\tau_1)$. The mode escapes when the right side reaches 0:

$$
\ln(s\,T_{\text{split}}) \approx \frac{2}{r\,D(D-2)\,\epsilon^{D-2}} + \text{const}.
$$

This approximation predicts that, for $D \ge 3$, value and delay act through the single index
$r\,D(D-2)\,\epsilon^{D-2}$. The exact flow does not follow it (section 5.5: fitted slope 0.09 against
the predicted 2). Treat this paragraph as a failed approximation, not as a result.

## 4. The collapse test

Data: $\log_{10}T_{\text{split}}$ over the finite cells of the $(v, D)$ grid. Cells with $T = \infty$ (no
split within the horizon) or $T = 0$ (threshold met at initialisation) are excluded and counted.
`analysis.collapse_test` fits four descriptions and reports the root-mean-square residual (log10 units):

1. separable: $\log T = f(v) + g(D)$, one free value per $v$ level and per $D$ level (no interaction);
2. shift (single combination): $\log T = F(\log v - h(D))$, $F$ a cubic, $h$ free per $D$ level. This is
   the statement "$T$ depends on $v$ and $D$ only through $v/10^{h(D)}$";
3. geometric: the shift model with $h(D) = D\log_{10}\kappa$ (one discount factor per step of delay);
4. value only: $\log T = F(\log v)$.

Acceptance rule (set before the runs): a description holds if its residual is at most 0.04 log10 units
(10 % in $T$, the acceptance tolerance of L5); for simulated cells the bar is the larger of 0.04 and the
median seed standard deviation of $\log_{10}T$. "Separately" means description 1 holds; "through a
combination" means description 2 holds and description 1 does not.

Ground truth. `test_collapse_test_detects_a_combination` (data built as $F(v/10^{0.6D})$: shift residual
$< 10^{-3}$, recovered $\log_{10}\kappa = 0.6$, separable residual $> 0.05$) and
`test_collapse_test_detects_separable_effects` (additive data: separable residual $< 10^{-9}$, shift
residual $> 0.02$).

## 5. Runs and results (19 November 2026)

Host cpu-angad, `~/symm/repo`, 4 threads, nice 19. Results: `~/symm/results/project7/L5_20261119/`.
Each sweep directory has `manifest.json` (arguments, sha256 of every `theory/minimal/*.py`, host, time),
`cells.csv` (one row per network) and `ens_0.npz`. Analysis: `analysis/` (`summary.json`,
`agreement_{aligned,random}.csv`, `networks_*.csv`, `limit_D0_*.csv`, `phase_theory*.{csv,npz}`,
`phase_diagram.{pdf,png}`). Tests: `tests/pytest_minimal_model.txt`.

| Run | Command (module `theory.minimal.sweep`) | Networks | Wall time | Peak RSS |
|---|---|---|---|---|
| `reduced_aligned` | `--grid reduced --init aligned` | 225 | 48 min 30 s | 5.33 GB |
| `reduced_random` | `--grid reduced --init random` | 225 | 49 min 36 s | 5.26 GB |
| `limits_{trained,frozen}_{aligned,random}` | `--grid limits --steps 10000 [--freeze-wh]` | 4 x 24 | minutes | not recorded |
| `diag_no_w_input_aligned` | `--grid no_w_input --no-w-input` | 18 | minutes | not recorded |
| `analysis` | `theory.minimal.analysis` | | 1 min 50 s | 0.38 GB |

Settings: $N_h = 16$, $\epsilon = 0.1$, batch 128 fresh episodes per step, 100,000 steps,
lr $= \min(0.02, 0.01/s)$, $T = 16$, $t_0 = 2$, 3 seeds. Reduced grid: $v \in \{0, .25, .5, 1, 2, 4\}
\times D \in \{0..4\}$ at $d' = 2, \sigma = 0.2$, plus $v = 1$, $D \in \{0,1,2\}$ over
$d' \in \{.5, 1, 2, 4\} \times \sigma \in \{0, .1, .2, .4\}$ (75 cells).

The peak memory was 5.3 GB, above the stated bound of under 1 GB. The cause is the probe diagnostic, which
held 4,000 episodes for all 225 networks at once. `rnn.probe_decodability` is now chunked (16 networks);
the results above were made before that change, and the training path is unchanged.

The full grid (672 cells x 3 seeds x 2 initialisations = 4,032 networks) is estimated at 18 ensembles x
48.5 min x 4 threads, about 58 CPU hours. It was not run.

### 5.1 Agreement, aligned initialisation (the regime of A1–A3)

70 cells with $v > 0$ (`agreement_aligned.csv`). In 8 cells neither theory nor simulation splits by the
horizon (all $D \ge 3$ except $v = 2$, $D = 3$ and $v = 4$, $D = 3$). In the 62 cells where both split:

- 58 of 62 agree within 10 % (seed median); the largest error is 30 %.
- The 4 failures are $(v, D, d', \sigma) = (0.25, 2, 2, 0.2)$: 0.81; $(1, 1, 0.5, 0.4)$: 0.77;
  $(1, 2, 0.5, 0.4)$: 0.70; $(1, 2, 1, 0.4)$: 0.86 (ratio simulation/theory). In all 4 the simulation
  splits earlier.
- In 50 of the 62 cells the split comes before the network leaves the one-mode trajectory ($|M_{sim} -
  M_{theory}| > 0.1\,M_\infty$, sustained). All 50 agree within 2.9 %. The 12 others include all 4
  failures. This boundary is found from the simulation; the equations do not predict it.
- With the secondary threshold 0.05: 55 of 61 cells within 10 %, largest error 33 %.

### 5.2 Agreement, random initialisation (outside A3)

20 of 70 cells pass (seed median); largest error 71 % among the 62 cells where both split. In 2 cells
($v = 0.5$ and $1$, $D = 3$) the network splits (697 and 449) where the per-mode theory never does.
In 61 of 62 the network leaves the one-mode trajectory before the split.

### 5.3 Asymptote: the one-mode model fails, the Wiener asymptote holds

- In 42 of 70 aligned cells the final memory exceeds the per-mode asymptote $M_\infty$ by more than 10 %.
  In 62 of 70 it is within 5 % of $M_W$ (random initialisation: 64 of 70). The 8 aligned exceptions are
  the cells that never split.
- The final kernel is a delay line: at $v = 1$, $D = 1$, $\sigma = 0.2$ (diag run, seed 0)
  $g = (0.001, 0.395, 0.000, -0.001, \dots)$ against $s/w_1 = 0.391$; at $D = 2$, $g_2 = 0.400$ and every
  other $|g_k| \le 0.002$.
- V1 is not the cause. Without the payoff input the departure still occurs at a similar time (median of
  3 seeds, with and without the input): $v = 1, D = 1$: 16.3 and 16.5; $v = 2, D = 2$: 25.9 and 31.3;
  $v = 4, D = 2$: 10.5 and 10.3. We did not run full-batch training, so whether minibatch noise is needed
  to leave the one-mode solution is untested.
- Final memory does not depend on $v$: at $d' = 2$, $\sigma = 0.2$, $D = 1$ it is 0.778, 0.780, 0.782, 0.788,
  0.783 for $v$ = 0.25 to 4 ($M_W = 0.781$).

### 5.4 Trivial limits

- $v = 0$, no memory. Largest final $|E[\hat y_{pay} z]|$ = $7.2\times10^{-5}$ (aligned, 5 cells x 3 seeds;
  initial value 0.010) and $1.3\times10^{-4}$ (random). The free linear probe on the hidden state decodes
  $z$ at a seed-median accuracy of 0.835–0.844 in 9 of these 10 (cell, initialisation) pairs and 0.694 in
  one (aligned, $D = 4$); the ideal observer reaches $\Phi(1) = 0.841$. So the probe fails this limit.
- $D = 0$, no delay effect. Freezing $W_h$ changes the split time by a factor 0.999998–1.00013 (aligned,
  6 cells) and 0.99998–1.0012 (random). Aligned split times are 0.999–1.018 times the closed form
  (Proca Eq. 157 adapted, $b = 0$). At $\sigma = 0$ the final memory is 0.994–1.004 of the ideal observer.

### 5.5 Phase diagram and the collapse test

`analysis/phase_diagram.pdf`: per-mode split time over $v \in [0.1, 10]$ (21 values) x $D \in
\{0,1,2,3,4,5,6,8\}$ at $d' = 2$, $\sigma = 0.2$, horizon $10^5$; simulated cells overlaid.

Collapse residuals, RMS of $\log_{10}T$ (bar 0.04):

| Data | n cells | separable | shift (one combination) | geometric | value only |
|---|---|---|---|---|---|
| theory, $\epsilon = 0.1$, $D \ge 1$ | 74 | 0.188 | 0.028 | 0.121 | 1.28 |
| theory, $\epsilon = 0.1$, $D \ge 0$ | 95 | 0.289 | 0.070 | 0.129 | 1.46 |
| theory, $\epsilon = 0.05$, $D \ge 1$ | 57 | 0.159 | 0.020 | 0.099 | 1.16 |
| theory, $\epsilon = 0.2$, $D \ge 1$ | 99 | 0.207 | 0.041 | 0.125 | 1.32 |
| simulation, aligned, $D \ge 1$ | 12 | 0.069 | 0.016 | 0.039 | 0.61 |
| simulation, aligned, $D \ge 0$ | 17 | 0.145 | 0.035 | 0.072 | 0.83 |

Median seed SD of $\log_{10}T$ in simulation: 0.0033. Fitted shifts $h(D)$ (theory, $\epsilon = 0.1$,
relative to $D = 1$): 0, 0.585, 1.277, 2.096, 2.961 for $D = 1..5$; steps of 0.59, 0.69, 0.82, 0.86
decades. At $\epsilon = 0.05$ the steps are 0.81, 0.99, 1.11.

Reading. The separable description fails in every row. For $D \ge 1$ the split time depends on $v$
and $D$ through one combination, $v/10^{h(D)}$: the shift description passes at $\epsilon = 0.1$ (0.028),
at $\epsilon = 0.05$ (0.020) and in simulation (0.016). It fails narrowly at $\epsilon = 0.2$ (0.041).
With $D = 0$ included it fails on the theory grid (0.070) and passes on the coarser simulated grid (0.035).
The discount per step of delay is not constant (the geometric description fails on every theory grid),
it grows with $D$, and it depends on the initial scale.

Escape law of section 3.8 (`escape_law_eps*`): fitted slope of $\ln(sT)$ on its predicted index is 0.087
($R^2$ = 0.29, n = 32) at $\epsilon = 0.1$, 0.147 (0.46, n = 15) at 0.05, 0.118 (0.33, n = 60) at 0.2,
against a predicted 2. The approximation fails.

### 5.6 Choices the spec did not make

- Position is observed (scaled by $1/\sqrt T$) and predicted; it is learned through the feedthrough.
- Cue noise is unit variance at the reveal step (the $d'$ definition); $\sigma$ is the noise of every other
  observation entry, including the cue channel between reveals.
- $T = 16$ and $t_0 = 2$ for every $D$, so delay changes and the episode does not.
- Memory is the readout gain $M$, not a free probe (section 2.4). Split threshold $0.5\,M_\infty$,
  secondary 0.05, sustained 3 samples.
- Initial scale $\epsilon = 0.1$, $N_h = 16$; aligned and random initialisations both run.
- Delay is measured in recurrent steps: $D = 0$ means the payoff is the observation right after the cue.

## 6. Source check for the paper (21 November 2026)

Before citing in `paper/sections/06_theory.tex`, both sources were re-read from the primary text.
- Proca et al. 2025: PDF text (`proceedings.mlr.press/v267/proca25a.html`, PMLR 267:49860–49902). Section 2.2 states
  Assumption 1 (whitened input), Assumption 2 (constant singular vectors or eigenvectors) and Assumption 3 (aligned
  model). Appendix M states the T-output loss (Eq. 144), the per-mode flow (Eqs. 152, 154, 155), the energy (Eq. 156)
  and the exact input-output mode (Eq. 157). The numbering in section 1 above is correct.
- Fokam et al. 2026: arXiv HTML and PDF of v1 (31 August 2026). Lemma 1 (Eq. 8) gives the per-mode energy in the form
  of section 1, stated "given Assumptions 1–4"; Assumption 3 includes stationarity, C_ij = C_|i−j|. Lemma 2 (Eq. 9)
  needs s_T > 0. Appendix B, Eq. (B.4), was not read verbatim in this check. Correction to section 1: the claim that
  the B.4 expansion holds for any C is ours, not the paper's statement. The paper therefore cites Fokam et al. for the
  form only, and rests the non-stationary energy on `test_energy_equals_population_loss_of_aligned_network`.
