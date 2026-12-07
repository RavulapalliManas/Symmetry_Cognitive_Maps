# 07 Learning rules other than full BPTT: credit-assignment horizon and over-folding

Method note. WebFetch returns text summarized by a small model. Quotes below are copied from that returned text, each 125 characters or fewer.
Tags: SUPPORTED (quote read in a fetched page), UNVERIFIED (page not opened or number not read), INFERENCE (mine).
Blocked or failed: eLife site pages (script error), PMC for Bittner/Milstein (reCAPTCHA), bioRxiv Levenstein 2024 (HTTP 429, twice). Europe PMC and bioRxiv full text worked for the rest.

## 1. Horizon table

| Rule | Effective credit-assignment horizon | Shape | Status |
|---|---|---|---|
| Full BPTT | Whole training sequence, limited by Jacobian spectrum (vanishing or exploding gradient) | Unbounded in principle | see 2.1 |
| Truncated BPTT, h steps | h steps, hard cutoff | Step | see 2.2 |
| e-prop (Bellec 2020) | Own-unit state memory: neuron time constant (adaptation: hundreds of ms to seconds); cross-neuron future influence dropped | Exponential, per synapse | see 2.3 |
| RFLO (Murray 2019) | Network time constant tau; degrades for very long tasks | Exponential | see 2.4 |
| BTSP (Bittner 2017; Milstein 2021) | Seconds around a plateau, both before and after | Asymmetric trace x instructive signal | see 2.5 |
| STDP on theta sweeps (George 2023) | Tens of ms in the rule (20 and 40 ms); behaviour seconds long is compressed into that window | Exponential, two-sided | see 2.6 |
| Fang 2023 SR rules | One time step in the rule; the horizon is set by network gain at retrieval, not by credit assignment | One-step | see 2.7 |
| Predictive coding (Whittington and Bogacz 2017; Millidge 2020) | Same as BPTT when run on the unrolled graph; not local in time | Unbounded, nonlocal | see 2.8 |
| Local predictive learning in CA3 (Chen 2024) | One step in the local variant | One-step | see 2.9 |

## 2. Evidence per rule

### 2.1 Full BPTT
- UNVERIFIED (search-result paraphrase only): Bengio, Simard, Frasconi 1994 IEEE TNN 5:157, doi 10.1109/72.279181. Search summary: "a trade-off between efficient learning by gradient descent and latching on information for long periods". Abstract not opened.
- Local code: /Users/manasvenkatasairavulapalli/Desktop/Research Work/NeuroAI/Symmetry_Cognitive_Maps/project5_symmetry/training/train.py builds `rollout_len = act_seq_len - k` and unrolls the whole sequence. INFERENCE: this is full BPTT over the stored trajectory length. I did not read the value of the sequence length. Read it from the dataset before any design.

### 2.2 Truncated BPTT and its bias
- SUPPORTED, https://ar5iv.labs.arxiv.org/html/1705.08209 (Tallec and Ollivier, "Unbiasing Truncated Backpropagation Through Time"): "the gradient estimate of truncated BPTT is biased" (abstract).
- SUPPORTED, same page, Section 1: "Intuitively, truncated BPTT has trouble learning dependencies above the range of truncation."
- SUPPORTED (search paraphrase of https://alphaxiv.org/abs/1702.05043): with a positive short-term and negative long-term influence, truncated BPTT can diverge unless the truncation span is much longer than the interaction range. Not opened.
- Cure: ARTBP (variable truncation with reweighting) and UORO (unbiased online). Both are candidate controls.

### 2.3 e-prop
- SUPPORTED, https://www.biorxiv.org/content/10.1101/738385v4.full : eligibility trace "collects in e-prop all online computable factors of the loss gradient that just involve neurons j and i."
- SUPPORTED, same page: the online learning signal uses a partial derivative "instead of the online not available total derivative." The approximation "ignores these indirect influences" (effects of a spike on the loss through other neurons' later spikes). It "blocks the flow of gradient information along route ii"; the trace keeps route i (the neuron's own slow hidden variables).
- SUPPORTED, same page: slow traces create "highways into the future" and let credit reach back about 1050 ms in a 2250 ms task. The slow trace component "decays with the typical long time constant of firing rate adaptation."
- SUPPORTED, same page: e-prop "learns slower than BPTT, but tends to approximate the performance of BPTT."
- Not in that fetch: any comparison with truncated BPTT. UNVERIFIED whether the paper has one. The last 31k characters of the page were not read.
- INFERENCE: for a non-spiking leaky RNN, route i is the unit's own leak path (diagonal recurrent Jacobian). The horizon is about the unit's leak time constant, not the network's. Memory stored in loops between units gets no credit along the loop.

### 2.4 RFLO
- SUPPORTED, https://www.ebi.ac.uk/europepmc/webservices/rest/PMC6561704/fullTextXML (Murray 2019 eLife): "the local approximation is essentially fully responsible for the performance difference between RFLO and BPTT". Random feedback alone gives "no significant loss in performance".
- SUPPORTED, same page: "BPTT shows an advantage, however, when the number of timesteps became very large." Cause given: "accumulation of small errors in the estimated gradient of the loss function over many timesteps".
- SUPPORTED, same page (summarizer wording): eligibility trace timescale matches the RNN time constant tau. The paper proposes an auxiliary loop that chains short learned "syllables" for long behaviour.

### 2.5 BTSP
- SUPPORTED (search result text, not page): BTSP "rapidly modifies synaptic inputs active within a seconds- long time window around the plateau potential."
- SUPPORTED, https://www.ebi.ac.uk/europepmc/webservices/rest/PMC8776257/fullTextXML (Milstein 2021): "the time window for plasticity induction by BTSP extends for seconds around each plateau." Binned analysis spans "from –4 to +4 s."
- SUPPORTED, same page: a dendritic plateau acts as "the delayed factor that converts synaptic ETs into changes in synaptic strength." The text says "the asymmetric time course of BTSP caused the population representation of the goal in the model to peak before the goal location itself."
- SUPPORTED, same page: a test with "shorter values (100 ms) for the decay time constants". UNVERIFIED: the default tau_ET and tau_IS values (not in the part I read).
- UNVERIFIED: Bittner 2017 time numbers. The PDF extract had only fragments, for example "A different form of synaptic plasticity". Search summary says single-trial place field formation from inputs active seconds before and after.
- SUPPORTED (search result text): a model with seconds-long LTP and LTD traces converted by an instructive plateau (Shouval and Cone 2021, https://modeldb.science/266868).
- INFERENCE: BTSP has no gradient. The trace is on presynaptic activity, the gate is a plateau event. A pRNN version needs a gate; the natural candidate is a rectified prediction error (surprise).
- I found no BTSP model of the successor representation or of a pRNN. Search negative, not conclusive.

### 2.6 STDP with theta phase precession
- SUPPORTED, https://www.biorxiv.org/content/10.1101/2022.04.20.488882v1.full (George et al.): "We matched the STDP plasticity window decay times to experimental data," tau_pre = 20 ms, tau_post = 40 ms (summarizer wording).
- SUPPORTED, same page: phase precession "brings behavioural effects into the millisecond domain of STDP." The model forms associations between cells "separated by behavioural timescales much larger than that of STDP."
- SUPPORTED, same page: the target discount timescale is tau = 4 s, "to match relevant behavioural timescales".
- SUPPORTED, same page: "The STDP successor features described here are unlikely to converge analytically to the true TD successor features." Without theta sweeps STDP "fails to learn a successor representation reflecting the current policy unless that policy is approximately unbiased." Fit R2 0.74 in 2D vs 0.87 in 1D.
- INFERENCE: the horizon here is built by compressing the input sequence, not by a long trace. It is an input-side trick that moves a 4 s horizon inside a 40 ms window.

### 2.7 Fang et al. 2023
- SUPPORTED, https://www.ebi.ac.uk/europepmc/webservices/rest/PMC10019889/fullTextXML : potentiation is "a temporally asymmetric potentiation term that counts states that occur in sequence"; "the update rule (Equation 4) uses information local to each neuron."
- SUPPORTED, same page: "the system can retrieve successor representations of varying predictive strengths by modulating the gain factor γ."
- SUPPORTED, same page: "equivalence is only reached in the asymptotic limit of learning". "The dynamics become unstable when γB exceeds 0.6."
- INFERENCE, important for us: the weights learn one-step transition statistics over a fixed state basis. The state basis is the input. Two places with identical input features get identical SR rows. This rule family cannot create or lose a latent state. It reproduces the exact fold by construction and cannot show over-folding, because it never infers hidden state from history.

### 2.8 Predictive coding
- SUPPORTED (search summary only): Whittington and Bogacz 2017 (https://pmc.ncbi.nlm.nih.gov/articles/PMC5467749/) show a predictive coding network with local Hebbian plasticity approximates backprop. Feedforward case. Not opened.
- SUPPORTED, https://ar5iv.labs.arxiv.org/html/2006.04182 (Millidge, Tschantz, Buckley): "Analogously we trained the predictive coding RNN and LSTM by applying predictive coding to the unrolled computation graph."
- SUPPORTED, same page: "BPTT requires updates to proceed backwards through time from the end of the sequence to the beginning." "The only biological implausibility remains the BPTT learning scheme." LSTM divergence from true gradient "grows roughly linearly with sequence length" (summarizer wording); about 200x cost.
- INFERENCE: predictive coding on the unrolled graph keeps the BPTT horizon. It is a control on implementation, not a different horizon. It adds nothing to the horizon question.

### 2.9 Local predictive learning of hippocampal sequences
- SUPPORTED, https://www.biorxiv.org/content/10.1101/2022.05.19.492731.full (Chen, Zhang, Cameron, Sejnowski; Neuron 2024): "CA3 was trained as a self-supervised recurrent neural network to predict its next input."
- SUPPORTED (summarizer wording), same page: the main model uses BPTT. The local alternative ("predictive recirculation") truncates the temporal gradient "to the current time step" and was shown on a 6-step sequence. Authors say the truncation may make long sequences hard to learn.
- I found no 2025 paper that trains a recurrent predictive place-cell network with a local rule on gridworld-scale data. Search negative, not conclusive.

### 2.10 The pRNN source
- UNVERIFIED: Levenstein et al. 2024 (https://www.biorxiv.org/content/10.1101/2024.04.28.591528). Fetch hit HTTP 429. I did not read its training section. Read it before launch to confirm unit type (leak, nonlinearity) and sequence length.

## 3. Does horizon predict which distinctions survive?

Hypothesis H (INFERENCE): a distinction is retained only if the first prediction that depends on it lies within the rule's effective horizon behind the point where the cue is written into the hidden state. Call that gap the payoff delay d, in steps.
Reasoning. The cue is written at entry. The write weights (cue input to hidden) receive gradient only through the path from the later loss back to the write. If that path is longer than the horizon, the weights get zero (truncation) or decayed (traces) gradient. The distinction then falls under the loss-minimizing merge.

Support and gaps:
- Internal, not traced here: the sparse room report at rate 0.008 raised room retention from 0.009 to 0.668 (n = 6 per arm) under full BPTT, per the context file. Full BPTT has no horizon cutoff. So payoff, not horizon, explains that result at full BPTT. H predicts nothing different there. H adds a prediction only when d exceeds the horizon.
- The "door effect" (distinction kept longer near doors) fits H if d shrinks near doors. I did not test it.
- No paper I found varies horizon against payoff delay for retention of a weak latent cue. Prior art is general: Bengio 1994 (UNVERIFIED), Tallec bias (SUPPORTED), RFLO long-task loss (SUPPORTED), e-prop delay results (SUPPORTED).
- Competing explanation: capacity, weight decay, or optimizer choices (Schaeffer, Khona, Fiete 2022). H must beat it. Only a horizon x delay interaction does that: retention should depend on h only when d > h.

Predictions by rule (INFERENCE, all could fail):
- Exact-symmetry fold. Information absent from the input cannot be recovered by any rule. Predict unchanged fold under all rules, with possible slower convergence. If a rule separates symmetric places, I have a leak in the input.
- Truncated BPTT at h: retention of a cue with delay d is near its full-BPTT value for h >= d and near the no-payoff floor for h < d. Expect a soft edge because of rollout length k. Compute the edge location from the loss targets, not from k alone.
- e-prop (route ii dropped): retention near the floor when d exceeds the leak time constant of single units, even with payoff, because the cue must live in a loop across units. Retention can exist if some units carry long leak constants.
- BTSP-like with tau_ET: retention step at d about tau_ET, no dependence on recurrent loop credit. Asymmetry predicts credit to inputs after the cue as well, which can retain distinctions written after the surprise.
- SR rules (Fang, George): no over-folding possible, as in 2.7.

## 4. Ending

### (1) What is established
- Truncated BPTT is a biased gradient estimate that neglects dependencies longer than the span (Tallec and Ollivier).
- e-prop drops the route through other neurons' later activity and keeps the unit's own slow state; it learns slower than BPTT.
- RFLO matches BPTT on short tasks, loses on very long ones.
- BTSP acts over seconds around a plateau, asymmetric in time. STDP in George et al. acts over 20 and 40 ms and uses theta compression to span 4 s.
- Fang et al.'s rules learn one-step transitions; horizon comes from gain at retrieval.
- Predictive coding on the unrolled graph reproduces BPTT and is not local in time.

### (2) What is open
- Whether retention of a weak latent cue in a predictive RNN depends on horizon, rule type, or payoff alone. No paper found.
- The default BTSP tau_ET and tau_IS (not read), and the exact Bittner 2017 numbers.
- Whether e-prop with a symmetric or random feedback learns pRNN-style place codes at all in our gridworld. No paper found.
- Our own BPTT sequence length and the pRNN unit type (code and Levenstein text not fully read).

### (3) Prior-art risk for over-folding
- Medium. "Long-range credit assignment limits what a recurrent net remembers" is Bengio 1994 and the Tallec line. Do not claim horizon limits as new.
- What can stay new: the measurement of retention against the exact history-based Bayes ceiling, and the interaction of payoff delay with horizon.
- Chen 2024 already states that truncating the local rule may hurt long sequences. Cite it.
- Raju 2024 and Duvelle 2021 remain the neuroscience risks from the context file.

### (4) Falsifiable experiments in the pRNN setup, ranked

1. Truncated BPTT horizon x payoff delay (cleanest).
   - Manipulation: truncation length h in {1, 2, 4, 8, 16, 32, full} with sliding windows (burn-in of length h without gradient, loss on the next steps) so every step sees exactly h steps. Payoff delay d in {1, 2, 4, 8, 16} steps: place the first cue-dependent observation (a room report as in Round 5, rate fixed) d steps after entry.
   - Matched: optimizer, number of updates, seeds (6 per cell), forward pass with full hidden-state carry so memory is physically available.
   - Controls: full BPTT at each d (ceiling for retention); no-payoff arm (floor); chunked truncation with state reset as a contrast that removes memory physically; the exact Bayes ceiling for retention.
   - Prediction: retention R(h,d) is high iff h >= d, with edge near h = d. R is flat in h at fixed d <= h.
   - Falsifier: R independent of h at d = 16 (h = 1 retains as much as full). Then horizon is not the cause and capacity or regularization is.
   - Compute: 5 d values x 7 h values x 6 seeds = 210 runs at about one Round 5 run each (burn-in doubles the forward cost). I did not measure per-run cost. Cap threads at 4 and nice 19 on cpu-angad. Reduce to d in {2, 8, 16} and h in {1, 4, 16, full} (72 runs) for a first pass.

2. e-prop-style gradient (route ii blocked) against truncated BPTT at matched d.
   - Manipulation: stop-gradient on the recurrent input from other units while keeping the self-loop term, with symmetric feedback. In autograd this is a detach on the off-diagonal recurrent path, with an online loss at each step.
   - Controls: full BPTT; truncated BPTT at h = 32; a leak-constant sweep (tau in {2, 8, 32} steps) to test the single-unit memory account.
   - Prediction: retention near the floor for d beyond tau even at payoff, recovering as tau grows. A truncated-BPTT run with h >= d keeps retention, so the two cutoffs separate.
   - Falsifier: e-prop retains as well as full BPTT at d = 16 with short tau. Then loop credit is not needed and the distributed-memory reading fails.
   - Compute: 3 tau x 3 d x 6 seeds = 54 runs plus controls, similar per-run cost. Confirm unit type first (2.10).

3. BTSP-like rule.
   - Manipulation: replace the recurrent and input updates with delta W_ij = ET_ij * IS_i, with ET a low-pass of presynaptic activity (tau_ET steps, optionally asymmetric) and IS a rectified prediction error. Readout trained by the delta rule.
   - Controls: shuffled IS timing; tau_ET sweep {2, 8, 32}; matched prediction loss at the end of training.
   - Prediction: retention step at d about tau_ET; shuffled IS gives the floor.
   - Falsifier: retention ignores tau_ET.
   - Compute: custom code, small hand-written loop, no autograd; cheapest per run but highest implementation risk. It may not reach pRNN-level prediction loss. If the final loss is far above BPTT, report that as a failure of the rule, not as folding. Rank third for that reason.

Experiment 1 alone answers the user's question for BPTT truncation. Run it before writing code for 2 and 3.
