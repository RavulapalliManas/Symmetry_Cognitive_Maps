# 08. Learning dynamics: why gradient-trained networks drop weakly predictive or long-range information

Tags: SUPPORTED = quote read on the page. UNVERIFIED = not opened or only a secondary source. INFERENCE = mine.
The fetch tool limits quotes to about 125 characters, so most quotes are short fragments.

## 1. Sources read

### Long-range credit assignment in RNNs

- Bengio, Simard, Frasconi 1994, IEEE Trans Neural Netw 5:157, doi 10.1109/72.279181. UNVERIFIED (primary not opened).
  - A search result reproduced the abstract: "They show why gradient based learning algorithms face an increasingly difficult problem as the duration of the dependencies to be captured increases. These results expose a trade-off between efficient learning by gradient descent and latching on information for long periods." This is a secondary copy.
  - The 1993 NIPS precursor (Bengio and Frasconi) gives the vanishing-gradient result. Same status, UNVERIFIED.
- Pascanu, Mikolov, Bengio 2013, https://arxiv.org/abs/1211.5063. SUPPORTED for the title and the clipping proposal: "We propose a gradient norm clipping strategy to deal with exploding gradients."
  - The abstract also covers vanishing gradients and a soft constraint for them (summary, not a quote).
- Zucchet and Orvieto 2024, https://arxiv.org/abs/2405.21064. SUPPORTED: RNNs "notoriously struggle to learn long-term memories". They argue sensitivity to parameter changes causes difficulty "even without exploding gradients".
- Tallec and Ollivier 2017, https://ar5iv.labs.arxiv.org/html/1705.08209. SUPPORTED: "However, truncation favors short-term dependencies: the gradient estimate of truncated BPTT is biased". Also: "Intuitively, truncated BPTT has trouble learning dependencies above the range of truncation." This is the most direct citation for our BPTT-truncation cause.
- Emami et al. 2021, "Implicit Bias of Linear RNNs", https://proceedings.mlr.press/v139/emami21b.html. SUPPORTED: the equivalent model causes "an implicit bias to elements with smaller time lags in the convolution". "The degree of this bias depends on the variance of the transition matrix at initialization". This bears on the initialization direction.
- Bordelon, Cotler, Pehlevan, Zavatone-Veth 2025, https://arxiv.org/html/2503.18754v1. UNVERIFIED beyond the search summary: linear RNNs learning long timescales follow one outlier eigenvalue when initial weights are small.
- Khajehabdollahi et al. 2023, https://arxiv.org/html/2309.12927v3. SUPPORTED: multi-head networks "develop longer timescales through recurrent connectivity"; the curriculum changes which timescale mechanism emerges and "the multi-head curriculum increases training speed and stability to perturbations". Training demands shape timescales.
- Livi 2026, https://arxiv.org/abs/2606.29519 (v1 28 June 2026, v3 18 August 2026). SUPPORTED from the abstract only: "if it fades too fast the dependence cannot be learned from finite data". A power-law fade "keeps the cost polynomial". Single-author preprint, not peer reviewed. I did not read the body.
- Searched and not found: a 2024 or 2025 paper by "Chen" on RNN memory of rare events; Khona/Fiete or Rajan work titled "how RNNs learn long timescales". Do not cite either.

### Feature competition and simplicity bias

- Pezeshki et al. 2021 (NeurIPS), "Gradient Starvation", https://arxiv.org/abs/2011.09468. SUPPORTED.
  - "Gradient Starvation arises when cross-entropy loss is minimized by capturing only a subset of features relevant for the task".
  - Fast, strongly correlated features starve others: "strongly-correlated and fast-to-learn features in training data".
  - The starved features are predictive: "despite the presence of other predictive features that fail to be discovered".
  - Setting: over-parameterized networks, cross-entropy, a competing feature that already drives the loss down.
- Shah et al. 2020, "The Pitfalls of Simplicity Bias", https://arxiv.org/abs/2006.07710. SUPPORTED: "SB of SGD and variants can be extreme: neural networks can exclusively rely on the simplest feature".
- Valle-Perez, Camargo, Louis 2019, https://arxiv.org/abs/1805.08522. SUPPORTED: the parameter-function map "should be exponentially biased towards simple functions". This is a prior-over-functions argument, not a dynamics argument.
- Geirhos et al. 2020, "Shortcut Learning", https://arxiv.org/abs/2004.07780. SUPPORTED (summary): shortcuts are "decision rules that succeed on standard benchmarks but fail under harder conditions". It is a diagnostic umbrella, not a mechanism.
- Hermann and Lampinen 2020, https://arxiv.org/abs/2006.12433. SUPPORTED via search summary: an easier, weakly predictive feature can suppress a more strongly predictive but more difficult one. This is the closest match to "drop a distinction that pays off".
- Refinetti, Ingrosso, Goldt 2023, "Neural networks trained with SGD learn distributions of increasing complexity", https://arxiv.org/abs/2211.11567. SUPPORTED: networks "initially classify their inputs using lower-order input statistics, like mean and covariance, and exploit higher-order statistics only later". The authors name it the "distributional simplicity bias".
- Saxe, McClelland, Ganguli 2019 PNAS, https://arxiv.org/abs/1810.10531. Abstract read: "exact solutions to this learning dynamics". UNVERIFIED: the claim that modes with larger input-output correlation singular values are learned earlier is from my memory and one search summary, not from the page. Check the body before citing.
- Saxe et al. 2018 ICLR, https://mlanthology.org/iclr/2018/saxe2018iclr-information. SUPPORTED: "no evident causal connection between compression and generalization". The compression claim depended on the activation function (tanh yes, ReLU no).

## 2. Is "dropping a rare or delayed payoff despite input support" an established phenomenon?

The phenomenon is established. No single name covers our case.

- Name 1: the long-term dependency problem (Bengio 1994). It applies when the payoff lies beyond the credit window. Established for gradient descent in RNNs.
- Name 2: gradient starvation (Pezeshki 2021). It applies when a competing feature already lowers the loss. Established for classification with cross-entropy. Not shown for RNN prediction.
- Name 3: simplicity bias, in the forms of Shah 2020 and Hermann and Lampinen 2020. These show the network keeps the easy feature and ignores harder predictive ones. Not specific to rarity or delay.
- Name 4: sample-size or signal-to-noise limit. A feature that pays off rarely produces a small expected gradient. I found no paper under this name. INFERENCE only.

INFERENCE on best fit:

- Over-folding at rate 0.008 is closest to gradient starvation plus simplicity bias in the Hermann and Lampinen form. The folded code is the easy solution. It leaves a small residual loss, and that residual is the payoff of the distinction.
- The sparse report fix (retention 0.009 to 0.668, n = 6 per arm) is what starvation predicts when the residual gain rises. It is also what a pure rate effect predicts. The two readings do not differ on this result.
- Vanishing long-range credit fits only if the payoff arrives later than the BPTT window or the k-step horizon. Our drop in retention could come from the cue-to-payoff gap. Check the window against the gap before choosing.
- Gradient starvation has one assumption that may fail: the theory is for a competing feature learned in a classification problem. In the pRNN, the "competitor" is the merged code itself. Do not claim starvation as the mechanism. Per global rule 5.4, a mechanism needs a test that could return "not because".

Prior-art note: I found no paper that studies a latent state distinction in a predictive RNN under rate, delay and size of payoff. That absence is from a few searches, not an exhaustive review.

## 3. What separates the candidate explanations

Define the payoff of a distinction as the loss gain from keeping it. Write rate r (events per step where the distinction changes the target), size s (loss gain per event), delay d (steps between the cue and the event).

| Explanation | Predicts retention depends on | Predicted fix |
|---|---|---|
| Weak expected gradient (rate and size) | the product r times s | raise either r or s to the same product |
| Long-range credit (Bengio, Tallec) | d relative to the BPTT window T | raise T above d, or use unbiased truncation |
| Gradient starvation | competitor loss falling over training; the signal shrinks as the merged code fits | remove or delay the competitor; decouple features |
| Capacity or regularization cost | a loss threshold set by weight decay, noise, hidden size | reduce the penalty |

## 4. Experiments (ranked)

All three assume the existing pRNN, n = 6 networks per arm, the room-retention metric from Round 5, and the Bayes ceiling already computed. Run on cpu-angad with BLAS/OMP threads = 4 and nice 19. Peak memory is set by your existing batch size; I did not inspect it.

### Experiment 1: factorial of rate, size and delay with a fixed BPTT window

- Manipulation: a report event reveals the room. Vary r in {0.002, 0.008, 0.032}. Vary d in {0, 8, 32} steps after the cue, with d = 0 as the current setting. Vary s by the magnitude of the reported observation change, not by the loss weight.
- Control: keep the BPTT window T and horizon fixed above the largest d. Add a no-report arm as the baseline (0.009 retention).
- Prediction that could fail: if the weak-gradient account holds, retention is a function of r times s. Arms with equal r times s but different r and s match each other. If the credit account holds, retention falls with d even at equal r times s. If neither holds, retention depends on r alone.
- Caveat on s (INFERENCE): scaling the loss weight is partly removed by Adam normalization. Change the observation magnitude instead.
- Compute: 3 x 3 x 3 arms x 6 = 162 networks. Scale the cost from your Round 5 per-network time. I did not read it.
- It could also return a null. If retention is flat across all three, rate, delay and size are not the cause. That would favor capacity or regularization.

### Experiment 2: BPTT window against delay

- Manipulation: fix r and s at the Round 5 values. Set d = 32. Vary T in {16, 32, 64}. Add an unbiased-truncation arm if an implementation of Tallec and Ollivier ARTBP exists (reuse, per the project rule; I did not search for code).
- Prediction that could fail: retention collapses when T < d and recovers when T >= d. If retention stays low at T > d, long-range credit is not the cause.
- Compute: 3 to 4 arms x 6 networks.

### Experiment 3: time course and hysteresis

- Manipulation: save checkpoints through training in the no-report arm and measure room retention at each one. Then take a network trained with the report, remove the report, and continue training.
- Prediction that could fail: starvation or simplicity bias predicts the distinction never forms, or forms early and decays as the merged code fits. A pure optimum argument (the cost exceeds the gain) predicts the distinction decays after removal even from a good start. Persistence after removal supports a local-minimum account and rules out "not worth keeping".
- Compute: reuses Experiment 1 checkpoints plus 6 continuation runs.

## 5. Summary

### What is established

- Gradient descent has trouble learning dependencies that span long durations (Bengio 1994, UNVERIFIED primary; Zucchet and Orvieto 2024).
- Truncated BPTT biases learning toward short dependencies (Tallec and Ollivier 2017).
- Easy or fast features can starve other predictive features in classification (Pezeshki 2021; Shah 2020; Hermann and Lampinen 2020).
- SGD learns low-order statistics before high-order ones (Refinetti 2023).
- Linear RNNs have an initialization-dependent bias to short lags (Emami 2021).

### What is open

- No source separates rate, size and delay of payoff in a predictive RNN.
- Starvation has not been shown for latent-state merging in prediction.
- The Saxe 2019 learning-order claim is not read from the page.

### Prior-art risk for over-folding

- Medium. The behavior has a known family of names, and a referee will say it is starvation or truncation bias. The novelty is the measurement against an exact Bayes ceiling in a spatial prediction task and the rate/delay/size separation, not the concept.
- Use "gradient starvation" or "long-term dependency problem" only after Experiments 1 and 2 pick one. Until then, say "retention tracks payoff" and cite both.

### Ranked experiments

1. Factorial of rate, size, delay (Experiment 1).
2. BPTT window against delay (Experiment 2).
3. Time course and hysteresis (Experiment 3).
