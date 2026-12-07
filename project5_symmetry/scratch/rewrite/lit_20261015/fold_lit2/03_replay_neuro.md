# Replay, abstraction and generalization: literature notes for the fold / over-folding paper

Scope: hippocampal replay and its role in abstraction. Tags: SUPPORTED (quote read on the page), UNVERIFIED (could not open the primary page; only a search snippet or secondary text), INFERENCE (mine).
Fetch tool limits quotes to 125 characters, so quotes are short. Bold labels avoided on purpose.

## 1. Sources and what they say

### Liu, Dolan, Kurth-Nelson, Behrens 2019, Cell 178:640 (human MEG replay)
- URL: https://pmc.ncbi.nlm.nih.gov/articles/PMC6657653
- SUPPORTED. "Replay did not simply recapitulate visual experience"
- SUPPORTED. "A sensory code of object representations was preceded 50 ms by a code factorized into sequence position and sequence identity."
- SUPPORTED. "this factorized representation facilitates the generalization of a previously learned structure"
- SUPPORTED (page text, paraphrased by the reader tool). Structure codes and object codes are decoded separately and the structure code precedes the object code by about 50 ms. n = 21 and 22 participants. Replay strength did not correlate with behavior.
- Caveat quoted: "we cannot be certain the same causal role exists for the factorized replay described here" (SUPPORTED).
- Relevance: replay keeps structure and sensory identity in separate codes. It neither merges nor separates identical-looking states by itself. The structure code is shared across objects, so replay here supports sharing across instances that have the same structure (a fold on purpose).

### Mattar and Daw 2018, Nat Neurosci 21:1609 (prioritized memory access)
- URL: https://pmc.ncbi.nlm.nih.gov/articles/PMC6203620
- SUPPORTED. Gain: "The gain term quantifies the increase in discounted future reward expected from a policy change at the target state"
- SUPPORTED. Need: "The need term measures the discounted number of times the agent is expected to visit the target state"
- SUPPORTED. "backups can sometimes construct trajectories not previously traversed continuously by the agent"
- SUPPORTED. "replay tends to represent rewarding areas of the environment, in comparison to similar but unrewarding areas"
- SUPPORTED. Limitation: "Because these environments are stationary and deterministic, we omitted uncertainty from the model."
- SUPPORTED. Tabular, not function approximation: "the effect of a backup on state-action pair (sk,ak) is localized at a single state for punctate representations"
- Relevance: priority = need x gain. Replay is spent where it changes decisions. The model has no state abstraction and no aliasing. This matches our finding that retention follows payoff (INFERENCE).

### Gupta, van der Meer, Touretzky, Redish 2010, Neuron 65:695
- URL: https://pmc.ncbi.nlm.nih.gov/articles/PMC4460981
- SUPPORTED. "Current hypotheses imply that replay should straightforwardly reflect recent experience."
- SUPPORTED. "Additionally, we observed the construction of never-experienced novel-path sequences."
- SUPPORTED. "rat R153 constructed at least 11 never-experienced shortcut sequences". 19 shortcut sequences, 8 sessions, 3 rats (reader-tool summary of the page).
- SUPPORTED. "the information available for transfer is more reflective of the entire set of navigationally available paths"
- Drawback: the page says the novel sequences were rare ("Although they were rare").

### Stella, Baracskay, O'Neill, Csicsvari 2019, Neuron 102:450
- URL: https://research-explorer.ista.ac.at/record/6338
- SUPPORTED. "random trajectories of varying lengths and timescales were reactivated, resembling that of Brownian motion of particles."
- SUPPORTED. "hippocampal circuits are able to generate random trajectories of any recently active map by following diffusion dynamics."
- SUPPORTED. "the exact behavioral experience is not reactivated."
- Relevance: replay samples the map, not the behavior. If the map is folded, the sample is a walk on the quotient (INFERENCE).

### Ólafsdóttir, Barry, Saleem, Hassabis, Spiers 2015, eLife 4:e06063
- URL: https://pmc.ncbi.nlm.nih.gov/articles/PMC4479790/
- SUPPORTED. "viewing the delivery of food to an unvisited portion of an environment" gave off-line preplay of that region.
- SUPPORTED. "Such 'preplay' was not observed for an unrewarded but otherwise similar portion of the environment."
- Drawback (SUPPORTED, decision letter): only some animals individually showed significant preplay.
- Related, UNVERIFIED beyond the search snippet: Ólafsdóttir, Carpenter, Barry 2017 Neuron 96:925 (https://pmc.ncbi.nlm.nih.gov/articles/PMC5697915). Snippet says replay content is biased to the current route near movement and unbiased in long immobility.
- Relevance: replay content is reward-biased between otherwise similar places. This is a biological case of "keep the distinction when it pays".

### Karlsson and Frank 2009, Nat Neurosci 12:913 (two similar W-mazes)
- UNVERIFIED (nature.com page blocked; only search snippets). Snippet: "the spike content of SPW-Rs also reflected place field sequences of the other maze"
- Snippet: remote replay "as common as local replay of the current environment".
- Relevance: the closest data to "does the animal replay the wrong place". The mazes differ in orientation and have separate templates. Replay of the other maze occurs. This is not an identical-compartment test.

### Joo and Frank 2018, Nat Rev Neurosci 19:744
- URL: https://pmc.ncbi.nlm.nih.gov/articles/PMC6794196
- SUPPORTED. "Systems consolidation is also associated with the extraction from specific episodes of general features or rules."
- SUPPORTED. "replay in sleep is a less accurate recapitulation of awake activity patterns."
- SUPPORTED. Only about 10 to 40 percent of SWRs meet replay criteria (reader-tool paraphrase of the page).
- SUPPORTED. Replay can represent "remote trajectories, defined as those that begin far from the animal's location."
- The review does not discuss ambiguous or perceptually similar locations (reader tool read only the first 100,000 of 240,116 characters, so this negative is partial).

### Levenstein, Efremov, Henha Eyono, Peyrache, Richards 2024, bioRxiv 10.1101/2024.04.28.591528 (pRNN)
- Full text blocked (403, and the PDF exceeds fetch size). Abstract-level only.
- SUPPORTED (Europe PMC record, abstract excerpt). "Offline simulations only emerged in networks that used recurrent connections and head-direction information"
- SUPPORTED (Sainsbury Wellcome Q&A, https://www.sainsburywellcome.org/qa/replaying-past-predicting-future-new-model-hippocampus). "the model had to predict not just the next moment but several steps into the future."
- SUPPORTED (same page). "We didn't have any learning during sleep in our models, we just studied how activity was generated in the offline mode."
- SUPPORTED (same page). The offline mode produced "paths untaken".
- UNVERIFIED. Search snippet says offline trajectories had wake-like statistics, replayed recent locations, and could be steered by a virtual head-direction signal.
- Consequence for us: in the Levenstein pRNN, replay is pure generation from a trained network. It has no consolidation. Any "replay training" in our paper is an addition, not a reproduction.
- Follow-up, UNVERIFIED (PDF unreadable): Casco-Rodriguez, Krishna, Baraniuk, "Leakage and Second-Order Dynamics Improve Hippocampal RNN Replay", arXiv:2602.18401.

### Krishna et al., "Sufficient conditions for offline reactivation in recurrent neural networks", ICLR 2024 (arXiv 2505.17003)
- URL: https://arxiv.org/html/2505.17003v1
- SUPPORTED. Noisy RNNs optimized for state estimation "cause the network to revisit state configurations observed during periods of online activity"
- SUPPORTED. Conditions: "the network must implement a noisy, continuous-time dynamical system" and "the network must be solving a state variable estimation task near-optimally".
- SUPPORTED. Quiescent outputs "do not tile space as uniformly as was observed during the active phase."
- SUPPORTED. "our theory does not yet explain how this phenomenon emerges" (about transition structure).
- The page does not discuss aliasing. The theory matches the quiescent stationary distribution to the online one.
- Note the venue: the ICLR 2024 page exists; the arXiv posting is 2025. The task prompt called it "2024"; the ICLR record supports 2024.
- Inference for us: the sampled distribution is the online distribution over network states. For a folded network the online distribution lives on X/G, so the offline sample cannot carry partner identity. Near-optimal estimation is also a condition. An over-folded network is not near-optimal against the history-based Bayes ceiling, so the theorem's premise fails there (INFERENCE).

### Brain-like replay in RL agents (Wang et al. style, arXiv 2402.01467)
- URL: https://arxiv.org/html/2402.01467v2
- SUPPORTED. "Our design avoids complex assumptions and enables replay to emerge naturally within a task-optimized paradigm."
- The page does not mention aliased states.

### Bakermans, Warren, Whittington, Behrens 2025, Nat Neurosci (doi 10.1038/s41593-025-01908-3)
- URL: https://pmc.ncbi.nlm.nih.gov/articles/PMC12081289/
- SUPPORTED. "We predict a role for hippocampal replay in building and consolidating these compositional memories."
- SUPPORTED. "replay events from newly discovered landmarks induce and strengthen new remote firing fields."
- SUPPORTED. "these rate map changes generalize across home well locations, affording compositional reconfiguration when the environment changes."
- SUPPORTED. "Replay will therefore build noisy, but unbiased, memories." (path-integration noise)
- SUPPORTED. Limit: applies "when worlds can be composed perfectly from existing primitive building blocks"
- The visible text has no aliasing, repetition or symmetry discussion (first 100,000 of 145,146 characters read).
- Relevance: replay here is a learning rule that writes new fields. It uses a vector-to-landmark primitive that is shared across locations. That is a deliberate fold over translations, kept consistent by structure.

### Kurth-Nelson et al. 2023, Neuron 111:454, "Replay and compositional computation"
- URL: https://arxiv.org/abs/2209.07453v2
- SUPPORTED (abstract only). Replay as binding objects to "generalizable roles" and stringing them into compound statements.
- The abstract does not address merging versus separating similar states. Full text unread (PDF exceeded fetch size).

### Complementary learning systems
- Kumaran, Hassabis, McClelland 2016, TiCS 20:512. UNVERIFIED at full-text level (PDF unreadable by the fetch tool). Search snippet: replay allows "goal-dependent weighting of experience statistics" and "recurrent activation of hippocampal traces can support some forms of generalization".
- McClelland, McNaughton, O'Reilly 1995, Psych Rev 102:419. UNVERIFIED at full-text level. Snippet and later reviews: interference is avoided by interleaved learning. New information consistent with existing structure can be assimilated quickly.
- Relevance: CLS replay is replay of stored episodes (a buffer) interleaved with new data. That is different from generating sequences from the network's own dynamics (Levenstein, Krishna).

### Repeated or identical environments (place cells, no replay)
- Spiers et al. 2015 (https://pmc.ncbi.nlm.nih.gov/articles/PMC4400414): page blocked. Search snippet: place fields "showed a high degree of spatial repetition with a slight degree of rate-based discrimination", not reduced by experience (UNVERIFIED).
- Dudchenko and colleagues: head-direction lesions raise repetition (https://www.ncbi.nlm.nih.gov/pmc/articles/PMC5607353/, snippet only, UNVERIFIED).
- Duvelle 2021 and Raju 2024 are in the project context file. I did not reopen them.

## 2. Answers to the questions

Does replay merge or separate similar states?
- Established: replay content follows task relevance and reward (Ólafsdóttir 2015; Mattar and Daw 2018) and follows learned structure rather than sensory order (Liu 2019). None of the papers measures replay as a merge or separate operation on aliased states.
- INFERENCE: in the generative view (Stella 2019; Krishna 2024; Levenstein 2024) replay reads out the existing map. It cannot split what the map has merged. In the consolidation view (CLS; Bakermans 2025) replay writes into the map. It can split or merge depending on what the replayed episodes contain.

Is there data on replay content in symmetric or repeated environments (do rats replay the wrong compartment)?
- No direct data found. I searched for replay decoded in visually identical compartments and found none (two searches, one extended). Absence in my search is not proof of absence in the literature.
- Closest data: Karlsson and Frank 2009 (two similar mazes, replay of the other maze occurs; UNVERIFIED primary text). Place-field repetition in identical compartments exists (Spiers 2015; Duvelle 2021), but those papers record place fields, not replay.
- Consequence: a replay-in-repeated-compartments experiment would be new. It is also hard in vivo. A decoder trained on compartment A fields will also fit compartment B when fields repeat, so replay "of the wrong compartment" cannot be distinguished from replay of a shared field. Continuity across doors and head direction is the available discriminator (INFERENCE).

Do folded maps replay symmetric partners interchangeably?
- INFERENCE, by construction: in an exactly folded network, partner places have identical hidden states, so a rollout cannot tell them apart. A generated trajectory is a walk on X/G. Interchangeable is an identity, not a finding. A test would be uninformative (cf. CLAUDE.md 5.6).
- The informative case is approximate symmetry. There, the question is whether the replay rollout keeps the two partners separate to the degree the awake network does. If offline decoding of room identity from generated rollouts drops below online decoding, then replay reads out a lossier map than waking activity. That is a measurable gap.

Does replay training reduce or increase over-folding?
- No paper tests this. INFERENCE with two cases.
- Self-generated rollouts as training data (offline rollout): the generator is the network. Information about room identity that the network has dropped is not in the generated data. Training on it can only reinforce the existing merge (data-processing argument). Prediction: no gain in room retention, possible loss.
- Replay of stored real episodes (CLS or Mattar and Daw style buffer): the stored episode contains the entry-time room cue and the later aliased observations in one sequence. Replaying it gives a gradient path from the later prediction error back to the entry cue without the truncation window of online BPTT. This attacks the candidate cause named in the context file (Bengio 1994 credit assignment). Prediction: raises retention. Prioritizing by need and gain would pick the aliased sequences, since prediction error is highest there (INFERENCE).
- Replay could also increase over-folding if it replays the high-frequency, low-gain majority of the data and drowns the rare distinction-bearing episodes (Gupta 2010 reports that rarely visited paths were replayed more often, which suggests the brain counters this).

## 3. Closing sections

### (1) What is established
- Replay content is not a copy of behavior (Gupta 2010; Stella 2019; Liu 2019).
- Replay is biased toward reward and relevance (Ólafsdóttir 2015; Mattar and Daw 2018).
- Replay can include unexperienced shortcut paths (Gupta 2010; Mattar and Daw 2018), though rarely in the Gupta data.
- A pRNN reproduces offline replay only with recurrence, head direction, and multi-step prediction (Levenstein 2024, abstract level).
- Task-optimized noisy RNNs revisit online states offline (Krishna 2024).
- Place fields repeat across identical compartments (Spiers 2015; Duvelle 2021).

### (2) What is open
- No data on replay content in identical or symmetric compartments.
- No test of whether replay merges or separates aliased states.
- No test of whether replay training (self-generated or buffer) changes retention of an approximate-symmetry distinction.
- Levenstein's pRNN has no learning in sleep, so consolidation in that architecture is unstudied.
- I could not read: Levenstein full text, Kumaran 2016 and McClelland 1995 full text, Kurth-Nelson 2023 full text, Karlsson and Frank 2009 abstract page, Spiers 2015 page.

### (3) Prior-art risk for over-folding
- Risk from this topic area is low. No replay paper reports over-folding or retention under approximate symmetry.
- Raju 2024 (CSCG, failed context splitting) and Whittington 2022 remain the main risks (from the context file, not rechecked here).
- Mattar and Daw 2018 is the nearest conceptual prior for "retention follows payoff". Cite it for need and gain. Claim only the measurement in a pRNN, not the principle.
- Krishna 2024 could be cited against us for the claim that offline sampling reproduces online distributions. Cite it as the reason self-generated replay cannot repair a fold.

### (4) Falsifiable experiments in the pRNN setup, ranked
1. Buffer replay versus self-generated replay for room retention.
   - Manipulation: after standard training, fine-tune three ways: (a) no extra training, (b) interleaved replay of stored real episodes with long context (full BPTT over the room cue to the aliased segment), (c) training on rollouts generated by the network itself with virtual head direction. Use the room-report arm at rate 0 and the weak-cue arm. n = 6 networks per arm (same as existing arms).
   - Controls: equal number of gradient steps; replay of random episodes vs aliased-sequence-prioritized (error-based) episodes; truncation length matched to training.
   - Prediction that can fail: (b) raises room retention above (a); (c) does not, and may lower it. Retention is measured against the history-based Bayes ceiling. If (c) equals (b), the data-processing argument is wrong. If (b) equals (a), truncation is not the cause.
   - Compute: 500 hidden units, small gridworld. Fine-tuning is minutes per network on CPU, 4 threads at nice 19. Peak memory under 2 GB with a capped buffer.
2. Offline decoding gap.
   - Manipulation: freeze trained networks. Generate offline rollouts with the Levenstein noise or virtual head direction procedure. Decode room identity and symmetry-partner identity from the hidden state, compared with decoding during waking.
   - Controls: shuffled-label decode; exact-symmetry arena where the decode must be at chance by theory.
   - Prediction that can fail: in approximate-symmetry networks, offline decoding is lower than waking decoding (replay reads out a lossier map). If equal, replay carries the same partner information as waking.
   - Compute: inference only, minutes. n = 6 per arm.
3. Rollout prioritization by gain.
   - Manipulation: in experiment 1(b), choose replayed episodes by prediction error (a proxy for gain) versus uniformly.
   - Prediction that can fail: error-prioritized replay reaches the same retention with fewer gradient steps. If not, prioritization does not matter at this scale.
   - Compute: same as experiment 1, one extra arm.
