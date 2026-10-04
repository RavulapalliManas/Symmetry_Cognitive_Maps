#!/usr/bin/env python3
"""Batch 1 of approved manuscript fixes (2026-10-02, branch close-paper).

Each edit: (id, file, old, new). Matching ignores whitespace differences (line wraps), and every
old text must match EXACTLY ONCE or the script stops before writing anything. Writes EDIT_LOG_batch1.md
with old/new text for the SMVF invariant check. Run from project5_symmetry/.
"""
import re
import sys
from pathlib import Path

MS = "Report/elife/main_best.tex"
SI = "Report/elife/supplementary.tex"

EDITS = [
# C1: the theorem is a corollary of a published lemma.
("C1", MS,
 r"so an $|G|$-way phase decoder is bounded by $1/|G|$.",
 r"so an $|G|$-way phase decoder is bounded by $1/|G|$. The argument is the belief invariance of group-invariant partially observable processes \citep[][Lemma~1]{nguyen2023equivariant}, specialised to a group under which every input is unchanged."),
# C2: precise wording of "not information" (Results and Discussion; abstract/intro wait for v4).
("C2a", MS,
 r"\subsection{Matched bits, opposite maps: equivariance is the cause}",
 r"\subsection{Matched bits, opposite maps: how the heading signal transforms decides the fold}"),
("C2b", MS,
 r"decoding separates the encodings exactly as invariance, not information, predicts",
 r"decoding separates the encodings exactly as invariance predicts, and not as the amount of heading information would"),
("C2c", MS,
 r"\textbf{Invariance, not information, folds the code.}",
 r"\textbf{Invariance, not the amount of heading information, folds the code.}"),
("C2d", MS,
 r"$180^\circ$ image, whereas \textit{axis}'s bit is invariant under that rotation and so carries none.",
 r"$180^\circ$ image, whereas \textit{axis}'s bit is invariant under that rotation and so carries none. In information terms, the two encodings carry the same information about heading but different information about orbit phase, and how each transforms under the group decides the second."),
("C2e", MS,
 r"The claim that folding is driven by equivariance and not information has, so far, rested on one readout.",
 r"The claim that folding is driven by equivariance and not by the amount of heading information has, so far, rested on one readout."),
("C2f", MS,
 r"\emph{Phase decoding is blind to information and tracks equivariance; mixed selectivity is blind to equivariance and tracks information.}",
 r"\emph{Phase decoding is blind to the amount of heading information and tracks equivariance; mixed selectivity is blind to equivariance and tracks the amount of heading information.}"),
("C2g", MS,
 r"This is a statement about group actions, not information channels:",
 r"This is a statement about group actions, not about how much a channel carries:"),
# C3: the residual's source is not identified; finite training cannot produce it.
("C3a", MS,
 r"That the few-percent residual above the floor is a convergence gap and not a leaky fold is something the input bound settles: Table~\ref{tab:bound}'s distinguishable fraction is exactly $0.000$ for \textit{axis} and \textit{const} in $C_2$, so the observations are \emph{exactly} bisimilar and the residual can only be the network's finite-training approximation of the exact quotient, sitting near the quotient ceiling rather than the un-quotiented one (Table~\ref{tab:phase}).",
 r"The few-percent residual above the floor is not explained by the inputs: Table~\ref{tab:bound}'s distinguishable fraction is exactly $0.000$ for \textit{axis} and \textit{const} in $C_2$, so the observations are \emph{exactly} bisimilar. Finite training cannot produce it either, because a network's state is a fixed function of its inputs and its random initial state, and neither distinguishes a trajectory from its mirror image. Its source is not identified here; the residual sits near the quotient ceiling rather than the un-quotiented one (Table~\ref{tab:phase})."),
("C3b", MS,
 r"a small residual above the nominal chance the permutation test above confirms is not noise. We attribute it, as in the Discussion, to finite training never reaching the exactly invariant solution a population-level, infinitely-trained network would.",
 r"a small residual above nominal chance that the one-sample tests in Results show is not noise. Its source is not identified (Discussion)."),
# C5: Raju et al. 2024 is a transfer test.
("C5a", MS,
 r"The clone-structured cognitive graph \citep{george2021, raju2024} disambiguates aliased observations by transition context and reproduces repetition, but not the dissociation: run without a compass, \citet{raju2024} report that ``place field repetition persists in the modified layout,'' folding even when the rooms are rotated. They then supply the fix themselves, that ``an external head direction input'' makes the different orientation give unique place fields. That is our claim, reached independently in a model with no boundaries and no metric.",
 r"The clone-structured cognitive graph \citep{george2021, raju2024} disambiguates aliased observations by transition context and reproduces repetition. Without a compass, a graph trained on two rooms of the same orientation keeps repeating when it is tested on the rotated layout: ``place field repetition persists in the modified layout'' \citep{raju2024}. That is a transfer test. Retrained on the rotated layout with an asymmetric connection between the rooms, the graph separates them, and ``the place field repetition disappeared'' \citep{raju2024}, consistent with the asymmetric connection breaking the symmetry. \citet{raju2024} add that ``an external head direction input'' gives the rotated rooms unique place fields, which is our claim, reached independently in a model with no boundaries and no metric."),
("C5b", MS,
 r"& yes (transition clones) & yes (aliased views share clones) & no: repeats in \emph{both} without a compass \citep{raju2024} \\[3pt]",
 r"& yes (transition clones) & yes (aliased views share clones) & not tested with a symmetric connection; repeats when transferred to the rotated layout, separates when retrained with an asymmetric one \citep{raju2024} \\[3pt]"),
# C6 (+C1): the homomorphism label; causal states; delete the novelty clause.
("C6", MS,
 r"Markov process on $X/G$, because $G$-related states are belief-indistinguishable. This is the symmetry-induced Markov decision process homomorphism of reinforcement learning \citep{givan2003, ravindran2004, vanderpol2020}, and the equivalence it induces, in which states are collapsed exactly because they agree on the entire future, is a bisimulation \citep{ferns2004}, the coarsest abstraction preserving an MDP's dynamics \citep{li2006}, computed here not by an explicit bisimulation metric but as the by-product of a network trained only to predict.",
 r"Markov process on $X/G$, because $G$-related states are belief-indistinguishable \citep[][Lemma~1]{nguyen2023equivariant}. The equivalence is set by the observation model, the heading signal included, and not by the symmetry of the underlying decision process alone. The half-turn is a symmetry of that process under every encoding, so a label taken from it, such as a symmetry-induced homomorphism \citep{givan2003, ravindran2004, vanderpol2020}, would predict a fold under \textit{full} and \textit{parity} as well, which the data reject. The right objects are the causal states of the observation process, the coarsest partition of histories that preserves their predicted futures \citep{shalizi2001computational}. Recurrent networks trained to predict their next observation approximate them \citep{zhang2019causal}, and histories in one causal state are bisimilar \citep{ferns2004, zhang2019causal}, so the folded code is the coarsest abstraction that preserves the agent's future observations \citep{li2006}."),
# C7: Levenstein et al. 2024 varied the horizon too.
("C7", MS,
 r"The result is a switch (Table~\ref{tab:horizon}, Fig.~\ref{fig:function}a).",
 r"The result is a switch (Table~\ref{tab:horizon}, Fig.~\ref{fig:function}a). \citet{levenstein2024} also varied the horizon, in networks that predict masked observations, and found an attractor map only when at least two steps were predicted with speed and head-direction inputs; our horizon is the rollout length of a different variant of the architecture, and our readout is the fold, not the formation of a map."),
# C8: the Methods clause contradicted by the data.
("C8", MS,
 r"The latter is not a positive control (recovering a folded coordinate from an unfolded code requires a nonlinear map), so the sanity check that a code still represents space is $\max(R^2_{\text{raw}}, R^2_{\text{domain}})$.",
 r"Unfolded codes also carry the within-domain coordinate linearly ($R^2_{\text{domain}} = 0.916$ under \textit{full} in the $C_2$ arena), and folded codes carry only it, so the sanity check that a code still represents space is $\max(R^2_{\text{raw}}, R^2_{\text{domain}})$."),
# C9: Calton et al. 2003, stated fully.
("C9a", MS,
 r"Yet anterodorsal and postsubicular lesions leave place-field number ($1.29$ to $1.53$), size, rate and sparsity statistically unchanged, and produce no repetition at all \citep{calton2003}.",
 r"Yet anterodorsal and postsubicular lesions in a cylinder degrade place fields, lowering spatial coherence and information content and, after postsubicular lesions, leaving fields unstable from session to session; field number ($1.29$ to $1.53$), size and in-field rate do not change significantly, and no field multiplies \citep{calton2003}."),
("C9b", MS,
 r"Anterodorsal and postsubicular lesions leave place-field number, size, rate and sparsity unchanged, and lower coherence, in a cylinder polarised by a cue card",
 r"Anterodorsal and postsubicular lesions in a cylinder polarised by a cue card leave place-field size and in-field rate unchanged, lower coherence and information content, and leave postsubicular-lesioned fields unstable across sessions"),
# C10: replay softened (decision D3).
("C10a", MS,
 r"\subsection{Map and replay are the same variable, read two ways}",
 r"\subsection{Folded maps replay less: map and replay change together}"),
("C10b", MS,
 r"This is more than a shared horizon; it is the same variable measured twice.",
 r"This is more than a shared horizon: the map and the replay change together under every manipulation applied here."),
("C10c", MS,
 r"A predictive objective does not separately grow a spatial map and a capacity to generate offline activity. It grows one thing, self-motion integration, recruited because prediction requires it, and the map and the replay are two readouts of it. Reconstruction, the only objective tested here that removes the mechanism, removes both readouts at once and by the same amount. This is the sense in which predictive learning is a unifying account of the spatial code rather than a fact about place-field statistics: not that it produces a map and, separately, produces replay, but that the one thing it does is read out as both.",
 r"We read this as one process, self-motion integration recruited by prediction, read out twice. The reading is untested: no manipulation here changes the map without also changing the replay. Reconstruction, the only objective tested here that removes the mechanism, removes both readouts at once."),
# N1: omnidirectionality recomputed (orphan_metrics.csv, C1/full, n = 10).
("N1", MS,
 r"(opposite-heading rate-map correlation, \textit{full}, $C_1$: mean $0.56$, median $0.64$, $35\%$ of pairs above $0.8$)",
 r"(opposite-heading rate-map correlation, \textit{full}, $C_1$: mean $0.59$, median $0.63$, $36\%$ of pairs above $0.8$; \texttt{orphan\_metrics.csv})"),
# N2: gridness maximum is 0.083.
("N2", MS,
 r"no grid cells (full compass, gridness $\le 0.08$)",
 r"no grid cells (full compass, maximum gridness $0.08$)"),
# W5: dangling references.
("W5a", MS,
 r"where a reconstruction objective leaves it far below (a later section)",
 r"where a reconstruction objective leaves it far below (``Prediction builds the fold; reconstruction does not'')"),
("W5b", MS,
 r"on $30\%$ of steps (a later section) changes",
 r"on $30\%$ of steps (``The fold survives a noisy compass'') changes"),
("W5c", MS,
 r"measures cannot is the subject of a later section.",
 r"measures cannot is given in ``Two causes leave two fingerprints''."),
("W5d", MS,
 r"evenly over $d' \in \{0,\dots,3\}$ (Methods).",
 r"evenly over $d' \in \{0,\dots,3\}$ (\texttt{weakbreak\_snr.csv})."),
("W5e", MS,
 r"\paragraph{Within-episode phase (Experiment 0).}",
 r"\paragraph{Within-episode phase.}"),
# C12: the SI section reports distances, which is geometry.
("C12a", SI,
 r"\section{The wake manifold has the topology of $X/G$, not $X$}",
 r"\section{The wake manifold has the geometry of $X/G$, not $X$}"),
("C12b", SI,
 r"This is the topological reading of the quotient law:",
 r"This is the geometric reading of the quotient law:"),
]


def pattern(old):
    return re.compile(r"\s+".join(re.escape(tok) for tok in old.split()))


def main():
    texts = {f: Path(f).read_text() for f in {MS, SI}}
    log = ["# Edit log, batch 1 (2026-10-02, branch close-paper)\n",
           "Every edit was approved by the user (decisions D3, D5; 'everything else go ahead').",
           "Invariant notes: C2, C3, C10 change claim wording as approved; no number changed except",
           "N1 (recomputed), N2 (recomputed); new number 0.916 (C8) from phase_full_n10.csv.\n"]
    for eid, f, old, new in EDITS:
        pat = pattern(old)
        n = len(pat.findall(texts[f]))
        if n != 1:
            sys.exit(f"STOP: edit {eid} matched {n} times in {f}; nothing written")
        texts[f] = pat.sub(lambda m: new, texts[f], count=1)
        log += [f"## {eid} ({f})", "OLD:", "```", old, "```", "NEW:", "```", new, "```", ""]
    for f, t in texts.items():
        Path(f).write_text(t)
    Path("scratch/rewrite/EDIT_LOG_batch1.md").write_text("\n".join(log))
    print(f"applied {len(EDITS)} edits; log: scratch/rewrite/EDIT_LOG_batch1.md")


if __name__ == "__main__":
    main()
