"""Rewrite Report/elife/supplementary.tex for the v5 manuscript.

1. Replace coined terms with the established terms of CONTRACT_v3 (asserted, one match each).
2. Add the sections moved out of the main text (replay, field size) and the new ones
   (closed-loop navigation, GRU with the five-step rollout).
3. Use natbib citations and add a reference list.

Table rows for the navigation section are read from scratch/rewrite/si_navigation_numbers.txt,
the output of analysis/si_navigation_tables.py, so no table value is typed by hand.
Run from project5_symmetry/:  python3 scratch/rewrite/apply_si_v5.py
"""
import re
import shutil
from pathlib import Path

SI = Path('Report/elife/supplementary.tex')
SNAP = Path('scratch/rewrite/supplementary_pre_v5.tex')
NAV = Path('scratch/rewrite/si_navigation_numbers.txt')

if not SNAP.exists():
    shutil.copy(SI, SNAP)
text = SNAP.read_text()


def sub_once(text, old, new, tag):
    pat = r'\s+'.join(re.escape(tok) for tok in old.split())
    hits = re.findall(pat, text)
    assert len(hits) == 1, f'{tag}: expected 1 match, found {len(hits)}'
    return re.sub(pat, lambda m: new, text, count=1)


EDITS = [
    ('preamble',
     r"\usepackage[hidelinks]{hyperref}",
     "\\usepackage[round]{natbib}\n\\usepackage[hidelinks]{hyperref}\n\n"
     "% Numbers of main-text floats cited here. scratch/rewrite/check_si_main_refs.py checks them\n"
     "% against main_best.aux.\n"
     "\\newcommand{\\mainFigBrain}{2}\n\\newcommand{\\mainTabPhase}{2}\n"
     "\\newcommand{\\mainFigFunction}{8}\n\\newcommand{\\mainTabHorizon}{5}"),
    ('title',
     r"\large\mdseries Place-field repetition is what a predictive map must do when self-motion cannot resolve it: a cognitive map represents space only up to the symmetries self-motion cannot break}",
     r"\large\mdseries A learned spatial map separates symmetric places by how the head-direction signal transforms, not by how much it tells}"),
    ('intro',
     r"This document collects supporting figures for the main text.",
     r"This document collects supporting figures, tables and analyses for the main text."),
    ('units1', r"\caption{Asymmetric arena, full head-direction encoding.",
     r"\caption{Arena with no symmetry ($C_1$), \textit{full} head-direction signal."),
    ('units2',
     r"\caption{$C_2$ arena, full head-direction encoding. With the full compass available the fields do not systematically repeat.}",
     r"\caption{$C_2$ arena, \textit{full} head-direction signal. With the full heading available the fields do not systematically repeat.}"),
    ('units3', r"\caption{$C_2$ arena, \textit{axis} encoding. The encoding is invariant",
     r"\caption{$C_2$ arena, \textit{axis} signal. The signal is invariant"),
    ('units4', r"\caption{$C_4$ arena, \textit{const} encoding. The encoding is invariant",
     r"\caption{$C_4$ arena, \textit{const} signal. The signal is invariant"),
    ('celltypes',
     r"by head-direction encoding, pooled across arenas. The composition is stable across encodings. (\textbf{b}) Fields per place cell by encoding and arena ($C_1/C_2/C_4$): it rises with both encoding invariance and arena symmetry, from $1.78$ to $3.39$, the multi-field signature of the fold. Folding rearranges where fields sit and multiplies them without changing the cell-type makeup.",
     r"by head-direction signal, pooled across arenas. The composition is stable across signals. (\textbf{b}) Fields per place cell by signal and arena ($C_1/C_2/C_4$): it rises with both the invariance of the signal and arena symmetry, from $1.78$ to $3.39$, as expected when one unit fires at every aliased position. Aliasing rearranges where fields sit and multiplies them without changing the cell-type makeup."),
    ('diffusion-dash',
     r"so the embedding respects diffusion distance --- a density-robust, geometry-aware metric --- and the eigenvalue spectrum reads out intrinsic dimension.",
     r"so the embedding respects diffusion distance, a metric that follows the geometry of the cloud and is robust to sampling density, and the eigenvalue spectrum reads out intrinsic dimension."),
    ('diffusion-cap',
     r"\textbf{Bottom:} the $C_2$ fold, coloured by orbit tag.",
     r"\textbf{Bottom:} the $C_2$ arena, coloured by which of the two partners the agent occupies."),
    ('diffusion-cap2',
     r"but collapses to $0.22$ under \textit{axis}: the fold is a property of the diffusion geometry, not of any linear projection.}",
     r"but collapses to $0.22$ under \textit{axis}: the aliasing is a property of the diffusion geometry, not of any linear projection.}"),
    ('funddomain-1',
     r"\textit{axis} against $2.72$--$3.79$ for the non-invariant encodings) says the fold shows up in a nonlinear, density-robust metric and is not an artefact of a linear projection.",
     r"\textit{axis} against $2.72$--$3.79$ for the signals that are not invariant) shows that the aliasing appears in a nonlinear, density-robust metric and is not an artefact of a linear projection."),
    ('funddomain-2',
     r"is the population code, once folded, a map of the physical arena $X$, or of the quotient $X/G$?",
     r"is the population code, once aliased, a map of the physical arena $X$, or of the quotient $X/G$?"),
    ('funddomain-3',
     r"while \textit{full} networks (nothing to fold onto) keep them as far apart as any unrelated pair.",
     r"while \textit{full} networks, whose inputs distinguish the two, keep them as far apart as any unrelated pair."),
    ('funddomain-4', r"across five independently trained networks per encoding: the ratio",
     r"across five independently trained networks per signal: the ratio"),
    ('funddomain-cap',
     r"onto (approximately) the same manifold, the glued fundamental domain the Theorem predicts, not the unfolded square.}",
     r"onto (approximately) the same manifold, the fundamental domain with partners identified, as the Theorem predicts, and not the full square.}"),
    ('funddomain-5',
     r"gives the ratio for each of the five seeds per encoding.",
     r"gives the ratio for each of the five seeds per signal."),
    ('funddomain-6',
     r"five seeds of each encoding (Mann--Whitney $U=0$, $p=0.004$, the exact floor at $n=5$ vs.\ $5$). This is the geometric reading of the quotient law: the network does not merely fail to discriminate $180^\circ$-related positions, as the orbit-phase decoding in the main text already shows; it collapses them onto (approximately) the same point of a folded manifold, so that the wake code under a fully $G$-invariant compass is a map of the fundamental domain, glued, not a map of the arena with two indistinguishable regions on it.",
     r"five seeds of each signal (one-sided Mann--Whitney $U=0$, $p=0.004$, the exact floor at $n=5$ vs.\ $5$). This is the geometric reading of the Theorem: the network does not merely fail to discriminate $180^\circ$-related positions, as the disambiguation accuracy of the main text already shows; it places them at (approximately) the same point, so that the wake code under a fully $G$-invariant head-direction signal is a map of the quotient $X/G$, not a map of the arena with two indistinguishable regions on it."),
    ('funddomain-tab', r"distance between a random pair of positions, $C_2$ arena, five independently trained networks per encoding.}",
     r"distance between a random pair of positions, $C_2$ arena, five independently trained networks per signal.}"),
    ('funddomain-tabhead', r"encoding & seed 0 & seed 1", r"signal & seed 0 & seed 1"),
    ('funddomain-methods',
     r"For each of five seeds per encoding, hidden states were collected from the network's own trajectories (20{,}000 states, matching the orbit-phase decoding protocol)",
     r"For each of five seeds per signal, hidden states were collected from the network's own trajectories (20{,}000 states, as for the disambiguation decoder)"),
    ('funddomain-methods2', r"uses one representative network per encoding, 8 nearest neighbours",
     r"uses one representative network per signal, 8 nearest neighbours"),
    ('init-dash',
     r"along three axes --- the identity time constant $\tau$, the gain of the random component, and its structure --- and summarised",
     r"along three axes (the identity time constant $\tau$, the gain of the random component, and its structure) and summarised"),
    ('ca1-1',
     r"The main text (Fig.~6b) reports a predictive network's own prediction for a city-block maze: same-orientation alleys are translation-related (the compass reads the same)",
     r"The main text (Fig.~\mainFigBrain b) reports a predictive network's own prediction for a city-block maze: same-orientation alleys are translation-related (the head-direction signal reads the same)"),
    ('ca1-2', r"We reanalysed the CA1 recordings of Hockeimer et al.\ (2023), in which",
     r"We reanalysed the CA1 recordings of \citet{hockeimer2023}, in which"),
    ('ca1-3',
     r"This dataset cannot, however, separate the fold from a conjunctive place-by-direction code, which would produce the same correlation without any folding:",
     r"This dataset cannot, however, separate aliasing from a conjunctive place-by-direction code, which would produce the same correlation without any aliasing:"),
    ('ca1-4', r"so it does not require the field repetition the fold predicts; and",
     r"so it does not require the field repetition that aliasing predicts; and"),
    ('ca1-5',
     r"therefore report the CA1 correlation as \emph{consistent with} the quotient but not diagnostic of it; separating the two accounts requires per-cell head-direction tuning, or the parallel-versus-radial manipulation of Grieves et al.\ (2016) read out directionally.",
     r"therefore report the CA1 correlation as \emph{consistent with} the account but not diagnostic of it; separating the two accounts requires per-cell head-direction tuning, or the parallel-versus-radial manipulation of \citet{grieves2016} read out directionally."),
    ('ca1-cap',
     r"\caption{Exploratory reanalysis of CA1 city-block data (Hockeimer et al.\ 2023): consistent with the quotient but not diagnostic.",
     r"\caption{Exploratory reanalysis of CA1 city-block data \citep{hockeimer2023}: consistent with the account but not diagnostic."),
    ('ca1-cap2', r"so the effect does not require the repetition the fold predicts, and",
     r"so the effect does not require the repetition that aliasing predicts, and"),
    ('coset-title', r"\section{Coset versus phase: folded, not broken}",
     r"\section{Position within a domain and disambiguation accuracy vary independently}"),
    ('coset-1',
     r"orbit-phase accuracy for every network and encoding in the main sweep. The two quantities move independently: domain position is high (typically $0.8$--$0.9$) regardless of whether the encoding is invariant, while phase accuracy is high only for the non-invariant encodings and sits at the null for the invariant ones in a symmetric arena. This is the pattern a fold, rather than a collapse of the spatial code altogether, predicts: the network keeps a reproducible map of the fundamental domain and loses only which copy of it produced the current state.",
     r"disambiguation accuracy for every network and signal in the main sweep. The two quantities move independently: domain position is high (typically $0.8$--$0.9$) regardless of whether the signal is invariant, while disambiguation accuracy is high only for the signals that are not invariant and sits at chance for the invariant ones in a symmetric arena. This is the pattern expected of aliasing and not of a collapse of the spatial code: the network keeps a reproducible map of the fundamental domain and loses only which domain the agent occupies."),
    ('coset-cap',
     r"\caption{Within-domain position ($R^2_{\text{domain}}$) versus orbit-phase accuracy, every network and encoding, arenas $C_1$/$C_2$/$C_4$. High domain $R^2$ co-occurs with high phase accuracy for the non-invariant encodings (\textit{full}, \textit{parity}) and with chance-level phase accuracy for the invariant ones (\textit{axis}, \textit{const}) in a symmetric arena: the coset is preserved while the phase is not. The point near $R^2_{\text{domain}} = -0.6$ is \textit{const} in the $C_4$ arena, folded by the full $C_4$ group in a way a $C_2$-based readout cannot see (main text).}",
     r"\caption{Within-domain position ($R^2_{\text{domain}}$) versus disambiguation accuracy, every network and signal, arenas $C_1$/$C_2$/$C_4$. High domain $R^2$ co-occurs with high accuracy for the signals that are not invariant (\textit{full}, \textit{parity}) and with chance-level accuracy for the invariant ones (\textit{axis}, \textit{const}) in a symmetric arena: position within a domain is kept while the domain is lost. The point near $R^2_{\text{domain}} = -0.6$ is \textit{const} in the $C_4$ arena, aliased by the full $C_4$ group in a way a $C_2$-based readout cannot see (main text).}"),
    ('isomap-title', r"\section{The fold as a manifold, not just a decoder score: compartment maze}",
     r"\section{Aliasing in the shape of the population code: two-room maze}"),
    ('isomap-1', r"Every fold reported in the main text is a classifier's cross-validated accuracy.",
     r"The main text reports aliasing as a classifier's cross-validated accuracy."),
    ('isomap-2',
     r"(cosine metric, 150 nearest neighbours, following Levenstein et al.\ (2024)), coloured by which physical room produced each state --- a label the embedding never sees.",
     r"(cosine metric, 150 nearest neighbours, following \citet{levenstein2024}), coloured by which physical room produced each state, a label the embedding never sees."),
    ('isomap-3',
     r"Under translation, where the Theorem predicts folding, this matched-cell distance is $0.13 \pm 0.01$ (mean $\pm$ s.d., $n=8$ seeds): room B's copy of a position embeds almost exactly where room A's does. Under rotation, where the compass turns with the room and the Theorem does not predict folding,",
     r"Under translation, where the Theorem predicts aliasing, this matched-cell distance is $0.13 \pm 0.01$ (mean $\pm$ s.d., $n=8$ seeds): a position in room B embeds almost exactly where its partner in room A does. Under rotation, where the head-direction signal reads differently at corresponding places and the Theorem does not predict aliasing,"),
    ('isomap-4',
     r"shows this geometric fold is itself prediction-dependent, independently of any decoder:",
     r"shows that the geometric difference between the two arrangements itself depends on prediction, independently of any decoder:"),
    ('isomap-5',
     r"This mirrors the main text's decoder-based finding that folding requires a predictive objective, now shown directly in the shape of the population code rather than in a classifier's score.",
     r"This mirrors the decoder-based finding of the main text that the network uses the head-direction signal to separate rotated rooms only under a predictive objective, now shown in the shape of the population code and not in a classifier's score."),
    ('isomap-cap',
     r"\textbf{(a)} Translation: rooms A and B are thoroughly interleaved -- the network's internal state cannot tell them apart.",
     r"\textbf{(a)} Translation: rooms A and B are thoroughly interleaved, and the network's internal state cannot tell them apart."),
    ('nonlin-title', r"\section{Nonlinear decoders confirm the chance-level fold}",
     r"\section{Nonlinear decoders also read chance under the invariant signals}"),
    ('nonlin-1',
     r"The main text reports orbit phase from a linear (logistic) decoder, so a natural worry is that the folded encodings carry orbit-phase information a linear readout cannot reach. They do not.",
     r"The main text reports disambiguation accuracy from a linear (logistic) decoder, so a natural worry is that the aliased codes carry information about the partner that a linear readout cannot reach. They do not."),
    ('nonlin-2',
     r"for the invariant encodings (\textit{axis}: $0.537$ and $0.535$; \textit{const}: $0.531$ and $0.531$; $n=6$), and both recover orbit phase for the non-invariant encodings (\textit{full} and \textit{parity}, every network $\ge 0.90$). The orbit-phase information is absent from the folded code, not merely hidden from a linear readout.",
     r"for the invariant signals (\textit{axis}: $0.537$ and $0.535$; \textit{const}: $0.531$ and $0.531$; $n=6$), and both separate partners under \textit{full} and \textit{parity} (every network $\ge 0.90$). The information is absent from the aliased code, not merely hidden from a linear readout."),
    ('single-1',
     r"An invariant compass makes the code look symmetric whether or not the arena is, so single-cell measures of symmetry report a fold even in the $C_1$ arena, where none can exist. Three readouts we tried early have exactly this defect, which is why the main text reports orbit-phase decoding --- whose null survives the $C_1$ arena --- as primary throughout.",
     r"An invariant head-direction signal makes the code look symmetric whether or not the arena is, so single-cell measures of symmetry indicate aliasing even in the $C_1$ arena, where none can exist. Three readouts have this defect, which is why the main text reports disambiguation accuracy, whose null holds in the $C_1$ arena, as primary throughout."),
    ('single-2', r"perfectly $C_2$-folded code and pure noise both read",
     r"perfectly $C_2$-aliased code and pure noise both read"),
    ('single-3',
     r"so $85\%$ of the $C_4$-sized effect is present where nothing can fold, and it separates completely in $C_1$ ($U=0$, $p=1.1\times10^{-5}$) --- a confident report of a fold that does not exist. It conflates genuine collapse onto the quotient with the encoding merely reshaping the rate-map spectrum.",
     r"so $85\%$ of the $C_4$-sized effect is present where nothing can be aliased, and it separates completely in $C_1$ ($U=0$, $p=1.1\times10^{-5}$), a confident report of aliasing that does not exist. It conflates collapse onto the quotient with the signal merely reshaping the rate-map spectrum."),
    ('single-4',
     r"as the compass is ablated, from $0.70$ under \textit{full} to $0.32$ under \textit{const} in the $C_1$ arena. The fold contributes to this, but is not the main cause: the same fall occurs in $C_1$, where nothing folds, and the $C_1$ drop between \textit{full} and \textit{axis} ($0.33$) is more than twice the drop the fold itself contributes",
     r"as heading information is removed, from $0.70$ under \textit{full} to $0.32$ under \textit{const} in the $C_1$ arena. Aliasing contributes to this, but is not the main cause: the same fall occurs in $C_1$, where nothing is aliased, and the $C_1$ drop between \textit{full} and \textit{axis} ($0.33$) is more than twice the drop that aliasing itself contributes"),
    ('single-5', r"(against the $0.97$ it reaches when the map genuinely folds)",
     r"(against the $0.97$ it reaches when the map is aliased)"),
    ('single-6',
     r"All three are facts about the compass, not the map; only orbit-phase decoding keeps a null that stays where it should ($0.971$ in $C_1$, $0.552$ in $C_2$ under \textit{axis}, with the orbit-held-out decoder; $0.964$ and $0.501$ with trajectories also held out, main text Table~1).",
     r"All three are facts about the head-direction signal, not the map; only disambiguation accuracy keeps a null that stays where it should ($0.971$ in $C_1$, $0.552$ in $C_2$ under \textit{axis}, with the orbit-held-out decoder; $0.964$ and $0.501$ with trajectories also held out, main text Table~\mainTabPhase)."),
    ('pop-1',
     r"the fold appears as a failure to remap between symmetry-related locations exactly where the compass is invariant, and as a suppression of the odd representation-theoretic characters the invariance forbids",
     r"aliasing appears as a failure to remap between symmetry-related locations where the head-direction signal is invariant, and as a suppression of the odd characters that the invariance forbids"),
    ('pop-cap1',
     r"population-vector correlation between a position and its symmetry image  (Leutgeb et al., 2005) (one dot per network; bar, mean). Under the invariant encodings (\textit{axis}, \textit{const}) the correlation reaches $\approx0.98$ in the $C_2$ and $C_4$ arenas, the two copies are written as one place,",
     r"population-vector correlation between a position and its symmetry image \citep{leutgeb2005} (one dot per network; bar, mean). Under the invariant signals (\textit{axis}, \textit{const}) the correlation reaches $\approx0.98$ in the $C_2$ and $C_4$ arenas, so partners are written as one place,"),
    ('pop-cap2',
     r"the invariant encodings concentrate power in the even characters ($P_0$, $P_2$) and suppress the odd ones ($P_1$, $P_3$), the representation-theoretic content the encoding's invariance dictates.",
     r"the invariant signals concentrate power in the even characters ($P_0$, $P_2$) and suppress the odd ones ($P_1$, $P_3$), as the invariance of the signal dictates."),
    ('pop-cap3',
     r"by encoding and arena: lower for the invariant encodings and falling into the symmetric arenas, the descriptive correlate of the fold.",
     r"by signal and arena: lower for the invariant signals and falling into the symmetric arenas, a descriptive correlate of aliasing."),
    ('arch-title', r"\section{Other architectures: the fold is general, separating partners is not}",
     r"\section{Other architectures: aliasing is general, separating partners is not}"),
    ('arch-1', r"The fold under the axis bit or with no heading follows from the inputs:",
     r"Aliasing under \textit{axis} or \textit{const} follows from the inputs:"),
    ('arch-2',
     r"under the axis bit and with no heading every network folds; under the full heading and the flipped bit every network separates partners (phase accuracy above $0.9$ and goal value carried into the half-turn copy below $0.1$). Phase accuracy uses the decoder of the main text,",
     r"under \textit{axis} and \textit{const} every network aliases partners; under \textit{full} and \textit{parity} every network separates them (disambiguation accuracy above $0.9$ and goal value carried to the half-turn partner below $0.1$). Disambiguation accuracy uses the decoder of the main text,"),
    ('arch-cap',
     r"\caption{Orbit-phase accuracy and goal value carried into the half-turn copy for three other predictors in the $C_2$ arena (chance $0.5$; carried value $1$ in full, $0$ kept). Trained: mean [min, max], $n = 5$ networks; untrained: mean, $n = 2$. Main networks (pRNN, $n = 10$) for comparison.}",
     r"\caption{Disambiguation accuracy and goal value carried to the half-turn partner for other predictors in the $C_2$ arena (chance $0.5$; carried value $1$: carried in full, $0$: kept in its domain). Trained: mean [min, max], $n = 5$ networks; untrained: mean, $n = 2$. GRU, five-step: the GRU trained with the five-step rollout of the main networks. Main networks (pRNN, $n = 10$) for comparison.}"),
    ('arch-tabhead',
     r"predictor & signal & phase, trained & carried, trained & phase, untrained \\",
     r"predictor & signal & accuracy, trained & carried, trained & accuracy, untrained \\"),
    ('arch-rows',
     "GRU         & full   & 0.957 [0.952, 0.964] & 0.030 & 0.672 \\\\\n"
     "GRU         & flipped bit & 0.869 [0.847, 0.925] & 0.115 & 0.630 \\\\\n"
     "GRU         & axis bit    & 0.503 [0.496, 0.519] & 1.034 & 0.495 \\\\\n"
     "GRU         & none   & 0.498 [0.481, 0.508] & 1.034 & 0.494 \\\\\n"
     "LSTM        & full   & 0.966 [0.960, 0.972] & 0.013 & 0.698 \\\\\n"
     "LSTM        & flipped bit & 0.905 [0.871, 0.945] & 0.084 & 0.646 \\\\\n"
     "LSTM        & axis bit    & 0.499 [0.495, 0.504] & 1.006 & 0.498 \\\\\n"
     "LSTM        & none   & 0.500 [0.499, 0.501] & 1.030 & 0.495 \\\\\n"
     "transformer & full   & 0.492 [0.490, 0.493] & 1.004 & 0.774 \\\\\n"
     "transformer & flipped bit & 0.514 [0.507, 0.522] & 0.954 & 0.679 \\\\\n"
     "transformer & axis bit    & 0.489 [0.484, 0.492] & 1.013 & 0.484 \\\\\n"
     "transformer & none   & 0.487 [0.477, 0.496] & 1.020 & 0.490 \\\\\n"
     "pRNN        & full / flipped / axis / none & 0.967 / 0.952 / 0.501 / 0.502 & 0.001 / $-0.002$ / 1.015 / 1.018 & --- \\\\",
     "GRU         & \\textit{full}   & 0.957 [0.952, 0.964] & 0.030 & 0.672 \\\\\n"
     "GRU         & \\textit{parity} & 0.869 [0.847, 0.925] & 0.115 & 0.630 \\\\\n"
     "GRU         & \\textit{axis}   & 0.503 [0.496, 0.519] & 1.034 & 0.495 \\\\\n"
     "GRU         & \\textit{const}  & 0.498 [0.481, 0.508] & 1.034 & 0.494 \\\\\n"
     "GRU, five-step & \\textit{full}   & 0.973 [0.969, 0.977] & 0.008 & --- \\\\\n"
     "GRU, five-step & \\textit{parity} & 0.908 [0.883, 0.928] & 0.081 & --- \\\\\n"
     "GRU, five-step & \\textit{axis}   & 0.496 [0.480, 0.513] & 1.016 & --- \\\\\n"
     "GRU, five-step & \\textit{const}  & 0.500 [0.483, 0.511] & 1.024 & --- \\\\\n"
     "LSTM        & \\textit{full}   & 0.966 [0.960, 0.972] & 0.013 & 0.698 \\\\\n"
     "LSTM        & \\textit{parity} & 0.905 [0.871, 0.945] & 0.084 & 0.646 \\\\\n"
     "LSTM        & \\textit{axis}   & 0.499 [0.495, 0.504] & 1.006 & 0.498 \\\\\n"
     "LSTM        & \\textit{const}  & 0.500 [0.499, 0.501] & 1.030 & 0.495 \\\\\n"
     "transformer & \\textit{full}   & 0.492 [0.490, 0.493] & 1.004 & 0.774 \\\\\n"
     "transformer & \\textit{parity} & 0.514 [0.507, 0.522] & 0.954 & 0.679 \\\\\n"
     "transformer & \\textit{axis}   & 0.489 [0.484, 0.492] & 1.013 & 0.484 \\\\\n"
     "transformer & \\textit{const}  & 0.487 [0.477, 0.496] & 1.020 & 0.490 \\\\\n"
     "pRNN        & \\textit{full} / \\textit{parity} / \\textit{axis} / \\textit{const} & 0.967 / 0.952 / 0.501 / 0.502 & 0.001 / $-0.002$ / 1.015 / 1.018 & --- \\\\"),
    ('arch-3',
     r"The fold held everywhere. Mirrored trajectories gave identical states in all $42$ networks under the axis bit and with no heading, trained and untrained, and every trained network sat at chance.",
     r"Aliasing held everywhere. Among the next-step predictors, mirrored trajectories gave identical states in all $42$ networks under \textit{axis} and \textit{const}, trained and untrained, and every trained network sat at chance."),
    ('arch-4',
     r"separate partners under the full heading ($0.957$ and $0.966$) and, less strongly than the main networks ($0.952$), under the flipped bit ($0.869$ and $0.905$); $4$ of $5$ GRU and $3$ of $5$ LSTM networks fell below the declared bar under the flipped bit. The matched pair still separates completely in both (every flipped-bit network above every axis-bit network;",
     r"separate partners under \textit{full} ($0.957$ and $0.966$) and, less strongly than the main networks ($0.952$), under \textit{parity} ($0.869$ and $0.905$); $4$ of $5$ GRU and $3$ of $5$ LSTM networks fell below the declared bar under \textit{parity}. The matched pair still separates completely in both (every \textit{parity} network above every \textit{axis} network;"),
    ('arch-5',
     r"The transformer separates nothing, even under the full heading ($0.492$), and carries a goal into the half-turn copy under every signal ($0.954$--$1.020$). Untrained, it reads $0.774$ under the full heading, so training removes the partner information.",
     r"The transformer separates nothing, even under \textit{full} ($0.492$), and carries the value of a goal to the half-turn partner under every signal ($0.954$--$1.020$). Untrained, it reads $0.774$ under \textit{full}, so training removes the partner information."),
    ('arch-6', r"(validation loss $2\times10^{-6}$ under the full heading, against",
     r"(validation loss $2\times10^{-6}$ under \textit{full}, against"),
    ('arch-7', r"its residual stream read $0.492$--$0.516$ after every block under the full heading ($n = 5$).",
     r"its residual stream read $0.492$--$0.516$ after every block under \textit{full} ($n = 5$)."),
    ('arch-8',
     r"Two limits apply. The objective differs from that of the main networks, so these runs do not show whether the five-step rollout explains the main networks' stronger result under the flipped bit; a GRU trained with that rollout tests this. And the GRU and LSTM under the full heading had not converged:",
     r"""The objective of these three predictors differs from that of the main networks, so we also trained the GRU with the five-step rollout of the main networks ($5$ networks per signal, from the initial weights of the next-step GRU networks; Table~\ref{tabS:arch}, \texttt{gru\_five\_step.csv}). The prediction, written before training, was that if the rollout explains the main networks' stronger result under \textit{parity}, accuracy would reach $0.93$ in at least $4$ of $5$ networks, and that a mean of $0.905$ or less would count against it. The result lies between the two. Accuracy under \textit{parity} is $0.908$, no network reaches $0.93$ (maximum $0.928$), and the paired gain over the next-step GRU is $0.038$, positive in $4$ of $5$ seeds (exact Wilcoxon $p = 0.19$). The rollout therefore does not close the gap to the main networks ($0.952$), and these five networks do not show that it narrows it. Under \textit{axis} and \textit{const} the mirrored states are again identical in all $10$ networks.

One limit applies to the next-step predictors. The GRU and LSTM under \textit{full} had not converged:"""),
    ('dyn-1', r"the code first moves toward the fold.",
     r"the code first moves toward one shared by the two rooms."),
    ('ctx-1', r"Spiers et al. (2015) found place fields", r"\citet{spiers2015} found place fields"),
    ('ctx-2', r"reads $0.186$ against $0.039$ for a pure fold, but",
     r"reads $0.186$ against $0.039$ for a purely aliased code, but"),
    ('slow-1',
     r"only data recorded at least 5\,s since entering the compartment'' (Keinath et al., 2020).",
     r"only data recorded at least 5\,s since entering the compartment'' \citep{keinath2020}."),
    ('slow-2', r"lets a predictive network keep an entry code without escaping the fold.",
     r"lets a predictive network keep an entry code while the rooms stay aliased."),
    ('slow-3',
     r"The fold does not break. The declared bar for escaping it, decoding of at least $0.60$ from step $10$ on, is missed,",
     r"The rooms stay aliased. The declared bar for separating them, decoding of at least $0.60$ from step $10$ on, is missed,"),
]

for tag, old, new in EDITS:
    text = sub_once(text, old, new, tag)

CONTEXT_EDITS = [
    ('ctx-readout',
     r"That readout, however, cannot see a weak rate code. On synthetic codes,",
     r"That readout is insensitive to a weak rate code. On synthetic codes,"),
    ('ctx-matched',
     r"($n = 3$ codes each; \texttt{synthetic\_room\_readouts.csv}). A pure",
     r"($n = 3$ codes each; \texttt{synthetic\_room\_readouts.csv}). A version of the readout matched for occupancy does separate the weak rate code from the aliased one ($0.030$ against $0.011$). In the networks without a context state it reads $0.007$ without the cue and $0.009$ with it ($n = 6$ each; paired difference $0.001$, positive in $4$ of $6$ seeds, Wilcoxon $p = 0.31$), so these networks hold no rate code of the size of the weak synthetic one. One context variant, hidden-state drive with additive entry, reads higher than the control at the strongest cue ($0.012$ against $0.009$; Mann--Whitney $p = 0.0043$, $n = 6$ each). A pure"),
    ('ctx-passthrough',
     r"A first version (hidden-state drive, gain, cue rounded to $1/255$ steps) gave the same result.",
     r"""A first version (hidden-state drive, gain, cue rounded to $1/255$ steps) gave the same result.

\paragraph{The room signal is the cue present at test.} In the networks without a context state, room
decoding with paths and local cells held out rises with the cue, from $0.507$ to $0.573$ across the four
trained levels of the replicate sweep (Spearman $\rho = 0.89$, $n = 48$;
\texttt{cue\_sweep\_replicate.csv}), while repetition stays at $0.997$. In that sweep the cue used in
training and the cue present at test rise together ($r = 0.98$), so the sweep cannot say which of the
two drives the rise. Crossing them does (Table~\ref{tabS:cue}). Networks trained with no cue and tested
with it decode the room as well as networks trained on it, and networks trained on the cue and tested
without it decode at chance. The difference between networks trained with and without the cue, both
tested with it, is $0.002$ ($95\%$ interval $-0.014$ to $0.017$; Mann--Whitney $p = 0.44$). With a
decoder that holds out paths but not local cells the difference is $0.013$ ($0.732$ against $0.720$;
interval $-0.004$ to $0.030$; $p = 0.067$), which bounds a learned part at $14\%$ of the cue effect on
that decoder.

\begin{table}[h!]
\centering
\small
\caption{Room decoding with paths and local cells held out (chance $0.5$) for networks without a context
state, by the cue in training and the cue at test (tint $2/255$; \texttt{context\_arms.csv},
\texttt{cue\_passthrough.csv}, \texttt{cue\_trained\_tested\_without.csv}).}
\label{tabS:cue}
\begin{tabular}{lcc}
\toprule
 & tested without the cue & tested with the cue \\
\midrule
trained without the cue & 0.504 ($n = 6$) & 0.537 ($n = 12$) \\
trained with the cue    & 0.504 ($n = 6$) & 0.538 ($n = 6$) \\
\bottomrule
\end{tabular}
\end{table}

The first sweep ($8$ networks per nominal level; \texttt{weakbreak\_snr.csv}) had already pointed the
same way. A generalisation decoder and a within-trajectory room decoder rose with the effective cue
(Spearman $\rho = 0.91$ and $0.97$, $n = 64$; nominal $d'=0$ against $d'=3$, $p = 0.000155$), and within
every pair of nominal levels that trained on one cue, the level with the stronger cue at test decoded
better (within-trajectory decoder, $8/8$ networks in each pair, $p = 0.0078$). Field repetition stayed at
ceiling ($\approx 0.997$; $\rho = 0.16$, $p = 0.19$) and the unmatched rate asymmetry was flat
($\rho = 0.00$, $p = 0.98$). At zero cue the generalisation decoder reads $0.510$ (Wilcoxon $p = 0.023$,
$n = 8$), but that decoder lets one path supply training and test states; on held-out paths the room
decodes at chance ($0.497$, main text)."""),
]
for tag, old, new in CONTEXT_EDITS:
    text = sub_once(text, old, new, tag)

# ---- new sections -----------------------------------------------------------------------------

FIELD_SIZE = r"""
\clearpage
\section{Place-field size and the prediction horizon}
\label{si:fieldsize}

The step between $k=0$ and $k\ge1$ in disambiguation accuracy (main text, Table~\mainTabHorizon) also
appears in place-field size, and it bears on a common reading of the predictive horizon. If $k$ behaved
like a successor-representation discount, place fields should widen smoothly with it, giving the kind of
gradient in the scale of representation reported along the hippocampal dorsoventral axis
\citep{kjelstrup2008}. Instead mean field area (\textit{full}, $C_2$) jumps once and stops:
$33.8 \pm 1.6$ cells at $k=0$, $40.7 \pm 1.0$ at $k=1$, and no further ($42.1 \pm 1.0$ at $k=3$,
$39.7 \pm 0.7$ at $k=5$; \texttt{field\_area\_horizon.csv}). Prediction versus no prediction sets field
size once, as it sets disambiguation accuracy; how far ahead the network predicts does not additionally
scale it, at least across this range of $k$ and at fixed hidden size. This architecture therefore does
not by itself give a discount-gradient account of the dorsoventral axis.

\section{Offline replay: extent follows heading information, content follows aliasing}
\label{si:replay}

A predictive network can be run offline, driven by its own predicted observation, to generate
trajectories without moving through the arena \citep{levenstein2024}. Replay appears with prediction.
The coverage of the arena by an offline trajectory, relative to a waking path of equal length, steps up
between $k=0$ and $k=1$, the same range as disambiguation accuracy, and falls as heading information is
removed (main text, Fig.~\mainFigFunction b). In the main networks the sequenceness of the rollout (the
rank correlation between principal-axis position and time, against time-shift and cell-shuffle nulls)
reaches $0.53$ under \textit{full} (waking $0.56$; its own cell-shuffle floor $0.25$).

A shuffled rollout covers $1.57\times$ the waking path, more than \emph{any} of our networks, the best
of which reaches $1.30\times$. Coverage rewards incoherence: a trajectory that teleports visits more of
the arena than one that walks. It is a measure of extent, not of structure, and cannot by itself show
structured replay. Sequenceness is the readout that carries that claim, and it is the one with a null
that the networks clear (\textit{full} $0.53$ against a floor of $0.25$). We report coverage for its
$k=0 \to k=1$ step, with its shuffle null beside it.

Comparing signals needs one correction to the measurement. Coverage and sequenceness are scored on
position decoded by a linear readout of the raw arena coordinate, and an aliased code defeats that
readout: when $x$ and $R^2x$ share a state, the best linear estimate of position is their midpoint, the
arena centre, so the decoded replay of an aliased network shrinks toward the centre whatever the network
does. In raw coordinates, coverage at $k=1$ runs $1.30$, $0.80$, $0.45$ and $0.31$ times waking under
\textit{full}, \textit{parity}, \textit{axis} and \textit{const}. Decoded in the fundamental domain,
which an aliased code supports, and divided by the same waking reference, it runs $0.69$, $0.45$, $0.49$
and $0.37$. The signals then order by the bits of heading they carry, and the matched pair, which
differs only in aliasing, does not separate consistently: \textit{parity} against \textit{axis} gives
$p = 0.31$ at $k=1$ and $p = 0.59$ at $k=3$, and at $k=5$ \textit{parity} is higher ($0.47$ against
$0.42$, $p = 0.041$; $n = 6$ per cell). The replicate networks give the same ordering with a classifier
over the cells of one domain, scored on held-out paths (Methods): offline coverage within one domain is
$0.836$ of waking under \textit{full}, $0.248$ under \textit{parity}, $0.300$ under \textit{axis} and
$0.189$ under \textit{const} ($n = 10$ each), and here the aliased \textit{axis} code covers more of the
domain than the \textit{parity} code, which separates partners ($p = 7.6\times10^{-5}$). Sequenceness
shares the raw-coordinate readout, so we do not compare it across signals.

What aliasing sets is the content of replay. Offline, a network that separates partners commits to one
domain (domain confidence $0.491$ under \textit{full} and $0.472$ under \textit{parity}, on a scale
whose maximum is $0.5$), and an aliased network does not ($0.131$ under \textit{axis} and $0.095$ under
\textit{const}; \textit{parity} against \textit{axis}, $p = 1.1\times10^{-5}$). An aliased network
replays on the quotient: it rehearses where it is within a domain as far as its head-direction signal
allows, and not which domain it is in.

Prediction therefore recruits the map and the replay at the same horizon, and the head-direction signal
then shapes them differently. The step from $k=0$ to $k=1$ that separates partners (main text,
Table~\mainTabHorizon) also takes offline coverage from at most $0.37\times$ waking under the
autoencoder, for every signal ($0.38\times$ within one domain), to $1.30\times$ under \textit{full},
and reconstructing the current view removes both readouts at once. Across signals at a fixed horizon the
two separate: aliasing follows how the head-direction signal transforms, and the extent of replay
follows how much heading information it carries. Disambiguation accuracy and mixed selectivity split
along the same line (main text).

One limit applies to the replay claim. Sequenceness is scored as $|\mathrm{Spearman}(x(t), t)|$, an
absolute value, so it measures whether a rollout is an ordered sweep at all and cannot tell whether that
sweep runs forward or in reverse. We therefore make no claim about forward versus reverse replay.
Reverse replay in animals is triggered by reward \citep{fosterwilson2006, dibabuzsaki2007} and this
network has no reward signal, so the account predicts that its sweeps should not show that
reward-linked form; testing this needs a directional statistic that we have not built.
"""

# The replay section was rewritten after CLAIM_REVIEW_replay_spiers.md; it lives in v5/si_replay.tex.
FIELD_SIZE = FIELD_SIZE.split(r'\section{Offline replay')[0] + Path('scratch/rewrite/v5/si_replay.tex').read_text()


def nav_rows(block_header):
    lines = NAV.read_text().splitlines()
    start = next(i for i, ln in enumerate(lines) if ln.startswith(block_header))
    rows = []
    for ln in lines[start + 1:]:
        if not ln.startswith('$C_'):
            break
        rows.append(ln.split('   %')[0].rstrip())
    return rows


single_rows = nav_rows('% --- single-goal table rows')
pair_rows = nav_rows('% --- paired-goal table rows')
assert len(single_rows) == 10 and len(pair_rows) == 16, (len(single_rows), len(pair_rows))
single_rows.insert(5, r'\addlinespace')
pair_rows.insert(8, r'\addlinespace')

NAVIGATION = r"""
\clearpage
\section{Navigation in closed loop: ground truth, declared predictions and a two-goal test}
\label{si:navigation}

The main text reports where an agent ends when a readout of the frozen code steers it to a goal, with
the view blanked on five of every six steps (Methods). This section gives the ground truth for that
test, the predictions written before any network was scored, and a second test with two goals in
sequence (\texttt{analysis/u1b\_blind\_loop.py}; \texttt{blind\_navigation.csv},
\texttt{blind\_navigation\_pair.csv} and the two matching \texttt{\_groundtruth} files).

\paragraph{Ground truth.} We first ran the test on codes built by hand ($200$ trials each). A readout
of the true state ends at the goal in $0.97$ of trials. A code that gives half-turn partners one state
ends at the goal and at its half-turn image in $0.49$ of trials each, and a code that gives all four
rotated positions one state ends at each image in $0.23$. A memoryless policy on the current view and
the head-direction signal ends at the goal in $0.07$ of trials, and random actions in $0.025$.

\begin{table}[h!]
\centering
\small
\caption{Where single-goal trials end, as a share of trials (mean over networks; $200$ trials per
network). Quarter-turn: the two quarter-turn images of the goal, given separately. None: the trial ended
at neither the goal nor any of its images.}
\label{tabS:nav}
\begin{tabular}{llccccc}
\toprule
arena & signal & $n$ & goal & half-turn image & quarter-turn images & none \\
\midrule
SINGLE_ROWS
\bottomrule
\end{tabular}
\end{table}

\paragraph{Declared predictions.} Three predictions were written before any network was scored
(Table~\ref{tabS:nav}). The first was that trained \textit{full} networks would exceed untrained ones by
at least $0.20$ with no overlap. It held in both arenas: $0.904$ against $0.498$ in $C_2$ (lowest
trained network $0.855$, highest untrained $0.545$) and $0.874$ against $0.488$ in $C_4$ ($0.805$
and $0.580$). The second was that aliased agents would divide their endpoints by the group that leaves
their signal unchanged. It held for \textit{axis} in both arenas and for \textit{const} in $C_4$. It
failed for \textit{const} in $C_2$: the quarter-turn images received $0.060$ of trials each, which is
$0.245$ of the trials that ended at any image, against a declared limit of $0.10$. The third was that
untrained networks would fall to the memoryless level, at most $0.17$. It failed: untrained networks
ended at the goal in $0.498$ and $0.488$ of trials. An untrained recurrent network is therefore not a
memoryless baseline in this test, and the comparison in the main text measures what training adds to it
($0.407$ in $C_2$ and $0.387$ in $C_4$), not the presence of memory.

\paragraph{Two goals in sequence.} Disoriented mice in a symmetric chamber adopt one of the
symmetry-related orientations of their map and keep it \citep{keinath2017}. To ask whether an aliased
network does the same, the agent was steered first to any image of one goal and then, with a second
readout, to any image of a second goal. In the \emph{far} design the second goal is placed so that its
half-turn image is the image nearest to the first goal. An agent that keeps one orientation through the
trial then ends both legs at images related by the same rotation (matched). An agent that goes to the
nearest image at each choice ends the second leg a half-turn away from the first (offset). In the
\emph{near} design the second goal is that half-turn image itself, both accounts predict matched
rotations, and the design is a control. On hand-built codes, an aliased code gives the offset in $1.00$
of the trials that reach both goals in the far design and matched rotations in $1.00$ in the near
design, and a code that adopts one random orientation per trial gives matched rotations in at least
$0.965$ in both designs.

\begin{table}[h!]
\centering
\small
\caption{Two goals in sequence (mean over networks; $200$ trials per network). Both: share of trials
that reach an image of each goal. Goal, goal: share of trials that end both legs at the true goals.
Goal, image: share of trials that end the first leg at the true goal and the second at the half-turn
image of the second goal. Matched and offset: shares of the trials that reach both.}
\label{tabS:navpair}
\begin{tabular}{lllcccccc}
\toprule
arena & signal & design & $n$ & both & goal, goal & goal, image & matched & offset \\
\midrule
PAIR_ROWS
\bottomrule
\end{tabular}
\end{table}

The aliased networks go to the nearest image at each choice (Table~\ref{tabS:navpair}). In the far
design the offset appears in $0.998$ (\textit{axis}, $C_2$), $0.972$ (\textit{const}, $C_2$), $0.996$
(\textit{axis}, $C_4$) and $0.995$ (\textit{const}, $C_4$) of the trials that reach both goals, against
a declared bar of $0.80$, and matched rotations in $0.000$. These networks do not keep one orientation
through a trial, which is a departure from the behaviour of the mice.

A second declared prediction failed. Agents steered by the \textit{full} code were predicted to end both
legs at the true goals in at least $0.80$ of trials. In the far design they did so in $0.319$ of trials
in $C_2$ (range over networks $0.125$--$0.670$) and $0.457$ in $C_4$ ($0.200$--$0.690$), and they ended
the second leg at the half-turn image of the second goal in $0.414$ and $0.271$ of trials. In the near
design they ended both legs at the true goals in $0.700$ and $0.588$ of trials and never at the image;
a readout of the true state does so in $0.97$. When the half-turn image of a goal lies nearer than the
goal, the readout of the \textit{full} code is therefore often drawn to the image, although the same
readout ended single-goal trials at the image in only $0.003$ of trials. We did not test the cause. One
candidate is that the value of a distant goal is small, so that the part of the \textit{full} code that
half-turn partners share gives the image enough value to compete. Under \textit{parity} the same error
occurs in $0.095$ ($C_2$) and $0.077$ ($C_4$) of trials. The separation of partners that the decoder
reports under \textit{full} and \textit{parity} is thus not complete for this readout in this geometry.
"""
NAVIGATION = NAVIGATION.replace('SINGLE_ROWS', '\n'.join(single_rows)).replace('PAIR_ROWS', '\n'.join(pair_rows))

text = sub_once(text, "\\clearpage\n\\section{Other architectures: aliasing is general, separating partners is not}",
                FIELD_SIZE.rstrip('\n') + "\n\n\\clearpage\n\\section{Other architectures: aliasing is general, separating partners is not}",
                'insert-fieldsize-replay')
text = sub_once(text, "\\clearpage\n\\section{A slow context state and rate remapping}",
                NAVIGATION.lstrip('\n').rstrip('\n') + "\n\n\\clearpage\n\\section{A slow context state and rate remapping}",
                'insert-navigation')
text = sub_once(text, r"\end{document}",
                "\\bibliographystyle{plainnat}\n\\bibliography{../references}\n\n\\end{document}", 'bibliography')

# ---- residual global replacements --------------------------------------------------------------
n_enc = len(re.findall(r'\bencodings?\b', text))
text = re.sub(r'\bencodings\b', 'signals', text)
text = re.sub(r'\bencoding\b', 'signal', text)
n_cmp = len(re.findall(r'\bcompass\b', text))
text = re.sub(r'\bcompass\b', 'head-direction signal', text)
print(f'{len(EDITS)} asserted edits; global: encoding x{n_enc}, compass x{n_cmp}')

SI.write_text(text)

for term in ['fold', 'orbit-phase', 'orbit phase', 'copy', 'copies', 'compass', 'lift', 'phase accuracy',
             'flipped bit', 'axis bit', 'full heading', '---', ' -- ', 'quotient law', 'glued']:
    hits = [(i + 1, ln.strip()[:110]) for i, ln in enumerate(text.splitlines()) if term in ln.lower()]
    if hits:
        print(f'residual "{term}": {len(hits)}')
        for i, ln in hits:
            print(f'   {i}: {ln}')
