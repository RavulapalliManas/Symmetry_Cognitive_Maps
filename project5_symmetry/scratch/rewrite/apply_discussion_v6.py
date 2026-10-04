"""Discussion fixes for v6 (cold read v6, sections 2 and 5). Each replacement must match once.
Run from project5_symmetry/ after apply_terms_v6.py.
"""
import re
from pathlib import Path

V6 = Path('scratch/rewrite/v6')


def ws(old):
    return r'\s+'.join(re.escape(t) for t in old.split())


def sub_once(text, old, new, tag):
    n = len(re.findall(ws(old), text))
    if n == 0 and re.search(ws(new), text):
        return text
    assert n == 1, (tag, n)
    return re.sub(ws(old), lambda m: new, text, count=1)


EDITS = {
    '20_discussion_a.tex': [
        ('d0-speed',
         r"Any self-motion signal can separate only those symmetric positions at which it reads differently, and a pure speed signal separates almost none.",
         r"Any self-motion signal can separate only those corresponding positions at which it reads differently; a speed signal, which no rotation or translation changes, separates none of them (the \textit{const} networks receive speed alone)."),
        ('d1-must',
         r"The symmetry argument gives the reason. A head-direction signal reads the same in translated rooms and differently in rotated ones, so the inputs of a predictive network are identical across parallel compartments and differ across radial ones. The network must fold the first and may separate the second.",
         r"The theorem suggests the reason. A head-direction signal reads the same in translated rooms and differently in rotated ones, so the inputs of a predictive network are identical across parallel compartments, apart from the corridor, and differ across radial ones. Our networks fold the first and separate the second."),
        ('d1-prediction',
         r"and, among the objectives tested here, it requires prediction (reconstructing the current view leaves the head-direction signal unused, Table~\ref{tab:horizon}).",
         r"and, among the objectives tested here, separating rotated places required prediction (reconstructing the current view left the head-direction signal unused in the $C_2$ arena, Table~\ref{tab:horizon}, and left translated and rotated rooms indistinguishable in the two-room maze, Supplementary Information)."),
        ('d2-abolish',
         r"\citet{harland2017} ran this experiment. Bilateral lesions of the lateral mammillary nuclei abolish the head-direction signal and do not merely degrade it:",
         r"\citet{harland2017} ran this experiment. Complete bilateral lesions of the lateral mammillary nuclei abolish the head-direction signal and do not merely degrade it:"),
        ('d2-prediction',
         r"The prediction, its null half included, is what the data show, with no parameter fitted.",
         r"The model agrees with both halves of this result, the null half included, with no parameter fitted to it, although it was built after these data were published."),
        ('d2-calton',
         r"Our networks show both outcomes (Fig.~\ref{fig:lesion}d).",
         r"Our networks show both outcomes (Fig.~\ref{fig:lesion}d): fields multiply in the symmetric arenas and not in the arena with no symmetry, although there our field count falls where Calton et al.\ found no significant change (Table~\ref{tab:bio})."),
        ('d2-carpenter',
         r"In our terms the repeated code is the folded one, and it separates once the animal acquires any cue (a faint distal landmark, a learned context) that distinguishes the compartments where the head-direction signal could not. We did not model this transition.",
         r"In our terms the repeated code is the folded one, and it would separate once the animal learns to use a cue that distinguishes the compartments where the head-direction signal could not. Our networks do not do this: a weak cue changes their code only while it is present, and they do not learn to use it (below). The transition therefore needs something the model lacks."),
        ('d3-title',
         r"\subsection*{A head-direction signal unchanged by rotation exists in cortex, and the map does not read it}",
         r"\subsection*{Cortex has a head-direction signal that rotation leaves unchanged. Does the map read it?}"),
        ('d3-axis',
         r"Our central manipulation sets a one-bit signal that a half-turn leaves unchanged (\textit{axis}) against a one-bit signal that it reverses (\textit{half}). One could object that nothing in the brain resembles \textit{axis}. Something does.",
         r"Our central manipulation sets a one-bit signal that a half-turn leaves unchanged (\textit{axis}) against a one-bit signal that it reverses (\textit{half}). One could object that nothing in the brain resembles \textit{axis}. Something does."),
        ('d3-numbers',
         r"and its units are already $93\%$ bidirectional while corresponding positions remain separated (accuracy $0.971$, orbit-held-out decoder); put the same signal in the $C_2$ arena and the tuning barely moves ($0.997$) while the map folds ($0.552$).",
         r"and its units are already $93\%$ bidirectional while corresponding positions remain separated (accuracy $0.964$); put the same signal in the $C_2$ arena and the tuning barely moves ($0.997$) while the map folds ($0.501$)."),
        ('d3-m',
         r"$1/4$ ceiling with \emph{flat} tuning ($m_1 = 0.011$, $m_2 = 0.009$), because",
         r"$1/4$ ceiling with \emph{flat} tuning (one-peaked modulation $m_1 = 0.011$, two-peaked modulation $m_2 = 0.009$; Methods), because"),
        ('d3-ellipsis',
         r"A fully folded map can come with no directional tuning, and a map that separates every position with strongly bidirectional tuning. \emph{No multidirectional tuning curve in cortex licenses an inference about the hippocampal map}, and neither does its absence.",
         r"A fully folded map can come with no directional tuning. A map that separates every position can come with strongly bidirectional tuning. In these networks, therefore, a multidirectional tuning curve says nothing about whether the map is folded, and neither does its absence; we expect the same caution to apply to recordings."),
        ('d3-grid',
         r"where the postrhinal head-direction signal becomes bidirectional while entorhinal grid maps a synapse away do not move:",
         r"where the postrhinal head-direction signal becomes bidirectional while grid maps in medial entorhinal cortex do not move:"),
    ],
    '21_discussion_b.tex': [
        ('d4-null',
         r"(the head-direction null in medial entorhinal cortex and parasubiculum, $W = 207$, $p = 0.62$, carries this point;",
         r"(the head-direction null in medial entorhinal cortex and parasubiculum, $W = 207$, $p = 0.62$, a failure to reject on a test of unknown power, is the evidence for this point and it is weak;"),
        ('d4-dense',
         r"Our result supplies the state space. Under $G$-equivariance, with a $G$-invariant prior and a policy measurable with respect to the aliased belief, the agent's belief process descends to a Markov process on $X/G$, because $G$-related states are belief-indistinguishable \citep[][Lemma~1]{nguyen2023equivariant}. The equivalence is set by the observation model, the head-direction signal included, and not by the symmetry of the underlying decision process alone. The half-turn is a symmetry of that process under every signal, so a label taken from it, such as a symmetry-induced homomorphism \citep{ravindran2004, vanderpol2020}, would predict a fold under \textit{full} and \textit{half} as well, which the data reject. The right objects are the causal states of the observation process, the coarsest partition of histories that preserves their predicted futures \citep{shalizi2001computational}. Recurrent networks trained to predict their next observation approximate them \citep{zhang2019causal}, and histories in one causal state are bisimilar \citep{ferns2004, zhang2019causal}. The folded code is then the coarsest partition of histories that preserves the agent's future observations; for fully observed decision processes the corresponding object is the model-irrelevance abstraction \citep{li2006}. For \textit{axis} and \textit{const} in the $C_2$ arena the observations are \emph{exactly} bisimilar (the distinguishable fraction in Table~\ref{tab:bound} is $0.000$), which is why the fold there is exact.",
         r"Our result supplies the state space: under the conditions of the theorem, corresponding positions are indistinguishable to the agent, so its belief evolves on the folded arena $X/G$ \citep[][Lemma~1]{nguyen2023equivariant}. What decides the fold is the observation model, the head-direction signal included, and not the symmetry of the arena alone. A state abstraction built from the arena's symmetry would therefore predict a fold under \textit{full} and \textit{half} as well, which the data reject. Methods relates the fold to the formal notions of state abstraction in reinforcement learning."),
        ('d4-models-row',
         r"Boundary-vector / geometry \citep{hartley2000} & partly & yes & no (predicts repetition in both) \\[3pt]",
         r"Boundary-vector / geometry \citep{hartley2000} & partly & yes & only through a head-direction signal that anchors the boundary bearings, which is the account tested here \\[3pt]"),
        ('d5-most',
         r"Tables~\ref{tab:bio} and~\ref{tab:bio2} score the model against the animal literature. Most rows are reproduced without fitting, and the departures are of three kinds. The two rows marked \emph{absent} are architectural:",
         r"Tables~\ref{tab:bio} and~\ref{tab:bio2} score the model against the animal literature. Of the $13$ rows, $5$ are reproduced (one of them only in direction), $3$ are consistent or partly reproduced, and $5$ are departures. The two rows marked \emph{absent} are architectural:"),
        ('d5-replay',
         r"reference path & reproduced \\[4pt]",
         r"reference path; the role of the head-direction signal is not resolved (Supplementary Information) & partly \\[4pt]"),
        ('lim-corridor',
         r"(a temporal-conditioning analysis rules out corridor memory as the alternative, Methods).",
         r"(an analysis by time since entering a room argues against corridor memory as the explanation, Methods)."),
        ('lim-jargon',
         r"while repetition holds near ceiling ($0.98$--$0.99$), supporting architecture-robustness over horizon-limitation, though $k = 5$ and $k = 10$ remain untested.",
         r"while repetition holds near ceiling ($0.98$--$0.99$). The failure to separate translated rooms is therefore not a matter of a short horizon in this range, though $k = 5$ and $k = 10$ remain untested."),
    ],
}

for fname, edits in EDITS.items():
    p = V6 / fname
    s = p.read_text()
    for tag, old, new in edits:
        s = sub_once(s, old, new, f'{fname}:{tag}')
    p.write_text(s)
    print(fname, len(edits))
