"""Apply the claim-review fixes (CLAIM_REVIEW_replay_spiers.md), the navigation disclosures and the
'encoding' -> 'signal' harmonisation to the v5 section files.

Every number added here was recomputed from Report/data (analysis/replay_coverage_stats.py,
analysis/si_navigation_tables.py, and the inline checks logged in EDIT_LOG_v5.md).
Run once from project5_symmetry/:  python3 scratch/rewrite/apply_review_fixes_v5.py
"""
import re
from pathlib import Path

V5 = Path('scratch/rewrite/v5')


def pat(old):
    return r'\s+'.join(re.escape(tok) for tok in old.split())


def sub_once(text, old, new, tag):
    hits = re.findall(pat(old), text)
    assert len(hits) == 1, f'{tag}: expected 1 match, found {len(hits)}'
    return re.sub(pat(old), lambda m: new, text, count=1)


def sub_span(text, start, end, new, tag):
    """Replace from the unique `start` anchor through the unique `end` anchor (inclusive)."""
    rx = re.compile(pat(start) + r'.*?' + pat(end), re.S)
    hits = rx.findall(text)
    assert len(hits) == 1, f'{tag}: expected 1 span, found {len(hits)}'
    return rx.sub(lambda m: new, text, count=1)


# ---------------------------------------------------------------- 12_results_c: replay
p = V5 / '12_results_c.tex'
t = p.read_text()
t = sub_span(t, r"One step of prediction also gives these networks the capacity to generate trajectories offline,",
             r"aliased networks do not commit to a domain (Supplementary Information).",
             r"""One step of prediction also lets these networks generate trajectories offline, driven by their own
predicted views \citep{levenstein2024}. The number of cells that such a trajectory visits steps up
between $k=0$ and $k=1$ under \textit{full}, \textit{parity} and \textit{axis}
(Fig.~\ref{fig:function}b). Replay is extensive only under \textit{full}: within a domain, an offline
trajectory covers $0.84$ of what a waking path covers, against $0.25$ under \textit{parity}, $0.30$
under \textit{axis} and $0.19$ under \textit{const} ($n = 10$ networks each). Aliasing is not what
limits it. In both decoders we used, the aliased \textit{axis} code covers no less than the
\textit{parity} code. The sizes of these ratios depend on the decoder, and we draw no further conclusion
from replay (Supplementary Information).""", 'replay-main')
t = sub_once(t,
             r"self-generated offline trajectory as a fraction of a wake path of equal length (dashed line, wake). Both step up at $k = 1$ and are ordered by how much heading information the signal keeps. Position is decoded in raw arena coordinates, which an aliased code does not support, so the panel understates replay under \textit{axis} and \textit{const} (Supplementary Information);",
             r"self-generated offline trajectory as a fraction of one reference waking path of equal length (dashed line). Coverage steps up at $k = 1$. Position is decoded in raw arena coordinates, which an aliased code does not support, so the panel does not give a valid comparison across signals (Supplementary Information);",
             'replay-caption')
t = sub_once(t, r"(rotated by a random $\pm 90^\circ$ before encoding).",
             r"(rotated by a random $\pm 90^\circ$ before the signal is computed).", 'enc-noise')
t = sub_once(t, r"aliased in $C_2$ and $C_4$, with no imposed encoding.}",
             r"aliased in $C_2$ and $C_4$, with no supplied signal.}", 'enc-learned')
p.write_text(t)

# ---------------------------------------------------------------- 21_discussion_b: tables, Spiers
p = V5 / '21_discussion_b.tex'
t = p.read_text()
t = sub_span(t, r"& \citet{levenstein2024} & offline trajectories exceed the coverage of a wake path of equal",
             r"improves no further with a longer one",
             r"""& \citet{levenstein2024} & offline coverage steps up with one step of prediction; within a
domain an offline trajectory covers $0.84$ of a waking path under \textit{full} and $0.19$--$0.30$ under
the weaker signals ($n = 10$ each), and under the autoencoder no signal exceeds $0.38\times$ the
reference path""", 'tab-replay')
t = sub_span(t, r"in the first three steps after entry); under a graded cue, repetition stays at ceiling while a",
             r"& partly, input-driven \\[4pt]",
             r"""in the first three steps after entry); a weak cue adds a room signal only while the cue is
present, and no rate code that our readouts detect (Discussion)
& not reproduced \\[4pt]""", 'tab-rate')
t = sub_span(t, r"The rate-remapping row is where the model and the animals part on aliasing itself.",
             r"strongest in the first three steps.",
             r"""The rate-remapping row is where the model and the animals part on aliasing itself.
\citet{spiers2015} reported repetition together with a slight rate-based discrimination between
visually identical compartments: $13$ of $68$ cells kept the same rank order of firing across the four
compartments in two baseline sessions, against $3$ expected by chance, and the authors describe the
effects as ``mild in degree compared with previous studies.'' Our networks, given identical rooms, keep
no trace of the room away from the entrance. On held-out paths the room decodes at chance ($0.497$,
two-room networks in Results), and what survives is a memory of the last entry, strongest in the first
three steps.

Real compartments are never perfectly identical, so we asked whether a cue too weak to separate the
rooms' maps would produce the animal result. We added a tint to the views of room B, set through
Eq.~\ref{eq:bound} to single-view discriminabilities up to $d' = 3$, and trained networks at each level
(Methods). Field repetition stayed at ceiling across the sweep ($0.997$). A room decoder that holds out
whole paths and local cells rose with the cue, from $0.507$ to $0.573$ (Spearman $\rho = 0.89$,
$n = 48$). The sweep cannot say whether the networks learned this signal, because the cue used in
training and the cue present at test rise together. Crossing the two shows that the signal is the cue
present at test. Networks trained with no cue and tested with the cue at $2/255$ decode the room as well
as networks trained on it ($0.537$ against $0.538$, $n = 12$ and $6$; difference $0.002$, $95\%$
interval $-0.014$ to $0.017$), and networks trained on the cue and tested without it decode at chance
($0.504$, $n = 6$). The cue also produces no rate code that our readouts detect. A rate-asymmetry
readout matched for occupancy reads $0.030$ on a synthetic code whose units change gain between rooms
with a standard deviation of $0.1$, $0.011$ on an aliased synthetic code, and $0.007$ to $0.009$ in the
networks without and with the cue (Supplementary Information). We therefore do not count this as the
rate-based discrimination of \citet{spiers2015}: without a cue the model shows no room signal, and with
a cue it shows the cue. The prediction declared before the sweep, that rate changes would precede
changes in field position as the cue grows, remains undecided, because neither changed over the range
tested.""", 'spiers-paragraph')
p.write_text(t)

# ---------------------------------------------------------------- 30_methods
p = V5 / '30_methods.tex'
t = p.read_text()
t = sub_once(t, r"(\texttt{analysis/l2l3\_replay\_theta.py}) passes the heading through each network's own encoding,",
             r"(\texttt{analysis/l2l3\_replay\_theta.py}) passes the heading through each network's own head-direction signal,",
             'methods-replay-enc')
t = sub_once(t, r"$0.010$ and its mean domain confidence by at most $0.007$ (single networks: $0.023$ and $0.015$).",
             r"$0.010$ and its mean domain confidence by at most $0.007$ (single networks: $0.023$ and $0.015$). Before any network was scored, a rollout whose within-domain coverage is below $0.25$ of the waking coverage was declared a rollout that does not move. The ridge readouts were also run on the replicate networks and scored against decoded held-out waking paths (\texttt{analysis/replay\_ridge\_replicate.py}; \texttt{replay\_ridge\_replicate.csv}). The reference waking path of \texttt{run\_replay.py} is a single path, the same for every network.",
             'methods-replay-guard')
t = sub_once(t, r"(\texttt{analysis/l6\_diagnostics.py}; \texttt{cue\_passthrough.csv}).",
             r"(\texttt{analysis/l6\_diagnostics.py}; \texttt{cue\_passthrough.csv}), and networks trained with the cue at $2/255$ were evaluated without it (\texttt{cue\_trained\_tested\_without.csv}).",
             'methods-cue')
t = sub_once(t,
             r"trials, a memoryless policy on the current view and encoded heading in $0.07$, and random actions in $0.025$ (\texttt{blind\_navigation.csv}).",
             r"trials, a memoryless policy on the current view and the head-direction signal in $0.07$, and random actions in $0.025$ (\texttt{blind\_navigation\_groundtruth.csv}; network results in \texttt{blind\_navigation.csv}). A second test steers the agent to one goal and then, with a second readout, to another; its design, ground truth and declared predictions are in the Supplementary Information.",
             'methods-nav')
t = sub_once(t, r"\paragraph{Head-direction encodings.}", r"\paragraph{Head-direction signals.}", 'methods-enc-head')
p.write_text(t)

# ---------------------------------------------------------------- 13_results_d: navigation
p = V5 / '13_results_d.tex'
t = p.read_text()
t = sub_once(t,
             r"steered by the \textit{axis} code ended at the goal or at its half-turn image in $0.952$ of trials and at a quarter-turn image in $0.001$.",
             r"steered by the \textit{axis} code ended at the goal or at its half-turn image in $0.952$ of trials and at a quarter-turn image in $0.001$. An agent steered by the \textit{parity} code, which carries the same single bit, reached the goal less often ($0.604$) and ended at the half-turn image in $0.001$ of trials.",
             'nav-parity')
t = sub_once(t,
             r"rotational errors, and only the rotations that leave its head-direction signal unchanged.",
             r"rotational errors, and only the rotations that leave its head-direction signal unchanged. A second test, with two goals in sequence, qualifies this in one respect. When the half-turn image of the second goal lay nearer than the goal itself, agents steered by the \textit{full} code ended at the image in $0.41$ of trials in the $C_2$ arena, against a declared prediction that they would reach the goal (Supplementary Information). For this readout, the separation of partners under \textit{full} is incomplete when the goal is distant.",
             'nav-pair')
p.write_text(t)

# ---------------------------------------------------------------- 10_results_a: theorem wording
p = V5 / '10_results_a.tex'
t = p.read_text()
t = sub_once(t, r"the head-direction encoding is $G$-invariant, $\phi(h + g) = \phi(h)$ for every $g \in G$,",
             r"the head-direction signal $\phi$ is $G$-invariant, $\phi(h + g) = \phi(h)$ for every $g \in G$,",
             'theorem-signal')
p.write_text(t)

# ---------------------------------------------------------------- global: encoding -> signal
total = 0
for f in sorted(V5.glob('[0-3]*.tex')):
    t = f.read_text()
    keep = {}

    def protect(m):
        key = f'@@K{len(keep)}@@'
        keep[key] = m.group(0)
        return key
    t2 = re.sub(r'\\(?:label|ref)\{tab:encodings\}', protect, t)
    n = len(re.findall(r'\bencodings?\b', t2))
    t2 = re.sub(r'\bencodings\b', 'signals', t2)
    t2 = re.sub(r'\bencoding\b', 'signal', t2)
    for k, v in keep.items():
        t2 = t2.replace(k, v)
    if n:
        f.write_text(t2)
        print(f'{f.name}: encoding -> signal x{n}')
    total += n
print('done; encoding replacements:', total)
