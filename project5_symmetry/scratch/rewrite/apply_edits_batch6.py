#!/usr/bin/env python3
"""Batch 6 (2026-10-04, branch close-paper): register section 3, items 5, 4 and 9.

Item 5 (issue C4 in ISSUES_TO_CLOSE.md): the k = 0 control is an identity task (its target, the current
view, is also an input; E0 confirmed 2026-10-02), so it shows that an objective solvable without memory
leaves the compass unused, not that prediction specifically is required. The one memory-requiring
non-predictive objective tried (delayed reconstruction, d = 1 and 3; j5_d1, j5_d3) formed no map:
sRSA 0.164-0.180 per encoding (n = 6 each) against untrained s2 networks 0.243 (n = 5,
Report/data/srsa_reference.csv). Claims narrowed to "among the objectives tested". Tagged CLAIM.
Item 4: SI captions cite a persistent-homology result that rests on the PCA-6 readout (15/45 correct on
ideal codes, Report/data/b1_readout_groundtruth.csv) and a main-text Limitations passage that no longer
exists; the two captions also contradict each other. Removed. Tagged CLAIM.
Item 9: the within-episode label z = phase(t) XOR phase(0) is invariant under the half-turn, so its
decodability does not conflict with an exact fold; the "decodable-but-drifting fold" wording is replaced.
Tagged CLAIM (interpretation only; numbers unchanged).
Same matching rules as batches 1-5. Run from project5_symmetry/.
"""
import re
import sys
from pathlib import Path

MS = "Report/elife/main_best.tex"
SI = "Report/elife/supplementary.tex"

EDITS = [
# --- item 5: objective claims -------------------------------------------------------------------------
("B6-01", MS, "CLAIM",
 r"""What breaks the account is reconstruction, not prediction. A matched autoencoder discards the compass,""",
 r"""What breaks the account is reconstructing the current view instead of predicting the next one. A
matched autoencoder discards the compass,"""),
("B6-02", MS, "CLAIM",
 r"""It is built only under a
\emph{predictive} objective, since a matched reconstruction objective folds every encoding alike, and""",
 r"""Of the objectives tested, only
prediction builds it: a matched objective that reconstructs the current view folds every encoding
alike, and"""),
("B6-03", MS, "CLAIM",
 r"""where a reconstruction objective leaves it far below""",
 r"""where reconstructing the current view leaves it far below"""),
("B6-04", MS, "CLAIM",
 r"""and one step is enough. Everything downstream, the ceiling, the replay, and the lesion effects, is
therefore not a property of a network that happens to also predict. It is what a fixed architecture
does \emph{because} the objective is prediction.""",
 r"""and one step is enough. The control has a limit. Because the target at $k=0$ is also part of the
input, the task needs no memory, so the result shows that an objective solvable without memory leaves
the compass unused; it does not separate prediction from other objectives that need memory. We tried
one, reconstructing the view seen $d = 1$ or $3$ steps earlier, and it formed no map (spatial
representational similarity $0.164$--$0.180$ across encodings, $n = 6$ each, below untrained networks
in the same arena at $0.243$, $n = 5$; Supplementary Information), so it cannot answer the question.
Among the objectives tested, everything downstream, the ceiling, the replay, and the lesion effects,
appears only when the objective is prediction."""),
("B6-05", MS, "CLAIM",
 r"""and it is a property of \emph{prediction} (under reconstruction the compass is
inert, Table~\ref{tab:horizon}).""",
 r"""and, among the objectives tested here, it needs \emph{prediction} (reconstructing the
current view leaves the compass inert, Table~\ref{tab:horizon})."""),

# --- item 9: within-episode phase ---------------------------------------------------------------------
("B6-06", MS, "CLAIM",
 r"""The fold is therefore decodable-but-drifting: the
network keeps a locally coherent orbit-frame for a window after an episode starts, which
attenuates toward the steady-state floor rather than vanishing at the first step (an instantaneous
fold) or never appearing at all (a code with no phase information to lose).""",
 r"""The label $z$ is unchanged when a trajectory is
replaced by its half-turn image, so decoding it does not conflict with an exact fold: it reads whether
the agent is still in the half of the arena where the episode began, a property of the path rather
than of the absolute position. The network keeps this relative frame for a window after an episode
starts, and the frame attenuates toward the steady-state floor rather than vanishing at the first step
or never appearing at all."""),

# --- item 4: SI topology captions ---------------------------------------------------------------------
("B6-07", SI, "CLAIM",
 r"""This is consistent
with the persistent-homology analysis, which does not recover the arenas' loop topology (main
text, Limitations): the code is metrically organised well before, and without ever cleanly
acquiring, the arena's topology.}""",
 r"""We do not read topology
from these networks: a persistent-homology readout on six principal components recovers the correct
first Betti number in only $15$ of $45$ ideal place codes of known topology
(\texttt{b1\_readout\_groundtruth.csv}).}"""),
("B6-08", SI, "CLAIM",
 r"""the manifolds nonetheless remain
moderately high-dimensional (intrinsic dimension $5$--$7$), consistent with the persistent-homology
result that a single loop is recoverable but higher-genus topology is not.""",
 r"""the manifolds nonetheless remain
moderately high-dimensional (intrinsic dimension $5$--$7$)."""),
]


def pattern(old):
    return re.compile(r"\s+".join(re.escape(tok) for tok in old.split()))


def main():
    texts = {MS: Path(MS).read_text(), SI: Path(SI).read_text()}
    log = ["# Edit log, batch 6 (2026-10-04, branch close-paper)\n",
           "Register section 3, items 5 (objective claims), 4 (SI topology captions), 9 (within-episode phase).",
           "Numbers: see apply_edits_batch6.py docstring. Tags: CLAIM = claim changes (approved 2026-10-04).\n"]
    for eid, f, tag, old, new in EDITS:
        pat = pattern(old)
        n = len(pat.findall(texts[f]))
        if n != 1:
            sys.exit(f"STOP: edit {eid} matched {n} times in {f}; nothing written")
        texts[f] = pat.sub(lambda m: new, texts[f], count=1)
        log += [f"## {eid} [{tag}] {Path(f).name}", "OLD:", "```", old, "```", "NEW:", "```", new, "```", ""]
    for f, t in texts.items():
        Path(f).write_text(t)
    Path("scratch/rewrite/EDIT_LOG_batch6.md").write_text("\n".join(log))
    print(f"applied {len(EDITS)} edits; log: scratch/rewrite/EDIT_LOG_batch6.md")


if __name__ == "__main__":
    main()
