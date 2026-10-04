#!/usr/bin/env python3
"""Batch 2 (2026-10-02, branch close-paper): W7 performed-honesty phrases, W3 repetition-score
definition. Same rules as batch 1: whitespace-insensitive, each old text must match exactly once,
otherwise nothing is written. Hedges listed in REWRITE_INVARIANTS.md §4 keep their strength.
Run from project5_symmetry/.
"""
import re
import sys
from pathlib import Path

MS = "Report/elife/main_best.tex"

EDITS = [
("W7-01", r"That residual is small, but it is real rather than noise ($p = 0.008$, Wilcoxon, $n = 8$), and we neither round it away nor lean on it. It is the incomplete fold we return to in the Discussion, where its size and cause are the subject.",
          r"That residual is small but real ($p = 0.008$, Wilcoxon, $n = 8$); the Discussion returns to its size and cause."),
("W7-02", r"it is plainly a live spatial code", r"it is a live spatial code"),
("W7-03", r"and it does so with one systematic exception we report rather than round away.", r"and it does so with one systematic exception."),
("W7-04", r"One caveat belongs beside the coverage numbers, not in a supplement. A shuffled rollout covers", r"A shuffled rollout covers"),
("W7-05", r"We report coverage because the $k=0 \to k=1$ step is real and matters, and we report its null because it is unflattering.",
          r"We report coverage for its $k=0 \to k=1$ step, with its shuffle null beside it."),
("W7-06", r"The consequence for reading real data is worth stating plainly, because it is otherwise got backwards:",
          r"For reading real data, the consequence is easy to get backwards:"),
("W7-07", r"Two honest qualifications. The remapping was", r"Two qualifications apply. The remapping was"),
("W7-08", r"Three qualifications decide the weight this bears, and we state all three.", r"Three qualifications decide the weight this bears."),
("W7-09", r"mammalian cortex; we say approximately and mean it, and every claim built on it inherits that.",
          r"mammalian cortex, and every claim built on it inherits the word approximately."),
("W7-10", r"are not an embarrassment; they are the theory's two conditions realised side by side,",
          r"are the theory's two conditions realised side by side,"),
("W7-11", r"The distinction is not pedantry, and our networks enforce it in both directions.",
          r"Our networks enforce the distinction in both directions."),
("W7-12", r"Nor is it \emph{necessary}, the half we nearly missed: the most completely folded networks",
          r"Nor is it \emph{necessary}: the most completely folded networks"),
("W7-13", r"We must be equally clear about a mechanism we do \emph{not} reproduce and cannot rule out: \citet{alexander2020} propose that",
          r"A mechanism we do \emph{not} reproduce and cannot rule out comes from \citet{alexander2020}, who propose that"),
("W7-14", r"This is an honest negative on the rate-leads-position prediction, as pre-registered.",
          r"This is a negative result on the rate-leads-position prediction, as pre-registered."),
("W7-15", r"The first is a prediction we would stake the account on, and it is sharper than it looks",
          r"The first is the account's central prediction, and it is sharper than it looks"),
("W7-16", r"Two assumptions do work here and we would rather name them: that the hippocampus",
          r"Two assumptions do work here: that the hippocampus"),
("W7-17", r"The fourth cell, two cues and lesioned, is the one genuinely open, and it is the one the account stands on; a null there would be a serious problem for us, and we say so.",
          r"The fourth cell, two cues and lesioned, is the open one, and the account stands on it: a null there would count against the account."),
("W7-18", r"in these data; we report it as such.", r"in these data."),
# W3: define the repetition score (run_compartments.py, repetition_index).
("W3-a", r"the fields repeated almost exactly across the rooms (repetition $0.997$)",
         r"the fields repeated almost exactly across the rooms (repetition score $0.997$, the median correlation of a unit's firing map between the two rooms; Methods)"),
("W3-b", r"Room decoding (\texttt{label\_rooms}) is restricted to room-interior timesteps for exactly this reason.",
         r"Room decoding (\texttt{label\_rooms}) is restricted to room-interior timesteps for exactly this reason. A network's repetition score is the median, over its 100 most variable units, of the Pearson correlation between a unit's mean activity map in one room and in the other, computed over the matched room-interior cells visited at least five times in both rooms (\texttt{run\_compartments.py})."),
]


def pattern(old):
    return re.compile(r"\s+".join(re.escape(tok) for tok in old.split()))


def main():
    t = Path(MS).read_text()
    log = ["# Edit log, batch 2 (2026-10-02, branch close-paper)\n",
           "W7: stance phrases removed; hedges in REWRITE_INVARIANTS.md §4 keep their strength",
           "(small but real; approximately, not exactly; pre-registered negative; consistent with but",
           "not diagnostic). W3: repetition score defined from run_compartments.py:repetition_index.\n"]
    for eid, old, new in EDITS:
        pat = pattern(old)
        n = len(pat.findall(t))
        if n != 1:
            sys.exit(f"STOP: edit {eid} matched {n} times; nothing written")
        t = pat.sub(lambda m: new, t, count=1)
        log += [f"## {eid}", "OLD:", "```", old, "```", "NEW:", "```", new, "```", ""]
    Path(MS).write_text(t)
    Path("scratch/rewrite/EDIT_LOG_batch2.md").write_text("\n".join(log))
    print(f"applied {len(EDITS)} edits; log: scratch/rewrite/EDIT_LOG_batch2.md")


if __name__ == "__main__":
    main()
