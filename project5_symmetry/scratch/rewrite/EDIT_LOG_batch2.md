# Edit log, batch 2 (2026-10-02, branch close-paper)

W7: stance phrases removed; hedges in REWRITE_INVARIANTS.md §4 keep their strength
(small but real; approximately, not exactly; pre-registered negative; consistent with but
not diagnostic). W3: repetition score defined from run_compartments.py:repetition_index.

## W7-01
OLD:
```
That residual is small, but it is real rather than noise ($p = 0.008$, Wilcoxon, $n = 8$), and we neither round it away nor lean on it. It is the incomplete fold we return to in the Discussion, where its size and cause are the subject.
```
NEW:
```
That residual is small but real ($p = 0.008$, Wilcoxon, $n = 8$); the Discussion returns to its size and cause.
```

## W7-02
OLD:
```
it is plainly a live spatial code
```
NEW:
```
it is a live spatial code
```

## W7-03
OLD:
```
and it does so with one systematic exception we report rather than round away.
```
NEW:
```
and it does so with one systematic exception.
```

## W7-04
OLD:
```
One caveat belongs beside the coverage numbers, not in a supplement. A shuffled rollout covers
```
NEW:
```
A shuffled rollout covers
```

## W7-05
OLD:
```
We report coverage because the $k=0 \to k=1$ step is real and matters, and we report its null because it is unflattering.
```
NEW:
```
We report coverage for its $k=0 \to k=1$ step, with its shuffle null beside it.
```

## W7-06
OLD:
```
The consequence for reading real data is worth stating plainly, because it is otherwise got backwards:
```
NEW:
```
For reading real data, the consequence is easy to get backwards:
```

## W7-07
OLD:
```
Two honest qualifications. The remapping was
```
NEW:
```
Two qualifications apply. The remapping was
```

## W7-08
OLD:
```
Three qualifications decide the weight this bears, and we state all three.
```
NEW:
```
Three qualifications decide the weight this bears.
```

## W7-09
OLD:
```
mammalian cortex; we say approximately and mean it, and every claim built on it inherits that.
```
NEW:
```
mammalian cortex, and every claim built on it inherits the word approximately.
```

## W7-10
OLD:
```
are not an embarrassment; they are the theory's two conditions realised side by side,
```
NEW:
```
are the theory's two conditions realised side by side,
```

## W7-11
OLD:
```
The distinction is not pedantry, and our networks enforce it in both directions.
```
NEW:
```
Our networks enforce the distinction in both directions.
```

## W7-12
OLD:
```
Nor is it \emph{necessary}, the half we nearly missed: the most completely folded networks
```
NEW:
```
Nor is it \emph{necessary}: the most completely folded networks
```

## W7-13
OLD:
```
We must be equally clear about a mechanism we do \emph{not} reproduce and cannot rule out: \citet{alexander2020} propose that
```
NEW:
```
A mechanism we do \emph{not} reproduce and cannot rule out comes from \citet{alexander2020}, who propose that
```

## W7-14
OLD:
```
This is an honest negative on the rate-leads-position prediction, as pre-registered.
```
NEW:
```
This is a negative result on the rate-leads-position prediction, as pre-registered.
```

## W7-15
OLD:
```
The first is a prediction we would stake the account on, and it is sharper than it looks
```
NEW:
```
The first is the account's central prediction, and it is sharper than it looks
```

## W7-16
OLD:
```
Two assumptions do work here and we would rather name them: that the hippocampus
```
NEW:
```
Two assumptions do work here: that the hippocampus
```

## W7-17
OLD:
```
The fourth cell, two cues and lesioned, is the one genuinely open, and it is the one the account stands on; a null there would be a serious problem for us, and we say so.
```
NEW:
```
The fourth cell, two cues and lesioned, is the open one, and the account stands on it: a null there would count against the account.
```

## W7-18
OLD:
```
in these data; we report it as such.
```
NEW:
```
in these data.
```

## W3-a
OLD:
```
the fields repeated almost exactly across the rooms (repetition $0.997$)
```
NEW:
```
the fields repeated almost exactly across the rooms (repetition score $0.997$, the median correlation of a unit's firing map between the two rooms; Methods)
```

## W3-b
OLD:
```
Room decoding (\texttt{label\_rooms}) is restricted to room-interior timesteps for exactly this reason.
```
NEW:
```
Room decoding (\texttt{label\_rooms}) is restricted to room-interior timesteps for exactly this reason. A network's repetition score is the median, over its 100 most variable units, of the Pearson correlation between a unit's mean activity map in one room and in the other, computed over the matched room-interior cells visited at least five times in both rooms (\texttt{run\_compartments.py}).
```
