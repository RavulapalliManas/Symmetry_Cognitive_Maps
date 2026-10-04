# Edit log, batch 18 (2026-10-04 overnight): pass-through test. See docstring.

## D1
OLD:
```
Part of this signal follows the cue present at test time, so we cannot say how much of it the
networks learned and how much the cue writes directly into the hidden state. The model shows Spiers'
combination of repetition with a slight rate-based discrimination only in this weak form,
```
NEW:
```
Almost all of this signal is the cue reaching the hidden state, not something the networks learned:
networks trained with no cue and tested with the cue at $2/255$ decode the room as well as networks
trained on it ($0.537$ against $0.538$, $n = 12$ and $6$; Mann--Whitney $p = 0.44$), and at $0.504$
without it. The model shows Spiers' combination of repetition with a slight rate-based discrimination
only in this weak, input-driven form,
```

## D2
OLD:
```
a weak cue
adds a room signal of the rate-based kind.
```
NEW:
```
a weak cue
adds a room signal of the rate-based kind, carried by the cue itself rather than learned.
```

## T1
OLD:
```
& partly, in a weak form \\[4pt]
```
NEW:
```
& partly, input-driven \\[4pt]
```

## I1
OLD:
```
only weakly, and only when a cue
distinguishes the rooms.
```
NEW:
```
only weakly, only when a cue
distinguishes the rooms, and as a direct effect of the cue rather than a learned code.
```

## M1
OLD:
```
(\texttt{analysis/score\_j6.py}; \texttt{cue\_sweep\_replicate.csv}).
```
NEW:
```
(\texttt{analysis/score\_j6.py}; \texttt{cue\_sweep\_replicate.csv}). To separate learned from
input-driven room information, networks trained with no cue were evaluated with the cue at $2/255$
(\texttt{analysis/l6\_diagnostics.py}; \texttt{cue\_passthrough.csv}).
```
