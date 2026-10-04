# Edit log, batch 17 (2026-10-04 overnight): four-room replicate. See docstring.

## R1
OLD:
```
Both exceed chance ($p = 0.008$ for both,
Wilcoxon, $n = 8$), and both decoders let one path supply training and test states. In the two-room maze
that excess disappears when whole paths are held out; we did not repeat that test in the four-room
maze.
```
NEW:
```
Both exceed chance ($p = 0.008$ for both,
Wilcoxon, $n = 8$), but neither excess is room information. A replicate set of four-room networks
($n = 8$) reproduces both values ($0.260$ and $0.264$), and a code with no memory and no room
information, analysed on the same states, reads $0.247$ and $0.261$, so the nearest-neighbour value is a
property of that decoder. With whole paths held out, the room decodes at $0.238$, between that code
($0.228$) and a code that carries only the identity of each path ($0.244$); holding out paths moves this
analysis below chance even without room information (Methods). As in the two-room maze, the rooms share
one map apart from the first steps after entry, where the room decodes above the code with no memory in
every network ($0.273$ against $0.236$).
```

## M1
OLD:
```
decoders of the main text, which let one path supply training and test states.
```
NEW:
```
decoders of the main text, which let one path supply training and test states. A replicate of the
four-room maze ($8$ networks trained as in the main text on a new draw of trajectories;
\texttt{analysis/room\_decoding\_block4.py}, \texttt{four\_room\_replicate.csv}) was decoded the same way.
The declared test, held-out-path decoding within $0.25 \pm 0.01$, was inconclusive ($0.238$, every network
below $0.25$): over $32$ samples of paths, a code with no room information reads $0.235 \pm 0.015$ under
this analysis (\texttt{four\_room\_null\_calibration.csv}). We therefore compare the networks, post hoc,
with codes that carry no room information, analysed on the same states and folds
(\texttt{four\_room\_vs\_null.csv}).
```
