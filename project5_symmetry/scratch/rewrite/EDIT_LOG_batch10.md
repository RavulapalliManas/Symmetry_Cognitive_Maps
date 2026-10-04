# Edit log, batch 10 (2026-10-04 overnight)

## B10-01 [CLAIM]
OLD:
```
all results use one
architecture (hidden size $500$, horizon $k=5$), and hidden and arena size are not swept.
```
NEW:
```
the main results use one
architecture (hidden size $500$, horizon $k=5$), and hidden and arena size are not swept. A GRU and an
LSTM trained on the next view fold the same symmetries and separate partners under the full heading,
more weakly than the main networks under the flipped bit; a transformer that sees a fixed window of the
last $64$ steps separates no partners even under the full heading (Supplementary Information). Reaching
the limit the inputs set therefore depends on the learner.
```

## B10-02 [NEW]
OLD:
```
and place
fields do not anticipate future position (Table~\ref{tab:bio}).
```
NEW:
```
and place
fields do not anticipate future position (Table~\ref{tab:bio}). Two further departures were tested with
minimal additions to the model (Supplementary Information). Mice keep a code for the most recent entryway
of a compartment for seconds \citep{keinath2020}, whereas our networks keep one for about three steps.
Making $20\%$ of units slow (time constant $50$ steps) made the room code persist in translated rooms
(decoding from step $10$ on $0.567$ against $0.488$, higher in all $8$ paired networks) without breaking
the fold, at a cost in rotated rooms at entry. Disoriented mice in a symmetric chamber adopt one of the
symmetry-related orientations of their map \citep{keinath2017}, whereas our networks fold. A
head-direction ring reset by learned landmark associations did not commit to one orientation even
without a network attached (at best $0.40$ of episodes against a declared bar of $0.80$), so we trained
no network with it, and this departure remains unexplained.
```

## B10-03 [CLAIM]
OLD:
```
What this study adds is that the
geometry of the learned code is then set by the symmetry structure of the agent's interaction with the
world, the group action of the environment on the self-motion signal, rather than by the architecture.
```
NEW:
```
What this study adds is that the
geometry of the learned code is then bounded by the symmetry structure of the agent's interaction with
the world, the group action of the environment on the self-motion signal: no learner separates places
that this action leaves identical, and recurrent predictors separate the rest, whereas a transformer that
sees a fixed window of the past does not (Supplementary Information).
```

## B10-04 [NEW] references.bib

@article{keinath2020,
  author  = {Keinath, Alexandra T. and Nieto-Posadas, Andr{\'e}s and Robinson, Jennifer C. and Brandon, Mark P.},
  title   = {{DG}--{CA3} circuitry mediates hippocampal representations of latent information},
  journal = {Nature Communications},
  volume  = {11},
  pages   = {3026},
  year    = {2020},
  doi     = {10.1038/s41467-020-16825-1}
}
