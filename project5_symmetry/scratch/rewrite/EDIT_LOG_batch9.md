# Edit log, batch 9 (2026-10-04 overnight)

SI section on two-room training dynamics; one Results pointer.

## B9-01 [NEW] supplementary.tex
OLD:
```
\clearpage
\section{Slow units and the persistence of the room code}
```
NEW:
```
\clearpage
\section{Training: rotated rooms are pulled together before they separate}
\label{si:dynamics}

We followed the two-room networks through training, at ten checkpoints from step $0$ to step $80{,}000$
($n = 8$ networks per arrangement; \texttt{analysis/training\_dynamics.py},
\texttt{checks/dynamics/all\_checkpoints.csv}). Three readouts were taken at each checkpoint: the
fraction of population variance that differs between a cell in one room and its partner in the other,
estimated from two independent halves of the paths so that noise does not inflate it; the repetition
score of the main text; and room decoding with whole paths held out. These are trajectories of model
training, not of an animal's development (Table~\ref{tabS:dyn}).

\begin{table}[h!]
\centering
\small
\caption{Two-room networks during training (mean of $n = 8$). Variance differing between rooms: fraction
of population variance that differs between partner cells. Room decoding: whole paths held out, chance
$0.5$. Loss: mean training loss over the preceding $1{,}000$ steps.}
\label{tabS:dyn}
\begin{tabular}{rcccccc}
\toprule
 & \multicolumn{3}{c}{rotation} & \multicolumn{3}{c}{translation} \\
step & variance differing & repetition & room decoding & variance differing & repetition & room decoding \\
\midrule
0      & 0.106 & 0.746 & 0.643 & 0.003 & 0.929 & 0.498 \\
250    & 0.011 & 0.975 & 0.717 & 0.001 & 0.991 & 0.497 \\
1000   & 0.015 & 0.971 & 0.779 & 0.000 & 0.994 & 0.499 \\
2000   & 0.141 & 0.810 & 0.903 & 0.000 & 0.996 & 0.496 \\
4000   & 0.336 & 0.414 & 0.977 & 0.000 & 0.997 & 0.498 \\
8000   & 0.398 & 0.139 & 0.993 & 0.000 & 0.997 & 0.495 \\
80000  & 0.435 & $-0.102$ & 0.996 & 0.000 & 0.998 & 0.500 \\
\bottomrule
\end{tabular}
\end{table}

Translated rooms share one code throughout. The variance that differs between them is at most $0.003$ at
every checkpoint and $0.000$ from step $500$ on, repetition rises from $0.929$ to $0.998$, and room
decoding stays at chance ($0.495$--$0.500$). Rotated rooms take two stages. In the first $250$ steps the
variance that differs between them falls from $0.106$ to $0.011$ and repetition rises from $0.746$ to
$0.975$, while the training loss falls from $0.149$ to $0.060$: the code first moves toward the fold.
From step $1{,}000$ on the rooms separate, and by step $8{,}000$ the differing variance is $0.398$ and
repetition $0.139$. Room decoding rises at every checkpoint ($0.643$, $0.717$, $0.779$ and $0.993$ at
steps $0$, $250$, $1{,}000$ and $8{,}000$), so the early pull toward a shared code moves most of the
variance, not the information that separates the rooms. We read the first stage as the network learning
what the two rooms share, the views and their layout, before it learns how they differ; this reading is
not tested here.

\clearpage
\section{Slow units and the persistence of the room code}
```

## B9-02 [NEW] main_best.tex
OLD:
```
apart under rotation (Supplementary Information, Fig.~S12).
```
NEW:
```
apart under rotation (Supplementary Information, Fig.~S12). During training, rotated rooms are first
pulled toward a shared code and only later separated (Supplementary Information).
```
