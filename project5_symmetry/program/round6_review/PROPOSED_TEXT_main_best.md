# Proposed manuscript edits (NOT applied; main_best.tex is held by another session)

Sources for every number: RESULTS_20261006.md and the data/ files it names. Apply only after the
user accepts. Add the bengio1994 BibTeX entry from PROVENANCE.md.

## Edit 1: replace the "Our reading..." sentence at the end of the controls paragraph (main_best.tex ~437-438)

Current:
> Our reading, which these controls support but do not prove, is that the prediction objective rewards the
> memory too rarely and too weakly: the room changes the next five views on only $0.8\%$ of the steps
> where it is known.

Proposed:
> Rarity alone does not explain it. The room changes the next five views on only $0.8\%$ of the steps where
> it is known, so we retrained the networks with a room report kept on a random $0.8\%$ of room steps
> ($6$ seeds per arm, same initial weights). These networks keep a median $0.668$ of what the ceiling allows
> at lags of twenty steps or more, against $0.009$ for prediction alone, and more in all six pairs. Reports on
> $4\%$ of steps keep $0.970$. What differs is the size of the reward. Per knowable step, remembering the room
> can lower the report loss at this rate by $338$ times as much as it can lower the prediction loss (Methods).
> Our reading, which these results support but do not prove, is that the prediction objective pays too little
> for the memory to outlast its decay.

## Edit 2: replace the paragraph "Which steps the networks keep the room on supports this reading..." (~440-445)

Current text ends: "Retention follows the time since the informative input, not its usefulness for prediction
(Supplementary Information)." The new door-distance analysis makes this sentence partly wrong.

Proposed:
> Where the networks keep the room shows both limits at work. A state can hold the room only where the room
> is expected to matter, because it has not yet seen the movements that will reveal it. In this maze, that is
> near a door. At lags of eleven to twenty-five steps, matched for the number of moves since the informative
> input, room decoding above a memoryless code is $0.210$ higher within two cells of a door than five or more
> cells away ($8$ of $8$ networks; $0.198$ in $8$ networks with independent initial weights). Untrained networks
> show $0.045$. The advantage appears between $8{,}000$ and $32{,}000$ training steps. Beyond twenty-five steps
> the room is lost everywhere, near the doors included (difference $0.020$ at lags above twenty). Prediction
> thus shapes where the memory is kept, but not for how long. This door analysis was not declared before it
> was run, and door proximity also changes the views (Supplementary Information).

## Edit 3: Discussion, one paragraph after the over-folding interpretation

> Over-folding resembles the difficulty of learning long-term dependencies by gradient descent
> \citep{bengio1994}. The retrained controls separate it from that difficulty: with the same architecture,
> lags and training, a room report at the predictive rate sustains the memory. The limit lies in what the
> predictive objective pays, not in whether the dependency can be learned.

## Edit 4: Limitations, add

> The door analysis was exploratory. It needs a declared test on new networks, and a predictor that gains
> nothing from the room (one-step prediction) to separate predictive value from door-specific dynamics.

## SI additions

- Payoff calculation (payoff_ratio.py): V = 2.18e-5 per knowable step (0.061 of L_ref); r = 0.7532;
  report payoff at p = 0.008 is 7.36e-3; ratio 337.5; p_eq = 2.37e-5. State that both are upper bounds
  on loss reduction and are not gradients.
- K2 re-cut table (RESULTS section 4.1) with the D1 failure stated as a failure (0.0195 against the
  declared 0.02 bar), D2 held, D3 null, and the validation numbers.
- The training-checkpoint table (section 4.2), including the retraction of the "near doors first"
  reading.
