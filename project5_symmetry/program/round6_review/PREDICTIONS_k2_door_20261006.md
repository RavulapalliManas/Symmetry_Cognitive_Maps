# Declared before analysis, 2026-10-06 (written before any door-distance x lag result was computed in this session)

Data: ~/symm/results/bisim/bisim_predictions.npz (8 j3_comp translation networks, 60,000 junction-seen room states,
path-held-out logistic decoder labels per state), then the enlarged rerun (same pipeline, more states and networks).

Why a new cut. The K2 test compared realized d5 = 1 and d5 = 0. Realized d5 depends on the movement inputs AFTER
step t, which the hidden state at t has not seen. A network that keeps "what prediction needs" can only keep the room
where the room is EXPECTED to matter, i.e. near a door (door distance small), averaged over its future movements.
So door distance at matched lag is the test of the predictive-need account; realized d5 at matched door distance
and lag is a negative control.

Measure. Per state: excess = 1[network label correct] - 1[memoryless-code label correct] (same folds, same states).
Per network: mean excess in each (lag bin, door-distance group) cell; near = door distance <= 2, far = >= 5.

D1 (predictive need). At lags > 20, mean excess near > far in >= 7 of 8 networks, and the across-network mean
    difference near - far >= 0.05. Against: <= 5 of 8 networks, or mean difference < 0.02. Between: partial.
D2 (recency). Excess falls with lag within both near and far (lag 6-10 > 11-20 > >20) in >= 7 of 8 networks.
D3 (negative control, must be null). At lags > 20 and door distance <= 2, excess(d5 = 1) - excess(d5 = 0) has an
    across-network mean within +-0.05 and no consistent sign (<= 6 of 8 one sign). A consistent difference would mean
    the state at t carries information about later movements, and the K2 contrast would need re-reading.
Expected from the round-1 K2 bins (prior, not a result): D1 fails, D2 holds, D3 null.
2026-10-06T14:15:38Z
