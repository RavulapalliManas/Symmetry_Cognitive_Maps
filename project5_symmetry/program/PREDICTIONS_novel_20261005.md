# Declared before analysis, 2026-10-05. Saved networks and exact enumeration only; no training.

Causal-state machine homomorphism (two-room maze and half-turn arena):
H1. The exact k-step causal-state machine (k = 5, rollout conditioning: histories equivalent if they give the same
    distribution of the next 5 views for every future movement input sequence) has M_k states. Clustering network
    states (j3_comp final; j1_main s2 full and axis) into M_k clusters, the adjusted Rand index with the true
    causal-state labels is >= 0.8, higher than with the full identifiable-state labels (Definition 2) in translation.
H2. Transition homomorphism: for a network state in cluster c and input x, the next state's cluster equals the
    machine's successor of c under x on >= 0.9 of steps.
H3. In the half-turn arena under axis, the machine and the network both have the folded number of states
    (half of the unfolded machine's count, to within the boundary effects listed).

Teleportation (Jezek et al. 2011 in silico):
J1. Rotated rooms: after teleporting from room A to the matched spot in room B (same within-room position and the
    same heading in the room's own frame), the room readout switches to B within 1 step on >= 0.9 of teleports.
J2. Translated rooms: the readout does not switch on post-junction steps (stays at the pre-teleport room or at the
    floor) for >= 5 steps; it switches only when the agent next sees the junction.
J3. Rotated rooms: during the switch, a mixed state (readout between rooms, 0.2 < p(B) < 0.8) occurs on < 10% of
    steps (no prolonged flicker), because the heading signal changes discretely.
