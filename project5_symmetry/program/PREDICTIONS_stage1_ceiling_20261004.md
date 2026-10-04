# Declared before any computation: exact ceiling B (Definition 3), Stage 1
Written 2026-10-04, before the forward filter is implemented or run. Failures will be reported.

Implementation checks (a failure refutes the implementation, not the theory):
P0a. Open arenas, label = half-turn twin member, B at long times: C2 axis and const = 0.500 exactly; C4 axis and
     const for the half-turn label = 0.500; C4 const four-way label = 0.250; C4 axis four-way = 0.500.
P0b. For every arena x signal, B(t) >= the current-input limit of the fold paper (Table of the SI) at every t.
P0c. C1 full: B -> 1.000 (>= 0.999) within 20 steps on average.

Substantive predictions:
P1. Open arenas, flip and full in C2 and C4: B >= 0.99 after 20 steps (history resolves what one input cannot).
P2. Two-room maze, translation, label = room, room-interior steps after the first full corridor traversal:
    B >= 0.99 on at least 90% of such steps (exact dead reckoning through the corridor keeps the room).
    Consequence if true: the networks' 0.497 is over-folding (Omega ~ 1), not a forced fold.
P3. Two-room maze, translation, before the agent has seen any corridor/junction view: B = 0.5 (local twins).
P4. Two-room maze, rotation: B >= 0.99 within 5 steps of any room entry and stays there.
P5. If P2 fails (B well below 0.99), the translated-room result is a forced fold under this policy and the
    over-folding framing of Stage 2 for the corridor is wrong; report it as such.
