"""The two-module system of docs/what_a_predictive_map_keeps.md, section 5.8: a predictive
hippocampal module (training/train.py's network and update) and a prefrontal actor-critic module
that reads a projection of the hippocampal state and writes a narrow channel into its input.

    hippocampus.py   train.py's network and update for one network, with `width` channel columns
    system.py        the prefrontal module, the closed loop (collect, replay) and the A2C loss
    tasks.py         the reward tasks: 2-armed bandit, cued T-maze (known-answer tests), room goal
    train.py         the runner: closed loop (regimes 'separate' and 'frozen'), open loop (train.py)
"""
