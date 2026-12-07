"""Run the frozen fresh-lineage transparent-doorway continuation."""
import argparse
from pathlib import Path

from wall_train import audit_renderer, exact_inputs, render, torch, train

SEEDS = tuple(range(1101, 1113))


def run(out, seeds):
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    views, env = exact_inputs("s1")
    audit_renderer(views, env, None)
    render("doorway")
    for seed in seeds:
        train(out, views, "doorway", "open", seed, parent=True)
        for arm in ("open", "transparent"):
            train(out, views, "doorway", arm, seed)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--seeds", nargs="+", type=int, choices=SEEDS, default=SEEDS)
    a = p.parse_args()
    run(a.out, a.seeds)
