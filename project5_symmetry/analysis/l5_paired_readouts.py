"""Recount L5 slow-minus-control room readouts at initialization and after training."""
import csv
from itertools import product
from pathlib import Path
from statistics import mean


def main():
    source = Path(__file__).resolve().parents[1] / "Report/data/slow_units_room.csv"
    with source.open() as handle:
        rows = list(csv.DictReader(handle))
    paired = {
        (row["mode"], row["step"], row["arm"], int(row["seed"])): row
        for row in rows if row["arm"] != "j3_comp"
    }
    conditions = [("translation", "0"), ("translation", "final"), ("rotation", "final")]
    seeds = range(8)
    arms = ["control", "slow"]
    expected = {(m, t, a, s) for (m, t), a, s in product(conditions, arms, seeds)}
    assert set(paired) == expected
    assert len(paired) == sum(row["arm"] != "j3_comp" for row in rows)

    for metric in ("gen", "block_logit", "bal_dwell_0_2", "bal_dwell_10_99", "repetition"):
        print(metric)
        contrasts = {}
        for mode, step in conditions:
            control, slow = [[float(paired[mode, step, arm, seed][metric]) for seed in seeds]
                             for arm in arms]
            delta = [s - c for c, s in zip(control, slow)]
            print(mode, step, f"control {mean(control):.5f}, slow {mean(slow):.5f}, "
                  f"slow minus control {mean(delta):+.5f}, positive {sum(d > 0 for d in delta)}/8")
            contrasts[mode, step] = delta
        interaction = [f - i for f, i in zip(contrasts["translation", "final"],
                                               contrasts["translation", "0"])]
        print("translation paired change in contrast", [round(v, 4) for v in interaction],
              f"mean {mean(interaction):+.5f}")


if __name__ == "__main__":
    main()
