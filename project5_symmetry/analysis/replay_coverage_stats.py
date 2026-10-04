#!/usr/bin/env python3
"""Numbers for the replay section rewrite: does offline replay extent follow the fold or the heading bits?

Two sources, both from CSVs:
  1. Report/data/replay_k{0,1,3,5}.csv (run_replay.py, horizon networks, n = 6 per cell): offline coverage
     decoded in RAW position (off_cov) and in the fundamental domain (dom_cov), each over the coverage of a
     wake path of equal length (wake_cov). Raw decoding of a folded code is biased: a ridge fit of x on an
     R^2-invariant code estimates (x + R^2 x) / 2, the arena centre, so raw coverage shrinks with the fold.
  2. checks/L2L3/networks/l2_s2_*_seed*.csv (l2l3_replay_theta.py, replicate networks k = 5, n = 10 per
     encoding, heading input passed through the network's own encoding): within-copy coverage offline over
     held-out waking (wc_cov off / wake_dec) and offline copy confidence (copy_conf, max 0.5).
  3. replay_ridge_replicate.csv (replay_ridge_replicate.py): the run_replay.py ridge decoders on the same
     replicate networks, with decoded held-out waking coverage as the reference.
The matched pair is parity vs axis (one bit each): exact two-sided Mann-Whitney per network.
Section 2 also gives the waking baseline of domain confidence and of the domain-switch rate, and the count of
networks below the declared 0.25 guard for a rollout that does not move (PREDICTIONS_20261003T180111Z.txt).
Peak memory: a few KB.
usage: replay_coverage_stats.py --data Report/data --l2 <L2L3/networks dir> [--ridge <csv>] [--export <csv>]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from scipy import stats

HD = ["full", "parity", "axis", "const"]


def mw(a, b):
    return stats.mannwhitneyu(a, b, alternative="two-sided", method="exact").pvalue


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--l2", required=True)
    ap.add_argument("--ridge", default=None)
    ap.add_argument("--export", default=None)
    a = ap.parse_args()

    print("## run_replay.py coverage / wake coverage, per network then averaged (n per cell)")
    for k in (0, 1, 3, 5):
        d = pd.read_csv(Path(a.data) / f"replay_k{k}.csv")
        d["raw"] = d.off_cov / d.wake_cov
        d["dom"] = d.dom_cov / d.wake_cov
        cells = " | ".join(f"{h} raw {d[d.hd_mode == h].raw.mean():.2f} dom {d[d.hd_mode == h].dom.mean():.2f}"
                           f" (n={int((d.hd_mode == h).sum())})" for h in HD)
        p_raw = mw(d[d.hd_mode == "parity"].raw, d[d.hd_mode == "axis"].raw)
        p_dom = mw(d[d.hd_mode == "parity"].dom, d[d.hd_mode == "axis"].dom)
        print(f"  k={k}: {cells}\n        parity vs axis: raw p={p_raw:.3g} | domain p={p_dom:.3g}")

    rows = pd.concat([pd.read_csv(p) for p in sorted(Path(a.l2).glob("l2_s2_*_seed*.csv"))], ignore_index=True)
    rows = rows[rows.variant == "hd"]
    off = rows[rows.source == "off"].set_index(["enc", "seed"])
    wk = rows[rows.source == "wake_dec"].set_index(["enc", "seed"])
    r = (off.wc_cov / wk.wc_cov).rename("cov_ratio").reset_index()
    c = off.copy_conf.rename("copy_conf").reset_index()
    print("\n## L2 (replicate, k = 5): within-copy coverage offline / held-out waking; offline copy confidence")
    for h in HD:
        x, y = r[r.enc == h].cov_ratio, c[c.enc == h].copy_conf
        print(f"  {h}: cov_ratio {x.mean():.3f} [{x.min():.3f}, {x.max():.3f}] | copy_conf {y.mean():.3f} "
              f"[{y.min():.3f}, {y.max():.3f}] n={len(x)}")
    print(f"  parity vs axis: cov_ratio p={mw(r[r.enc == 'parity'].cov_ratio, r[r.enc == 'axis'].cov_ratio):.3g}"
          f" | copy_conf p={mw(c[c.enc == 'parity'].copy_conf, c[c.enc == 'axis'].copy_conf):.3g}")
    print(f"  full vs parity: cov_ratio p={mw(r[r.enc == 'full'].cov_ratio, r[r.enc == 'parity'].cov_ratio):.3g}")

    print("\n## L2: waking baseline (held-out waking paths, decoded) against offline; guard: cov_ratio < 0.25")
    for h in HD:
        o, w = off.loc[h], wk.loc[h]
        ratio = (o.wc_cov / w.wc_cov)
        d = (o.copy_conf - w.copy_conf)
        pw = stats.wilcoxon(o.copy_conf, w.copy_conf).pvalue
        print(f"  {h}: confidence offline {o.copy_conf.mean():.3f} waking {w.copy_conf.mean():.3f} "
              f"(offline - waking {d.mean():+.3f}, {int((d > 0).sum())}/{len(d)} positive, Wilcoxon p={pw:.3g}) | "
              f"switch per step offline {o.switch.mean():.3f} waking {w.switch.mean():.3f} | "
              f"below 0.25 guard: {int((ratio < 0.25).sum())}/{len(ratio)} | "
              f"P1 folded<=0.10: {int((o.copy_conf <= 0.10).sum())}/{len(o)}; lifted>=0.30: "
              f"{int((o.copy_conf >= 0.30).sum())}/{len(o)} | P3 switch<=0.05: {int((o.switch <= 0.05).sum())}/{len(o)}")
    if a.export:
        keep = rows[rows.source.isin(["off", "wake_dec"])][["arena", "enc", "seed", "source", "wc_cov", "copy_conf",
                                                           "switch", "wc_stuck"]]
        keep.to_csv(a.export, index=False)
        print(f"  exported {len(keep)} rows to {a.export}")

    if a.ridge:
        g = pd.read_csv(a.ridge)
        g["ratio_dom"] = g.off_own_dom / g.wake_dec_dom
        g["ratio_raw"] = g.off_own_raw / g.wake_dec_raw
        print("\n## ridge decoders on the replicate networks (k = 5): offline / decoded held-out waking coverage")
        for h in HD:
            x = g[g.enc == h]
            print(f"  {h}: domain {x.ratio_dom.mean():.3f} [{x.ratio_dom.min():.3f}, {x.ratio_dom.max():.3f}] | "
                  f"raw {x.ratio_raw.mean():.3f} | held-out R2 raw {x.r2_raw_heldout.mean():.3f} domain "
                  f"{x.r2_dom_heldout.mean():.3f} | offline domain cells {x.off_own_dom.mean():.1f} | decoded waking "
                  f"domain cells {x.wake_dec_dom.mean():.1f} | true waking domain cells {x.wake_true_dom.mean():.1f} "
                  f"n={len(x)} k={sorted(x.k.unique())}")
        print(f"  parity vs axis, domain ratio: p={mw(g[g.enc == 'parity'].ratio_dom, g[g.enc == 'axis'].ratio_dom):.3g}")
        print(f"  full vs parity, domain ratio: p={mw(g[g.enc == 'full'].ratio_dom, g[g.enc == 'parity'].ratio_dom):.3g}")


if __name__ == "__main__":
    main()
