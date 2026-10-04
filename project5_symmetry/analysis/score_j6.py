#!/usr/bin/env python3
"""Score the j6 weak-break sweep against the predictions declared 2026-10-03T13:29:04Z
(results/checks/j6_PREDICTIONS.txt), before any j6 checkpoint existed.

Inputs (read only), one row per network x test-time lesion:
  <j6>/room/<group>_<dname>_<seed>_p<lesion>.csv   analysis/room_decoding_block.py
  <j6>/c2/<group>_<dname>_<seed>_p<lesion>.csv     analysis/c2_td_discrimination.py
  group weakbreak = translation (parallel), weakbreak_rot = rotation (radial); lesion 0.0 = HD intact,
  1.0 = test-time 'silence' HD lesion on every step.

CORRECTION APPLIED AFTER THE PREDICTIONS WERE WRITTEN. Training read observations as uint8
(training/dataset.py line 80: round(obs * 255)), so the room-B tint the networks trained on is a
multiple of 1/255. tint = round(d * 0.05 / sqrt(147), 6) (experiments/run_multi.WEAKBREAK_TINTS), so
the effective training d' = round(255 * tint) / 255 * sqrt(147) / 0.05:
  d0p00, d0p43 -> 0 (no cue);  d0p86, d1p29 -> 0.951;  d1p71, d2p14 -> 1.90;  d2p57, d3p00 -> 2.85.
This assumes room-B base pixels are k/255 and none saturate (results/checks/L6/tint_quant_check.csv:
frac_saturated 0). Evaluation used float data with the unrounded tint. Primary scoring pools the two
nominal levels of each pair (n = 12 networks per level, arm and lesion); the nominal table is kept.

Thresholds the predictions did not state, fixed here at scoring time (2026-10-04):
  at chance   |mean - 0.5| <= 0.05          ceiling     mean >= 0.95
  rising      Spearman rho > 0, p < 0.05    repetition high   mean >= 0.9
  falls toward   lesion drop at d' 0 significant (paired Wilcoxon p < 0.05) AND it closes >= 50% of
                 the intact rotation - translation gap AND rotation-with-lesion rises with d'.
Tests: trends = Spearman rho across networks (two-sided p); differences = paired Wilcoxon signed-rank
(two-sided), pairs keyed by (nominal level, seed); lesion pairs are the same network.

Outputs (only under --out-dir): networks.csv, table_effective.csv, table_nominal.csv (long: mean, min,
max, n), table_effective_wide.csv, table_nominal_wide.csv ("mean [min, max]"), tests.csv,
verdicts.csv, weight_pair_check.csv (are the two nominal levels of a pair distinct networks?).

Peak memory: 384 one-row CSVs (< 1 MB) plus two checkpoints at a time in the weight check (< 50 MB).
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, wilcoxon

GROUPS = {"weakbreak": "translation", "weakbreak_rot": "rotation"}
NAMES = ("d0p00", "d0p43", "d0p86", "d1p29", "d1p71", "d2p14", "d2p57", "d3p00")
SIGMA, N_PIX = 0.05, 147
CALLER_MAP = {"d0p00": 0.0, "d0p43": 0.0, "d0p86": 0.951, "d1p29": 0.951,
              "d1p71": 1.90, "d2p14": 1.90, "d2p57": 2.85, "d3p00": 2.85}
FNAME = re.compile(r"^(weakbreak(?:_rot)?)_(d\dp\d\d)_seed_(\d+)_p([01]\.0)\.csv$")
ROOM = ["path_logit", "block_logit", "repetition", "path_logit_dwell_0_2", "path_logit_dwell_3_9",
        "path_logit_dwell_10_99"]
C2 = ["auc_cross_final", "leak_final", "auc_within_final", "auc_cross_dwell_0_2", "auc_cross_dwell_3_9",
      "auc_cross_dwell_10_99"]
METRICS = ROOM + C2
PRIMARY = ("path_logit", "auc_cross_final")
CHANCE_TOL, CEIL, REP_HIGH, ALPHA, GAP = 0.05, 0.95, 0.9, 0.05, 0.5


def effective(d):
    tint = round(d * SIGMA / np.sqrt(N_PIX), 6)
    return round(round(255 * tint) / 255 * np.sqrt(N_PIX) / SIGMA, 4)


def load(j6):
    rows = []
    for kind in ("room", "c2"):
        files = sorted(f for f in (j6 / kind).glob("*.csv") if FNAME.match(f.name))
        assert len(files) == 192, (kind, len(files))
        for f in files:
            g, dn, s, les = FNAME.match(f.name).groups()
            df = pd.read_csv(f)
            assert len(df) == 1, f
            r = df.iloc[0]
            assert r["mode"] == GROUPS[g] and int(r["seed"]) == int(s), f
            assert f"/{g}/{dn}/seed_{s}/" in r["checkpoint"], f
            if kind == "room":
                assert float(r["lesion_p"]) == float(les), f
                assert abs(round(float(r["d_prime"]), 2) - int(dn[1]) - int(dn[3:]) / 100) < 1e-9, f
            keep = {"group": g, "dname": dn, "seed": int(s), "lesion": int(float(les)), "kind": kind}
            cols = ROOM + ["d_prime", "n_states_rooms", "n_dwell_0_2", "n_dwell_3_9", "n_dwell_10_99"] \
                if kind == "room" else C2 + ["n_goalA", "n_partnerB", "n_dwell_0_2", "n_dwell_3_9", "n_dwell_10_99"]
            for c in cols:
                keep[c if c in METRICS or c == "d_prime" else f"{kind}_{c}"] = r[c]
            rows.append(keep)
    raw = pd.DataFrame(rows)
    key = ["group", "dname", "seed", "lesion"]
    net = raw[raw.kind == "room"].drop(columns="kind").dropna(axis=1, how="all").merge(
        raw[raw.kind == "c2"].drop(columns="kind").dropna(axis=1, how="all"), on=key, validate="1:1")
    assert len(net) == 192
    net["arm"] = net.group.map(GROUPS)
    net["d_nominal"] = net.d_prime.astype(float).round(4)
    net["d_eff"] = net.d_nominal.map(effective)
    for dn, v in CALLER_MAP.items():   # the derived mapping must equal the one stated by the caller
        got = net.loc[net.dname == dn, "d_eff"].unique()
        assert len(got) == 1 and abs(got[0] - v) < 0.01, (dn, got)
    return net[["arm", "group", "dname", "d_nominal", "d_eff", "seed", "lesion"]
               + [c for c in net.columns if c not in ("arm", "group", "dname", "d_nominal", "d_eff",
                                                       "seed", "lesion", "d_prime")]]


def tables(net, level):
    long = []
    for (arm, les, lv), g in net.groupby(["arm", "lesion", level]):
        for m in METRICS:
            x = g[m].astype(float).dropna()
            long.append({"arm": arm, "lesion": les, level: lv, "metric": m, "n": len(x),
                         "mean": round(x.mean(), 4), "min": round(x.min(), 4), "max": round(x.max(), 4)})
    long = pd.DataFrame(long)
    long["cell"] = long.apply(lambda r: f"{r['mean']:.3f} [{r['min']:.3f}, {r['max']:.3f}]", axis=1)
    wide = long.pivot_table(index=["arm", "lesion", level], columns="metric", values="cell", aggfunc="first")
    wide = wide[METRICS]
    wide.insert(0, "n", long.groupby(["arm", "lesion", level]).n.max())
    return long.drop(columns="cell"), wide.reset_index()


def sp(x, y):
    r = spearmanr(x, y)
    return float(r.statistic), float(r.pvalue)


def wx(x, y=None):
    d = np.asarray(x, float) - (0 if y is None else np.asarray(y, float))
    if np.allclose(d, 0):
        return float("nan"), 1.0
    r = wilcoxon(d)
    return float(r.statistic), float(r.pvalue)


def cell(net, arm, les):
    return net[(net.arm == arm) & (net.lesion == les)].set_index(["dname", "seed"]).sort_index()


def score(net):
    T, V = [], []
    levels = sorted(net.d_eff.unique())
    d0 = levels[0]

    def add(pred, comp, metric, test, n, stat, p, value, desc, ok=None, level="", axis="effective"):
        T.append({"prediction": pred, "component": comp, "metric": metric, "axis": axis, "level": level,
                  "test": test, "n": n, "stat": None if stat is None else round(stat, 4),
                  "p": None if p is None else float(f"{p:.4g}"), "value": round(value, 4), "value_desc": desc,
                  "pass": ok})

    def verdict(pred, metric, parts, rule):
        V.append({"prediction": pred, "metric": metric, "verdict": rule(parts),
                  "components": "; ".join(f"{k}={'pass' if v else 'FAIL'}" for k, v in parts.items())})

    all_or_none = lambda p: "held" if all(p.values()) else ("failed" if not any(p.values()) else "partly")

    # P1 translation, HD intact
    tr0 = cell(net, "translation", 0)
    for m in PRIMARY:
        x0 = tr0[tr0.d_eff == d0][m]
        st, p = wx(x0 - 0.5)
        c_chance = abs(x0.mean() - 0.5) <= CHANCE_TOL
        add("P1", "at chance at d'0", m, "one-sample Wilcoxon vs 0.5", len(x0), st, p, x0.mean(), "mean at d'0",
            c_chance, d0)
        rho, p = sp(tr0.d_eff, tr0[m])
        c_rise = rho > 0 and p < ALPHA
        add("P1", "rises with d'", m, "Spearman", len(tr0), rho, p, rho, "rho", c_rise)
        rho_n, p_n = sp(tr0.d_nominal, tr0[m])
        add("P1", "rises with d' (as declared, nominal axis)", m, "Spearman", len(tr0), rho_n, p_n, rho_n, "rho",
            rho_n > 0 and p_n < ALPHA, axis="nominal")
        verdict("P1", m, {"chance at d'0": c_chance, "rises": c_rise}, all_or_none)
    r0 = tr0[tr0.d_eff == d0].repetition
    c_rep = r0.mean() >= REP_HIGH
    add("P1", "repetition high at low d'", "repetition", "mean >= 0.9", len(r0), None, None, r0.mean(),
        "mean at d'0", c_rep, d0)
    rho, p = sp(tr0.d_eff, tr0.repetition)
    add("P1", "repetition vs d' (info)", "repetition", "Spearman", len(tr0), rho, p, rho, "rho")
    verdict("P1", "repetition", {"repetition high at d'0": c_rep}, all_or_none)

    # P2 rotation, HD intact: ceiling at every level
    ro0, ro1 = cell(net, "rotation", 0), cell(net, "rotation", 1)
    tr1 = cell(net, "translation", 1)
    for m in PRIMARY:
        parts = {}
        for lv in levels:
            x = ro0[ro0.d_eff == lv][m]
            parts[f"ceiling at d'{lv:g}"] = x.mean() >= CEIL
            add("P2", "ceiling", m, "mean >= 0.95", len(x), None, None, x.mean(), f"mean (min {x.min():.4f})",
                x.mean() >= CEIL, lv)
        rho, p = sp(ro0.d_eff, ro0[m])
        add("P2", "flat across d' (info)", m, "Spearman", len(ro0), rho, p, rho, "rho")
        verdict("P2", m, parts, all_or_none)

    # P3 rotation with lesion falls toward translation; P4 the lesion effect shrinks with d'
    for m in PRIMARY:
        eff_rot = (ro0[m] - ro1[m]).rename("eff")
        eff_tr = (tr0[m] - tr1[m]).rename("eff")
        lv_of = ro0.d_eff
        p3 = {}
        for lv in levels:
            ix = lv_of.index[lv_of == lv]
            a, b, t0, t1 = ro0.loc[ix, m], ro1.loc[ix, m], tr0.loc[ix, m], tr1.loc[ix, m]
            st, p = wx(a, b)
            drop_ok = (a - b).mean() > 0 and p < ALPHA
            add("P3", "lesion lowers rotation (intact - lesion)", m, "paired Wilcoxon, same network", len(ix),
                st, p, (a - b).mean(), "mean drop", drop_ok, lv)
            st, p = wx(b, t0)
            add("P3", "rotation+lesion vs translation intact", m, "paired Wilcoxon by (level, seed)", len(ix),
                st, p, (b - t0).mean(), "mean difference", None, lv)
            st, p = wx(b, t1)
            add("P3", "rotation+lesion vs translation+lesion", m, "paired Wilcoxon by (level, seed)", len(ix),
                st, p, (b - t1).mean(), "mean difference", None, lv)
            gap = (a.mean() - t0.mean())
            closed = (a.mean() - b.mean()) / gap if abs(gap) > 1e-12 else float("nan")
            add("P3", "fraction of intact rot-trans gap closed by lesion", m, "ratio of means", len(ix), None, None,
                closed, "(rot0 - rot1) / (rot0 - trans0)", closed >= GAP, lv)
            st, p = wx(eff_rot.loc[ix], eff_tr.loc[ix])
            add("P4", "interaction: lesion effect rotation vs translation", m, "paired Wilcoxon by (level, seed)",
                len(ix), st, p, (eff_rot.loc[ix] - eff_tr.loc[ix]).mean(), "mean(effect_rot - effect_trans)",
                None, lv)
            add("P4", "lesion effect in rotation (info)", m, "mean", len(ix), None, None, eff_rot.loc[ix].mean(),
                "mean(intact - lesion)", None, lv)
            if lv == d0:
                p3["lesion drop at d'0"] = drop_ok
                p3["closes >= 50% of gap at d'0"] = closed >= GAP
        rho, p = sp(ro1.d_eff, ro1[m])
        p3["rotation+lesion rises with d'"] = rho > 0 and p < ALPHA
        add("P3", "rotation+lesion rises with d'", m, "Spearman", len(ro1), rho, p, rho, "rho", rho > 0 and p < ALPHA)
        verdict("P3", m, p3, lambda q: "failed" if not q["lesion drop at d'0"] else all_or_none(q))

        rho, p = sp(lv_of, eff_rot)
        means = eff_rot.groupby(lv_of).mean()
        p4 = {"effect falls with d' (rho < 0)": rho < 0 and p < ALPHA, "largest at d'0": means.idxmax() == d0}
        add("P4", "lesion effect in rotation falls with d'", m, "Spearman", len(eff_rot), rho, p, rho, "rho",
            p4["effect falls with d' (rho < 0)"])
        rho, p = sp(lv_of, eff_rot - eff_tr)
        add("P4", "interaction contrast vs d' (info)", m, "Spearman", len(eff_rot), rho, p, rho, "rho")
        verdict("P4", m, p4, all_or_none)

    # Within-pair check: same effective training cue, different float tint at evaluation (n = 6 per side)
    for arm in ("translation", "rotation"):
        for les in (0, 1):
            c = cell(net, arm, les).reset_index()
            for lo, hi in zip(NAMES[0::2], NAMES[1::2]):
                a = c[c.dname == lo].set_index("seed").sort_index()
                b = c[c.dname == hi].set_index("seed").sort_index()
                for m in PRIMARY:
                    st, p = wx(b[m], a[m])
                    add("pair-check", f"{arm} lesion {les}: {hi} - {lo}", m, "paired Wilcoxon by seed", len(a), st, p,
                        (b[m] - a[m]).mean(), "mean difference", None, a.d_eff.iloc[0])
    return pd.DataFrame(T), pd.DataFrame(V)


def weight_check(runs):
    """Max |w1 - w2| between the two nominal levels of a pair (same seed), and across pairs as a reference."""
    import torch
    out = []
    for g in GROUPS:
        for s in range(20, 26):
            for a, b in list(zip(NAMES[0::2], NAMES[1::2])) + [("d0p00", "d0p86")]:
                m1 = torch.load(runs / g / a / f"seed_{s}" / "ckpt_final.pt", map_location="cpu",
                                weights_only=False)["model"]
                m2 = torch.load(runs / g / b / f"seed_{s}" / "ckpt_final.pt", map_location="cpu",
                                weights_only=False)["model"]
                d = max(float((m1[k].float() - m2[k].float()).abs().max()) for k in m1 if torch.is_tensor(m1[k]))
                out.append({"group": g, "seed": s, "a": a, "b": b,
                            "same_effective_level": CALLER_MAP[a] == CALLER_MAP[b], "max_abs_weight_diff": round(d, 4)})
                del m1, m2
    return pd.DataFrame(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--j6", default=str(Path.home() / "symm/results/checks/j6"))
    ap.add_argument("--runs", default=str(Path.home() / "symm/runs_l40s/j6_weakbreak"))
    ap.add_argument("--out-dir", default=str(Path.home() / "symm/results/checks/j6/scored"))
    a = ap.parse_args()
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 250, "display.max_columns", 30, "display.max_rows", 400)

    net = load(Path(a.j6))
    net.to_csv(out / "networks.csv", index=False)
    for level, name in (("d_eff", "effective"), ("d_nominal", "nominal")):
        long, wide = tables(net, level)
        full = 12 if level == "d_eff" else 6
        assert set(long[long.metric.isin(PRIMARY)].n) == {full}, set(long.n)
        short = long[long.n < full]
        if len(short):
            print(f"[{name}] cells with n < {full} (NaN in a dwell bin):\n", short.to_string(index=False))
        long.to_csv(out / f"table_{name}.csv", index=False)
        wide.to_csv(out / f"table_{name}_wide.csv", index=False)
        print(f"\n== {name} levels ==\n", wide.to_string(index=False), flush=True)
    tests, verdicts = score(net)
    tests.to_csv(out / "tests.csv", index=False)
    verdicts.to_csv(out / "verdicts.csv", index=False)
    print("\n== tests ==\n", tests.to_string(index=False), "\n\n== verdicts ==\n", verdicts.to_string(index=False))
    wc = weight_check(Path(a.runs))
    wc.to_csv(out / "weight_pair_check.csv", index=False)
    print("\n== weight check ==\n", wc.groupby(["group", "same_effective_level"]).max_abs_weight_diff
          .agg(["count", "min", "max"]).to_string())
    print("wrote", sorted(p.name for p in out.iterdir()))


if __name__ == "__main__":
    main()
