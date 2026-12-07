#!/usr/bin/env python3
"""Reaggregate saved dynamical probes without loading or running a network.

The replicate is a trained network. Position probes, headings and teleports are
aggregated within networks before comparisons. Existing source CSVs are read
only. Fixed points refer to the explicitly declared constant-input protocol;
they do not establish the attractor structure of a driven/closed-loop system.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, wilcoxon


ROOT = Path(__file__).resolve().parents[2]
PROJECT = ROOT / "project5_symmetry"
DATA = PROJECT / "Report/data"
OUT = ROOT / "outputs/environment_memory"
FIG = PROJECT / "Report/images/environment_memory"
BLUE, ORANGE, GRAY = "#0072B2", "#D55E00", "#777777"
SOURCES: dict[str, dict] = {}


def source(path: Path) -> Path:
    raw = path.read_bytes()
    SOURCES[str(path.relative_to(ROOT))] = {
        "sha256": hashlib.sha256(raw).hexdigest(), "bytes": len(raw)
    }
    return path


def read(name: str) -> pd.DataFrame:
    frame = pd.read_csv(source(DATA / name))
    SOURCES[str((DATA / name).relative_to(ROOT))].update(
        rows=len(frame), columns=list(frame.columns)
    )
    return frame


def unique(frame: pd.DataFrame, cols: list[str]) -> None:
    assert not frame.duplicated(cols).any(), f"Duplicate observational unit: {cols}"


def stats(values) -> dict:
    x = np.asarray(values, dtype=float)
    finite = x[np.isfinite(x)]
    return {"n": len(x), "n_finite": len(finite),
            "mean": float(np.mean(finite)) if len(finite) else None,
            "median": float(np.median(finite)) if len(finite) else None,
            "min": float(np.min(finite)) if len(finite) else None,
            "max": float(np.max(finite)) if len(finite) else None}


def paired(frame, groupcol, left, right, value) -> dict:
    a = frame[frame[groupcol] == left].set_index("seed")[value]
    b = frame[frame[groupcol] == right].set_index("seed")[value]
    seeds = sorted(set(a.index) & set(b.index))
    aa, bb = a.loc[seeds].to_numpy(float), b.loc[seeds].to_numpy(float)
    assert np.isfinite(aa).all() and np.isfinite(bb).all()
    p = float(wilcoxon(aa, bb, method="exact").pvalue) if np.any(aa != bb) else 1.0
    return {"n_pairs": len(seeds), "seeds": seeds, "left": left, "right": right,
            "left_values": aa.tolist(), "right_values": bb.tolist(),
            "n_left_greater": int((aa > bb).sum()), "n_left_less": int((aa < bb).sum()),
            "wilcoxon_exact_two_sided_p": p}


def fixed_networks(frame: pd.DataFrame, dataset: str) -> pd.DataFrame:
    x = frame[frame.finder == "iterate"].copy()
    unique(x, ["seed", "condition", "state"])
    x["ge2"] = x["n_fp_tol0.01"] >= 2
    x["one_shared"] = (x["n_fp_tol0.01"] == 1) & (x.n_fp_shared_by_rooms == 1)
    x["no_point"] = x["n_fp_tol0.01"] == 0
    x["room_pure"] = ((x["n_fp_tol0.01"] == 2) & (x.n_fp_shared_by_rooms == 0)
                      & (x.n_fp_reached_from_A == 1) & (x.n_fp_reached_from_B == 1))
    z = x.groupby(["condition", "seed"], as_index=False).agg(
        n_positions=("state", "size"), n_ge2=("ge2", "sum"),
        n_one_shared=("one_shared", "sum"), n_no_point=("no_point", "sum"),
        n_room_pure=("room_pure", "sum"), n_converged=("n_converged", "sum"),
        n_init=("n_init", "sum"), max_fp_abs_eigenvalue=("fp_abs_lmax_max", "max"))
    z.insert(0, "dataset", dataset)
    z["fraction_ge2"] = z.n_ge2 / z.n_positions
    return z


def clean(value):
    if isinstance(value, dict):
        return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(v) for v in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, np.bool_):
        return bool(value)
    return value


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    opened = read("r3man_open_networks.csv")
    translation = read("r3man_trans_networks.csv")
    twonn = read("r3man_twonn.csv")
    separation = read("r3man_separation.csv")
    teleport = read("r3man_f2_trials.csv")
    retention = read("stage2_retention_networks.csv")
    retention = retention[(retention.arm == "translation") & (retention.step_n == 80000)]
    r4fp = read("r4eval_fixed_points.csv")
    r4net = read("r4eval_networks.csv")
    r3fp = read("r3eval_fixed_points.csv")
    r3net = read("r3eval_networks.csv")
    jacobians = pd.concat([read(f"dynamics_jacobian_{mode}.csv")
                          for mode in ("translation", "rotation", "open")], ignore_index=True)
    fixed_inputs = {mode: read(f"dynamics_fixed_points_{mode}.csv")
                    for mode in ("translation", "rotation")}
    fixed = pd.concat([fixed_networks(frame, mode) for mode, frame in fixed_inputs.items()], ignore_index=True)
    sensitivity_rows = []
    for mode, frame in fixed_inputs.items():
        for (condition, finder, seed), group in frame.groupby(["condition", "finder", "seed"]):
            for tolerance in ("0.001", "0.01", "0.05", "0.1"):
                sensitivity_rows.append({"dataset": mode, "condition": condition, "finder": finder,
                                         "seed": seed, "cluster_fraction": float(tolerance),
                                         "n_positions": len(group),
                                         "n_ge2": int((group[f"n_fp_tol{tolerance}"] >= 2).sum()),
                                         "n_converged": int(group.n_converged.sum()),
                                         "n_init": int(group.n_init.sum()),
                                         "max_fp_abs_eigenvalue": float(group.fp_abs_lmax_max.max())})
    sensitivity = pd.DataFrame(sensitivity_rows)
    validation = read("r3man_validation.csv")
    read("dynamics_validation.csv")
    for path in [PROJECT / "analysis/dynamics_jacobian.py", PROJECT / "analysis/r3_manifold.py",
                 PROJECT / "analysis/r4_eval_dynamics.py", PROJECT / "analysis/r4_eval_summarize.py",
                 PROJECT / "analysis/dynamics/DYNAMICS_NOTES.md",
                 PROJECT / "analysis/dynamics/jac_along_traj.py",
                 PROJECT / "analysis/dynamics/stage2_conjugacy.py",
                 PROJECT / "program/ANALYSIS_20261005.md",
                 PROJECT / "program/PREDICTIONS_manifold_20261005.md",
                 PROJECT / "program/DESIGN_round4_cue_20261006.md", PROJECT / "cosyne2027/RESULTS.md",
                 ROOT / "utils/Architectures.py"]:
        source(path)

    for frame, cols in [(opened, ["group", "seed"]), (translation, ["seed"]),
                        (retention, ["seed"]), (r4fp, ["arm", "variant", "seed"]),
                        (r4net, ["arm", "seed"]), (twonn, ["mode", "set", "seed", "heading"]),
                        (teleport, ["mode", "seed", "trial"])]:
        unique(frame, cols)
    assert set(translation.seed) == set(retention.seed) == set(range(20, 28))
    assert len(opened) == 40 and opened.groupby("group").size().eq(10).all()
    assert validation.passed.dropna().eq(True).all()

    memory = translation.merge(retention[["seed", "half_lag_net_logit", "half_lag_net_knn",
                                          "rho_tail_net_logit"]], on="seed", validate="one_to_one")
    ids = twonn.groupby(["mode", "set", "seed"], as_index=False).agg(
        n_headings=("heading", "size"), n_finite_headings=("added", "count"),
        id_room_A=("id_A", "mean"), id_room_B=("id_B", "mean"),
        id_union=("id_union", "mean"), added_dimension=("added", "mean"))
    assert ids.n_finite_headings.eq(4).all()
    tel_rows = []
    for seed, group in teleport.groupby("seed"):
        latency = group.dec_lat_first.fillna(30)
        tel_rows.append({"seed": seed, "n_trials": len(group),
                         "n_latency_censored_at_30": int(group.dec_lat_first.isna().sum()),
                         "n_ftle_finite": int(group.contraction_ftle.notna().sum()),
                         "spearman_latency_ftle": spearmanr(latency, group.contraction_ftle,
                                                               nan_policy="omit").statistic,
                         "spearman_latency_nonlinear": spearmanr(latency, group.contraction_nonlinear,
                                                                    nan_policy="omit").statistic})
    tel = pd.DataFrame(tel_rows)
    for name, frame in {"fixed_points": fixed, "translation_memory": memory,
                        "twonn_networks": ids, "teleport_networks": tel,
                        "open_networks": opened, "fixed_point_sensitivity": sensitivity,
                        "separation_networks": separation}.items():
        frame.to_csv(OUT / f"dynamics_{name}.csv", index=False)

    summary = {
        "unit": "trained network; positions, headings and trials are within-network observations",
        "fixed_point_protocol": {
            "finder": "iterate", "iterations": 1000, "initial_states_per_position": 100,
            "residual_norm_threshold": 0.0001,
            "single_linkage_distance_fraction_of_median_hidden_norm": 0.01,
            "scope": "sampled basin endpoints under constant view and action; not an exhaustive search",
            "by_condition": fixed.groupby(["dataset", "condition"])[
                ["n_positions", "n_ge2", "n_one_shared", "n_no_point", "n_room_pure", "n_converged", "n_init"]
            ].sum().reset_index().to_dict("records"),
            "warning": "Rotation actual pools two input maps; multiplicity there does not establish bistability of one map."
        },
        "fixed_point_sensitivity": {
            "counts": sensitivity.groupby(["dataset", "condition", "finder", "cluster_fraction"])[
                ["n_positions", "n_ge2", "n_converged", "n_init"]].sum().reset_index().to_dict("records"),
            "warning": "Stable-endpoint counts are robust to clustering fractions 0.001-0.05 (rotation identical 44/160; 43 at 0.1). Speed minimization also finds an additional unstable point in one translation probe; one iterated endpoint is not proof that no other fixed point exists."
        },
        "driven_open_geometry": {
            group: {"n_networks": len(x), "local_PCA_dimension_k20": stats(x.k20_dim_median),
                    "slow_mode_overlap_over_active_null": stats(x.k20_ov_ratio),
                    "leading_10step_exponent_tangent": stats(x.ftle_lead_T_median),
                    "leading_10step_exponent_normal": stats(x.ftle_lead_N_median),
                    "n_tangent_slower_by_leading_exponent": int((x.ftle_lead_T_median > x.ftle_lead_N_median).sum()),
                    "n_tangent_leading_exponent_negative": int((x.ftle_lead_T_median < 0).sum())}
            for group, x in opened.groupby("group")},
        "translation_memory": {
            "n_networks": len(memory), "half_lag_decoder_steps": stats(memory.half_lag_net_logit),
            "W_leading_10step_efold_steps": stats(memory.tau_leadW),
            "random_subspace_leading_10step_efold_steps": stats(memory.tau_leadR),
            "n_F1_declared_prediction_pass": int(memory.F1.sum()),
            "caution": "Decoder half-lag and perturbation e-fold are different observables. The mismatch rejects this fitted 10-step local account, not every transient-memory mechanism."
        },
        "heading_intervention": {
            "round3": {
                "clamp_counts": r3fp[r3fp.seed != "total"].to_dict("records"),
                "mean_room_decoding": r3net[(r3net.ckpt == "final") & r3net.arm.isin(["base_rot", "hdwalk"])].groupby("arm").A_room_logit.mean().to_dict(),
                "warning": "The no-cue decorrelation arm loses room identifiability; it cannot isolate heading correlation."
            },
            "round4": {
                "variant_i": paired(r4fp[r4fp.variant == "i"], "arm", "cue", "cue_hdwalk", "n_ge2"),
                "variant_ii": paired(r4fp[r4fp.variant == "ii"], "arm", "cue", "cue_hdwalk", "n_ge2"),
                "by_arm_variant": r4fp.groupby(["arm", "variant"])[["n_positions", "n_ge2", "n_room_pure", "n_one_shared"]].sum().reset_index().to_dict("records"),
                "room_decoding": r4net.groupby("arm").A_room_logit.agg(["mean", "min", "max"]).reset_index().to_dict("records"),
                "Q": r4net.groupby("arm").Q.agg(["mean", "min", "max"]).reset_index().to_dict("records"),
                "warning": "Cue control maintains room decoding, but dynamics are probed under noise-free clamped input that contradicts the other room's cue; map quality is slightly lower after decorrelation. This supports a training-statistics effect in this protocol, not a universal attractor law."
            }
        },
        "intrinsic_dimension": {
            f"{mode}_{subset}": {"n_networks": len(x), "added_dimension": stats(x.added_dimension),
                                  "room_A_dimension": stats(x.id_room_A), "union_dimension": stats(x.id_union)}
            for (mode, subset), x in ids.groupby(["mode", "set"])},
        "declared_absolute_ID_prediction": {
            "bar": "2-4 per single room and heading",
            "n_single_room_heading_estimates": int(twonn[["id_A", "id_B"]].size),
            "n_below_2": int((twonn[["id_A", "id_B"]].to_numpy() < 2).sum()),
            "n_within_2_to_4": int(((twonn[["id_A", "id_B"]].to_numpy() >= 2)
                                        & (twonn[["id_A", "id_B"]].to_numpy() <= 4)).sum()),
            "outcome": "All 192 single-room heading estimates fall below the predeclared 2-4 interval. The saved summary emphasizes the added-ID clause and does not test this absolute-ID clause."
        },
        "dimension_caution": "TwoNN estimates local sampling dimension. A disjoint union of two equal-dimensional sheets has the same intrinsic dimension; added dimension near zero cannot establish that room information is absent. Negative added estimates and sub-2 single-room estimates warrant sampling/density/temporal-dependence controls; they are not negative physical dimension or a literal dimension theorem.",
        "room_geometry_separation": {
            "bins": [{"mode": mode, "lag_lo": lo, "lag_hi": hi,
                      "n_networks_with_pairs": int(x.ratio_corr.notna().sum()),
                      "matched_pair_count": stats(x.n_pairs),
                      "bias_corrected_separation_over_spread": stats(x.ratio_corr),
                      "signed_corrected_separation_over_spread": stats(x.ratio_corr_signed),
                      "same_room_random_half_null_signed": stats(x.null_ratio_corr_signed)}
                     for (mode, lo, hi), x in separation.groupby(["mode", "lo", "hi"])],
            "warning": "Translation late-lag room separation approaches the same-room split null. Rotation remains geometrically separated, but online heading identifies the room, so separation does not isolate memory. The translation lag 1-2 bin has no eligible matched pairs; lag 3-5 has a median of one pair per network."
        },
        "teleport_contraction": {"per_network": tel.to_dict("records"),
                                  "pooled_ftle_spearman": float(spearmanr(teleport.dec_lat_first.fillna(30), teleport.contraction_ftle, nan_policy="omit").statistic),
                                  "pooled_nonlinear_spearman": float(spearmanr(teleport.dec_lat_first.fillna(30), teleport.contraction_nonlinear, nan_policy="omit").statistic),
                                  "caution": "Local linear contraction is weakly associated with switching latency. The nonlinear state-to-destination distance uses the same post-teleport trajectory and is descriptive, not independent causal confirmation."},
        "low_rank_circuit": {"rank20_W_to_W_captured": stats(memory.cap_WW),
                             "rank20_input_to_W_captured": stats(memory.cap_in),
                             "W_right_singular_participation_ratio": stats(memory.PR_V),
                             "n_declared_L1_pass": int(memory.L1.sum()),
                             "caution": "Distributed participation in W_hh singular directions rejects this rank-20/PR<=10 criterion; it does not rule out every low-rank effective nonlinear circuit."},
        "jacobian_radius_by_group": {g: stats(x.abs_l1_median) for g, x in jacobians.groupby("group")},
        "old_note_audit": [
            "A constant-input fixed-point analysis is meaningful for its declared input map; changing the clamp changes the map. Online-mechanism relevance requires a separate perturbation or driven-flow link.",
            "Architectures._rollout_from_anchors supplies zero observations during predictive training rollouts. A permanent blank observation with fixed mean speed/heading is still a different regime from these finite action-conditioned rollouts.",
            "Old jac_along_traj.visited_states pairs returned post-input h[t] with u[t] again instead of u[t+1]; the advertised along-trajectory alignment is not established. Later dynamics_jacobian/r3_manifold use explicit next inputs.",
            "A one-step spectral radius below one does not establish Euclidean contraction of a nonnormal Jacobian, stability of time-varying products, edge of chaos, or absence of transient memory.",
            "Matched Jacobian eigenvalue spectra do not establish matched flow; projected conjugacy negatives do not exclude nonlinear/full-space dynamical symmetry. The 48-PC representation fit needs controls against generic spatial smoothness.",
            "No existing probe establishes an autonomous continuous attractor, a critical point, a closed-loop behavior-generating circuit, or a mechanistic explanation of the decoder retention curve."
        ],
        "cross_regime_warning": "The July dynamics note concerns k=1, C2 and seeds 0-4; later compartment controls use k=5 and seeds 20 onward. Their numbers are not a matched replication and should not be treated as a direct contradiction.",
        "validation": {"r3man_rows": len(validation), "n_passed": int(validation.passed.eq(True).sum()),
                       "limits": "Stored planted-control outcomes audited; no checkpoint inference rerun."},
        "separation_rows_audited": len(separation)
    }
    (OUT / "dynamics_summary.json").write_text(json.dumps(clean(summary), indent=2, allow_nan=False) + "\n")

    plt.rcParams.update({"font.size": 9, "axes.titlesize": 11, "axes.labelsize": 9,
                         "pdf.fonttype": 42, "ps.fonttype": 42,
                         "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(2, 2, figsize=(12.4, 9.5))
    fig.subplots_adjust(left=.08, right=.98, top=.87, bottom=.19, wspace=.30, hspace=.53)
    fig.suptitle("Driven map geometry does not by itself establish autonomous memory", fontsize=15, y=.975)
    fig.text(.5, .935, "Existing saved probes • dots are trained networks • no new training or checkpoint inference", ha="center", color=GRAY)

    ax = axes[0, 0]
    groups = ["s1_full", "s1_axis", "s2_full", "s2_axis"]
    for j, group in enumerate(groups):
        x = opened[opened.group == group].sort_values("seed")
        for k, (_, row) in enumerate(x.iterrows()):
            off = (k - 4.5) * .010
            ax.plot([j-.13+off, j+.13+off], [row.ftle_lead_T_median, row.ftle_lead_N_median], color=".8", lw=.7, zorder=1)
        for offset, col, color, label in [(-.13, "ftle_lead_T_median", BLUE, "Map tangent"), (.13, "ftle_lead_N_median", ORANGE, "Matched normal")]:
            ax.scatter(j+offset+np.linspace(-.045,.045,len(x)), x[col], s=21, color=color, label=label if j == 0 else None, zorder=3)
            ax.plot([j+offset-.07, j+offset+.07], [x[col].median()]*2, color="black", lw=1.5, zorder=4)
    ax.axhline(0, color=GRAY, ls="--", lw=.8)
    ax.set(xticks=range(4), xticklabels=["s1 / full", "s1 / axis", "s2 / full", "s2 / axis"],
           ylim=(-.39, .025), ylabel=r"Leading 10-step exponent (step$^{-1}$)")
    ax.set_title("A  Slower along the map, still contracting", loc="left", pad=12)
    ax.legend(frameon=False, fontsize=8, loc="lower left")
    ax.text(.98, .93, "40/40 network medians: tangent > normal\n40/40 tangent medians < 0", transform=ax.transAxes, ha="right", va="top", fontsize=8)

    ax = axes[0, 1]
    columns = ["half_lag_net_logit", "tau_leadW", "tau_leadR"]
    for _, row in memory.iterrows():
        ax.plot(range(3), row[columns].to_numpy(float), color=".8", lw=.7, zorder=1)
    for j, col in enumerate(columns):
        color = BLUE if j == 0 else ORANGE if j == 1 else GRAY
        vals = memory.sort_values("seed")[col]
        ax.scatter(j+np.linspace(-.06,.06,len(vals)), vals, color=color, s=25, zorder=3)
        ax.plot([j-.12,j+.12], [vals.median()]*2, color="black", lw=1.5)
        ax.text(j, vals.max()+.7, f"{vals.median():.2f}", ha="center", fontsize=9)
    ax.set(xticks=range(3), xticklabels=["Room decoder\nhalf-lag", "Memory-window\nperturbation e-fold", "Matched random\nperturbation e-fold"],
           ylabel="Steps", ylim=(0, 18))
    ax.set_title("B  The tested local decay misses retention", loc="left", pad=12)
    ax.text(.99, .93, "Translation, 8 networks\nDifferent observables; no equivalence assumed", transform=ax.transAxes, ha="right", va="top", fontsize=8)

    ax = axes[1, 0]
    for j, variant in enumerate(["i", "ii"]):
        a = r4fp[(r4fp.variant == variant) & (r4fp.arm == "cue")].set_index("seed").sort_index()
        b = r4fp[(r4fp.variant == variant) & (r4fp.arm == "cue_hdwalk")].set_index("seed").sort_index()
        for k, seed in enumerate(a.index):
            off=(k-2.5)*.018
            ax.plot([j-.13+off,j+.13+off], [a.loc[seed,"n_ge2"]/20,b.loc[seed,"n_ge2"]/20], color=".8", lw=.8)
        for offset, x, color, label in [(-.13,a,BLUE,"Correlated heading"),(.13,b,ORANGE,"Decorrelated heading")]:
            ax.scatter(j+offset+np.linspace(-.045,.045,len(x)),x.n_ge2/x.n_positions,color=color,s=28,label=label if j==0 else None,zorder=3)
            ax.text(j+offset, .435, f"{int(x.n_ge2.sum())}/{int(x.n_positions.sum())}",ha="center",fontsize=8,color=color)
    ax.set(xticks=[0,1],xticklabels=["Held room-A input", "Held room-B input"],
           ylabel="Fraction of positions with ≥2 stable endpoints",ylim=(-.025,.67),xlim=(-.5,1.5))
    ax.set_title("C  Training statistics change clamped basins",loc="left",pad=12)
    ax.legend(frameon=False, fontsize=8, loc="upper right")
    ax.text(.02,.84,"6 paired networks; exact paired p = 0.031 each\nLinear room decoding: 0.998 vs 0.995",transform=ax.transAxes,ha="left",va="top",fontsize=8)
    ax.text(0,-.29,"Identifying cue in both arms; constant noise-free input.\nOwn-input endpoints come from two maps and do not test bistability.",transform=ax.transAxes,fontsize=8,color=GRAY)

    ax = axes[1, 1]
    sets=[("rotation","all"),("translation","all"),("translation","lag_gt30")]
    for j,(mode,subset) in enumerate(sets):
        x=ids[(ids["mode"]==mode)&(ids["set"]==subset)].sort_values("seed")
        ax.scatter(j+np.linspace(-.07,.07,len(x)),x.added_dimension,s=25,color=BLUE if mode=="rotation" else ORANGE,zorder=3)
        ax.plot([j-.12,j+.12],[x.added_dimension.median()]*2,color="black",lw=1.5)
    ax.axhline(0,color=GRAY,ls="--",lw=.8)
    ax.set(xticks=range(3),xticklabels=["Rotation\nall lags", "Translation\nall lags", "Translation\nlag >30"],
           ylabel="TwoNN union ID − mean single-room ID",ylim=(-.25,.16),xlim=(-.5,2.5))
    ax.set_title("D  Dimension does not count discrete contexts",loc="left",pad=12)
    ax.text(.97,.94,"8 networks per set\n4 headings averaged within network",transform=ax.transAxes,ha="right",va="top",fontsize=8)
    ax.text(0,-.29,"Two separated sheets can have the same intrinsic dimension.\nNear-zero added dimension cannot demonstrate context collapse.",transform=ax.transAxes,fontsize=8,color=GRAY)

    fig.text(.08,.035,"Sources: r3man_*; dynamics_fixed_points_*; r4eval_*; stage2_retention_networks.csv. Network summaries and full audit: outputs/environment_memory/dynamics_*.\nConstant-input basins, input-conditioned finite-time stability, decoder retention and intrinsic dimension measure different properties.",fontsize=8,color=GRAY)
    for suffix in ("png","pdf"):
        fig.savefig(FIG / f"10_dynamical_evidence.{suffix}",dpi=250,facecolor="white")
    plt.close(fig)
    source(Path(__file__).resolve())
    provenance={"analysis":"saved-CSV reaggregation; no model loading, inference or training",
                "sources":SOURCES,"outputs":[str((FIG/f"10_dynamical_evidence.{s}").relative_to(ROOT)) for s in ("png","pdf")],
                "aggregation":"Networks are independent units. Headings are averaged within network for TwoNN; teleport associations are reported per network. Paired seeds are used only within the declared intervention.",
                "figure_caveats":"Panel A is input-conditioned open-loop stability. Panel B compares distinct observables. Panel C samples constant-input basins. Panel D cannot detect a discrete room label by dimension alone."}
    (OUT/"dynamics_provenance.json").write_text(json.dumps(clean(provenance),indent=2,allow_nan=False)+"\n")
    print(json.dumps({"figure":str(FIG/"10_dynamical_evidence.pdf"),"summary":str(OUT/"dynamics_summary.json"),"n_sources":len(SOURCES)},indent=2))


if __name__ == "__main__":
    main()
