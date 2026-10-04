"""Recompute every number the new abstract and Introduction use, from Report/data CSVs.
Peak memory: a few hundred KB (CSV files under 50 KB each). Output: front_numbers.csv."""
import csv, pandas as pd
from scipy.stats import mannwhitneyu
D = "../../Report/data/"
rows = []
def put(name, value, n, source):
    rows.append({"name": name, "value": value, "n": n, "source": source}); print(f"{name:52s} {value!s:>22} n={n}  {source}")

ph = pd.read_csv(D + "phase_full_n10.csv")
for cond in ["s1", "s2"]:
    a = ph[(ph.condition == cond) & (ph.hd_mode == "axis")].phase_acc
    p = ph[(ph.condition == cond) & (ph.hd_mode == "parity")].phase_acc
    put(f"{cond} axis phase mean", round(a.mean(), 3), len(a), "phase_full_n10.csv")
    put(f"{cond} parity phase mean", round(p.mean(), 3), len(p), "phase_full_n10.csv")
    r = mannwhitneyu(p, a, alternative="two-sided", method="exact")
    put(f"{cond} parity vs axis MWU U", r.statistic, f"{len(p)}v{len(a)}", "phase_full_n10.csv")
    put(f"{cond} parity vs axis MWU exact p", f"{r.pvalue:.3g}", f"{len(p)}v{len(a)}", "phase_full_n10.csv")

c4 = pd.read_csv(D + "phase_s4_c4.csv")
for e in ["const", "axis", "full", "parity"]:
    x = c4[c4.hd_mode == e].phase_acc
    put(f"s4 C4 four-way phase {e}", round(x.mean(), 3), len(x), "phase_s4_c4.csv")

k0 = pd.read_csv(D + "phase_horizon_k0.csv")
m = k0.groupby("hd_mode").phase_acc.mean()
put("k0 spread across encodings (max-min of means)", round(m.max() - m.min(), 4), len(k0), "phase_horizon_k0.csv")
a0, p0 = k0[k0.hd_mode == "axis"].phase_acc, k0[k0.hd_mode == "parity"].phase_acc
put("k0 axis vs parity MWU exact p", f"{mannwhitneyu(a0, p0, alternative='two-sided', method='exact').pvalue:.3g}", f"{len(a0)}v{len(p0)}", "phase_horizon_k0.csv")

cp = pd.read_csv(D + "compartments.csv")
for mode in ["translation", "rotation"]:
    s = cp[cp["mode"] == mode]
    for col in ["repetition", "room_seen", "room_gen", "within_r2"]:
        put(f"compartments {mode} {col}", round(s[col].mean(), 3), len(s), "compartments.csv")

om = pd.read_csv(D + "orphan_metrics.csv")
b = om[(om.condition == "s1") & (om.encoding == "full")]
put("orphan s1/full fano_fields mean", round(b.fano_fields.mean(), 3), len(b), "orphan_metrics.csv")
put("orphan s1/full gridness_max (max over nets)", round(b.gridness_max.max(), 3), len(b), "orphan_metrics.csv")
put("orphan s1/full omni_mean mean", round(b.omni_mean.mean(), 3), len(b), "orphan_metrics.csv")
put("orphan s1/full omni_median mean", round(b.omni_median.mean(), 3), len(b), "orphan_metrics.csv")
put("orphan s1/full omni frac pairs>0.8 mean", round(b.omni_frac_pairs_above_0p8.mean(), 3), len(b), "orphan_metrics.csv")
put("orphan ALL nets fano_fields mean", round(om.fano_fields.mean(), 3), len(om), "orphan_metrics.csv")
put("orphan ALL nets omni_median mean", round(om.omni_median.mean(), 3), len(om), "orphan_metrics.csv")
put("orphan ALL nets gridness_max (max)", round(om.gridness_max.max(), 3), len(om), "orphan_metrics.csv")
put("orphan full-compass nets gridness_max (max)", round(om[om.encoding == "full"].gridness_max.max(), 3), int((om.encoding == "full").sum()), "orphan_metrics.csv")
pd.DataFrame(rows).to_csv("front_numbers.csv", index=False)
print("rows written:", len(rows))

# --- v3 additions (2026-10-02): full-heading accuracy in C2, and mean error against the input bound.
full_s2 = ph[(ph.condition == "s2") & (ph.hd_mode == "full")].phase_acc
put("s2 full phase mean", round(full_s2.mean(), 3), len(full_s2), "phase_full_n10.csv")
# Predicted bound per (arena, encoding) is copied from manuscript Table 4 (tab:bound), computed there from the arenas.
pred = {("s1","full"):1.0,("s1","parity"):1.0,("s1","axis"):0.967,("s1","const"):0.967,
        ("s2","full"):1.0,("s2","parity"):1.0,("s2","axis"):0.5,("s2","const"):0.5,
        ("s4","full"):1.0,("s4","parity"):1.0,("s4","axis"):0.5,("s4","const"):0.5}
errs = [abs(ph[(ph.condition==c)&(ph.hd_mode==e)].phase_acc.mean() - v) for (c,e),v in pred.items()]
put("bound MAE over 12 cells (measured mean vs Table-4 prediction)", round(sum(errs)/len(errs), 3), len(errs), "phase_full_n10.csv + Table 4")
pd.DataFrame(rows).to_csv("front_numbers.csv", index=False)
print("rows written:", len(rows))
