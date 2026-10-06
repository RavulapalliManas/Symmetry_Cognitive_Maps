# Number sources for the Cosyne 2027 abstract

Written by verify_numbers.py. "ok" means the printed number equals the recomputed value at the printed
precision. n is counted with len() (networks, steps or pairs, as stated).

| printed | recomputed | n | file | quantity | check |
|---|---|---|---|---|---|
| 21 | 21 | 301357 | `Report/data/ceiling_tworoom_summary.csv` | translation/full frac_room_steps_ge_099 (% of room steps; n = room steps) | ok |
| 79 | 79 | 301357 | `same` | 1 - frac_room_steps_ge_099 | ok |
| 14.6 | 14.6 | 8 | `Report/data/stage2_retention_networks.csv` | translation, step 80000, tint 0: mean half_lag_net_logit | ok |
| 13.9 | 13.9 | 8 | `same` | min half_lag_net_logit over networks | ok |
| 15.7 | 15.7 | 8 | `same` | max half_lag_net_logit over networks | ok |
| 0.96 | 0.96 | 8 | `Report/data/stage2_retention_bins.csv` | mean room decoding at lag 10 (all lags 4-10 are >= this) | ok |
| 15.0 | 15.0 | 6 | `Report/data/r3eval_networks.csv` | t600 final mean half_lag_logit | ok |
| 14.8 | 14.8 | 6 | `Report/data/r3eval_networks.csv` | base_tr final mean half_lag_logit | ok |
| 0.69 | 0.69 | 6 | `Report/data/r3eval_paired.csv` | t600 vs base_tr final, exact Wilcoxon p | ok |
| 0.95 | 0.95 | 6 | `cosyne2027/data/round5_eval/r5eval_networks.csv` | roomaux median rho_tail_logit (lags >= 20) | ok |
| 0.009 | 0.009 | 6 | `same` | base_tr median rho_tail_logit | ok |
| 0.67 | 0.67 | 6 | `same` | room_p008 median rho_tail_logit | ok |
| 0.27 | 0.27 | 6 | `same` | room_p008 min | ok |
| 0.99 | 0.99 | 6 | `same` | room_p008 max | ok |
| 0.95 | 0.95 | 6 | `same` | smallest median among p = 0.04, 0.2, 1 ("at least 0.95") | ok |
| 0.8 | 0.8 | 57774 | `Report/data/worth_summary.csv` | frac_steps_nonzero (% of knowable steps where the room changes the next five views) | ok |
| 2.2 | 2.2 | 57774 | `same` | V_mean x 1e5 | ok |
| 6.1 | 6.1 | 57774 | `same` | v = V_mean / L_ref (%) | ok |
| 7.4 | 7.4 | 1 | `cosyne2027/data/panel_c.csv (c_table.py; r from program/round6_review/data/payoff_ratio.txt)` | 0.008 ln2 / r, x 1e3 | ok |
| 338 | 338 | 1 | `same` | ratio report / prediction payoff | ok |
| 2.6 | 2.6 | 3 | `cosyne2027/data/pilot_v1/pilot_conditions.csv` | max landmark W / baseline v | ok |
| -0.03 | -0.03 | 4 | `cosyne2027/data/pilot_v1/pilot_networks.csv` | lowest condition median R20 | ok |
| 0.00 | 0.00 | 4 | `same` | highest condition median R20 (printed 0.00) | ok |
| 0.51 | 0.51 | 6 | `cosyne2027/data/gaps_v1/gap1_td_per_network.csv` | base_tr mean auc_cross_strat_know_final | ok |
| 0.97 | 0.97 | 6 | `cosyne2027/data/gaps_v1/gap1_td_per_network.csv` | roomaux mean auc_cross_strat_know_final | ok |
| 1.03 | 1.03 | 6 | `same` | base_tr mean ratio_VB_VA_know | ok |
| 0.893 | 0.893 | 6 | `cosyne2027/data/gaps_v1/gap2_repetition_per_network.csv` | roomaux mean repetition | ok |
| 0.997 | 0.997 | 6 | `cosyne2027/data/gaps_v1/gap2_repetition_per_network.csv` | base_tr mean repetition | ok |
| 6 | 6 | 6 | `same` | pairs with roomaux below base_tr | ok |
| 0.952 | 0.952 | 10 | `Report/data/phase_block_fresh.csv` | s2 parity mean phase_acc | ok |
| 0.501 | 0.501 | 10 | `Report/data/phase_block_fresh.csv` | s2 axis mean phase_acc | ok |
