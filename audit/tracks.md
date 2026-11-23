# Phase 1 audit: stopped on an unresolved manuscript–evidence mismatch

Date: 3 November 2026. Repository HEAD: `758020e8007f85ca1ba8556965a3116f72f7d4d9`.
The audited state includes pre-existing tracked modifications and untracked research files.
This report describes that working tree, not a clean checkout of HEAD.

## Finding that triggered the stop

The current eLife supplement retains learning-speed claims based on an estimator that the repository has already identified as defective. The implementation was corrected, but the saved result tables were not recounted. The correction has not reached the manuscript or its figure source.

In `project5_symmetry/Report/elife/supplementary.tex`, lines 1242–1247 claim that learning speed orders monotonically with random recurrent mixing, that the pure-leak initialization learns fastest, and that the Kaiming variants are slowest. Lines 1255–1258 repeat these claims in the caption of `figS_init.pdf`.

The evidence register explicitly warns against reusing those rankings. `project5_symmetry/NUMBER_MAP.md`, lines 5–12, identifies `speed_init.csv` and `speed_kaiming.csv` as outputs of a zero-padding artifact and says the raw-log recount is incomplete locally. `project5_symmetry/Report/data/README.md`, lines 27–33, gives the same warning. `project5_symmetry/RESULTS_AND_IDEAS.md`, lines 1415–1419 and 1447–1450, says that no corrected historical ranking is claimed.

The figure still consumes those tables. `project5_symmetry/analysis/make_paper_figures.py`, lines 814–830, reads both historical CSVs, orders variants by mean `loss_auc`, and plots those values. Regenerating that figure would reproduce the affected calculation, not validate its scientific conclusion.

This is an existing recorded defect whose manuscript consequences remain unresolved. It is not a newly discovered failure of the symmetry result. It does not establish that the initialization ranking reverses after correction. It establishes that the published ranking currently lacks a completed corrected recount.

## Focused verification

The version of `analysis/init_speed.py` at HEAD uses `np.convolve(..., mode='same')` for smoothing. This implicitly pads the boundaries with zeros. Its working-tree replacement uses replicated edges at lines 25–34. Both versions calculate loss area from the smoothed curve; the working-tree calculation is at lines 89–94.

A read-only planted control confirmed the defect. An eleven-sample constant loss of one, smoothed with a five-sample window, becomes 0.6 at both ends under the historical calculation. It therefore appears to cross a target of 0.7 despite never improving. The corrected calculation preserves constant loss. Trapezoidal area on unit-spaced samples is 9.2 under the historical calculation and 10.0 under the corrected calculation. These are synthetic diagnostic values, not network results. The area distortion matters because the manuscript uses area rather than threshold crossing to rank initializations.

The saved historical tables contain eight rows per variant, with seed labels 0 through 7. `speed_init.csv` contains 64 rows across eight variants. `speed_kaiming.csv` contains 16 rows across two variants. Those counts were read directly from the CSVs. They do not independently establish that source logs and checkpoints survive, or that every listed seed is an independent valid training run.

Under the requested four-status scheme, the historical scientific speed ordering is **suggestive**, pending a corrected recount. The old smoother's validity has **failed** on the planted control. The separate claim that neither Kaiming variant diverged has not been independently checked against raw loss histories in this audit. The historical annulus study must not be replaced by the newer flat-arena pilot: they are different experiments.

## Tracks located before the stop

The original package is `project5_symmetry/`. Its source is distributed across `environments/`, `training/`, `models/`, `experiments/`, `analysis/`, and `evaluation/`, with model dependencies in root-level `utils/`. `Report/archive/` contains older manuscripts; `Report/biorxiv/main.tex`, `Report/elife/main.tex`, and `Report/elife/main_best.tex` contain later versions. The current supplement is a source of the unresolved speed claim above. The authoritative manuscript selection and scientific claim differences between all versions remain unaudited.

The original symmetry-order and unit-versus-population work is visible in the archived manuscript. `Report/archive/r.tex`, lines 219–248, reports the rotational-autocorrelation ordering and the symmetry-collapse-index comparison. These are historical claims located for follow-up, not reproduced results of this audit. Their seed denominators, metric definitions, controls, and checkpoint provenance have not yet been reconciled.

The later head-direction invariance and quotient-map work has result tables including `phase_full_n10.csv`, `phase_s4_c4.csv`, and `isometry_quotient.csv`. The README and data catalogue describe different cohorts and revisions. Their reported sample sizes must be recounted from the selected source rows, rather than inherited from a filename or an earlier audit. No claim from this track receives an established status in this stopped report.

The twin-room and over-folding work has an analysis entrypoint at `analysis/stage2_retention.py`, a reconciliation script at `analysis/reconcile_retention.py`, and saved tables including `Report/data/stage2_retention_networks.csv`. The current manuscript reports a 14.6-step half-life at `Report/elife/main_best.tex:414`. `NUMBER_MAP.md:35` records a previous correction to the tail definition: lag at least 20, rather than beyond 30. The half-life, its interval, and the independent position-quality discrepancy remain unchecked here. Reading a saved half-life is not checkpoint reproduction.

The dynamical analysis is separately represented by `analysis/dynamics/` and its `DYNAMICS_NOTES.md`. The results register also records local perturbation and retention comparisons. Those records need an audit that preserves failed dynamical explanations. They have not been independently verified in this stopped pass.

The legacy initialization study is the track examined closely enough to trigger the stop. Its question concerns how recurrent initialization affects acquisition. `analysis/init_speed.py` computes its speed summaries. `analysis/make_paper_figures.py` generates the supplement's ranking. The historical tables have eight listed seeds per variant, as counted above. Raw training-log provenance and corrected rankings remain unresolved.

The newer initialization and representation-development pilot is a separate track. Root `README.md` points to results register section 10.16; the number map expressly prohibits substituting that pilot for the historical initialization experiment. This audit has not inspected its checkpoint arrays, readout splits, primary acquisition criterion, or reported replicate count.

The repository also contains the follow-up packages `map_dynamics/` and `project7_retention/`. `map_dynamics/AGENTS.md` names a pinned legacy reference and separate claim and experiment registries. Root `README.md` describes `project7_retention/` as a retention follow-up importing the original package. Root `EXPERIMENT_LEDGER.md` and `project5_symmetry/program/PROGRAM.md` contain later work and changing priorities. Their presence means that an audit restricted to the fold manuscript would miss substantial research. These branches remain located rather than fully read or validated.

## Coverage and limits

This is an early-stop report, not the requested complete track audit. It does not assign every manuscript claim a status. It does not claim to have read every script, notebook, abstract, figure, checkpoint, log, review, or specification. No literature verification or later-phase design was undertaken.

A recursive filesystem search within this checkout found no files named `training_log.json` and no files ending in `.pt`. This is a statement about this checkout, not all of your storage. Other checkpoint formats and externally stored artifacts have not been audited. `/Volumes` showed `Macintosh HD`; the historical external-drive checkpoint stores were not mounted there. Historical paths in the catalogue are not evidence of present availability.

No existing research file was edited, moved, or deleted. No training, checkpoint analysis, manuscript correction, or git commit was performed. The only new files are this report and `audit/reproduce.md`. This report also records the dated audit activity; a separate project-wide log was not changed during the read-only stop.

## Required resolution before interpreting the affected claims

Recover the historical initialization loss logs and identify their run provenance. Recompute the historical speed summaries with the corrected estimator into a new, explicitly linked output. Compare corrected areas and rankings with the saved CSVs, then amend the manuscript and figure if necessary while preserving the historical outputs. If the logs cannot be recovered, the affected learning-speed statements must remain unsupported by a corrected recount.

The next audit action also needs to establish which original checkpoint stores are currently accessible. Until then, the three requested checkpoint reproductions remain pending, as recorded in `reproduce.md`.
