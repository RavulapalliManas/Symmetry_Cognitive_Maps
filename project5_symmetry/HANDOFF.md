# HANDOFF — project5_symmetry

## Current handoff, 2 December 2026

Start with the [experiment ledger](../EXPERIMENT_LEDGER.md) and the [research program](program/PROGRAM.md). The paper asks how learning changes the geometry a new task can reuse. The sensory-objective intervention gives the most direct evidence. Rooms distinguish information the inputs permit from what the network retains and uses. Wall studies test how reuse depends on the goal family and on whether the readout receives new labels.

### What fails under reflected prediction targets, 3 December 2026

[Ledger §§166–167](../EXPERIMENT_LEDGER.md) tested left–right structure in each §152 goal prediction. In the affected quarter-turn rooms, median left–right correlation was 0.026 with a source-trained reader and 0.925 after fitting a reader to locally labelled positions. All eight reflected-target pairs improved on different held-out locations. The shared-target arm scored 0.924 and 0.926 and the reservoir 0.375 and 0.859. The unaffected copy in the reflected arm remained near 0.93 with either reader. The large loss is in cross-room reuse; recovery here requires local labels. The forecast-specific comparison in §164 remains open. [Readout results](/Users/manasvenkatasairavulapalli/Documents/ChatGPT/pFCHippocampus/output/reanalysis/local_readout.csv).

### Individual transferred goal maps, 3 December 2026

[Ledger §165](../EXPERIMENT_LEDGER.md) checks the individual position-averaged maps behind §163. Out of 48 rotated goal maps per run, the median count passing the midpoint error, spatial shape and constant-baseline checks was 17.5 under joint forecasting, 6 under vision-only forecasting and 17.5 in the tuned same-input reservoir. All eight joint-versus-vision pairs increased. This archived reanalysis supports the registered §164 comparison with reconstruction and reservoir on new lineages. [Per-map results](/Users/manasvenkatasairavulapalli/Documents/ChatGPT/pFCHippocampus/output/reanalysis/goal_maps.csv).

### What is verified

- Ledger §163 completed on Vast and independently rebuilt all 138,240 score rows from saved point predictions. The Mac archive passed its manifest. Vast confirmed release of rental 63517399. [Results and run record](../outputs/environment_memory/reference_frame_transfer/archived_s4_63517399/recount.json)
- Across all eight archived lineages at matched source fit, joint forecasting of conflicting odor increased visually aligned target error by 0.410 and reduced odor-aligned target error by 0.480 in median paired normalized squared error. The even copy where the goal rules coincide changed by 0.009. Joint forecasting scored almost equally under the two rules. A same-input tuned reservoir had comparable odor error. The result shows reduced visual preference relative to vision-only forecasting. A learned odor-selective advantage remains open. [Evidence and limits](../EXPERIMENT_LEDGER.md)
- Both drafts report the §163 outcome with its archived-lineage and reservoir caveats. The main text also reports that current-view reconstruction gave lower matched squared error in both arenas, while next-view prediction gave stronger quarter-turn goal shape. Those reconstruction controls used vision alone. [Editable draft](Report/elife/main_best.tex) · [eLife draft](Report/elife/main_best.pdf) · [Full preprint](Report/biorxiv_full/main_with_supplement.pdf)

### Next discriminating test

Ledger §164 registers three fresh recurrent arms. Within a seed, all share the same inputs, initialization and training budget. All forecast the next view. The auxiliary head is unused, reconstructs current odor, or forecasts next odor. A tuned same-input reservoir is the fourth comparison. The final checkpoint uses new goal fields and a matched source-only readout. The stronger claim requires the relative crossover, a positive odor preference, and lower odor error than both reconstruction and reservoir under the registered gate. [Confirmation code](analysis/sensory_correspondence/reference_frame_confirmation.py) · [Ledger](../EXPERIMENT_LEDGER.md)

Python compilation, Bash syntax, fresh field and fold checks, the risk fixture and source-bundle checksums passed. The next rental milestone is a two-update smoke on excluded seed 164001. It checks the auxiliary targets, paired input tapes, CUDA memory and output path. The twelve reserved lineages remain untrained. [Vast source bundle](../outputs/environment_memory/reference_frame_transfer/confirmation_preflight/)

### Operations

Use Vast for compute with a current quote and explicit approval for each launch. Keep code, configs, result tables, logs, figures and manifests on Mac. Use RunPod network storage for retained checkpoints and large datasets. Verify an authorized current storage route before confirmation. The historical RunPod notes give access conventions, with no verified current endpoint. The scoped Mac folders measured about 31 GiB, with 629 GiB available on the volume. CPU Angad is retired.

The [handoff archive](HANDOFF_ARCHIVE.md) holds the earlier handoffs, with completed experiments and original artifact locations. Its cloud and storage notes are historical.

