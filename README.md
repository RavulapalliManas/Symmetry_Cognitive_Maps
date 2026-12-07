# What a predictive map keeps

**Manas Venkata Sai Ravulapalli**

This project studies what recurrent networks trained to predict sensory input retain about location and context.

Under exact observational symmetry, different locations generate indistinguishable input histories.
With a symmetry-invariant prior, the best attainable classification accuracy is the reciprocal of
the number of distinct locations in the symmetry orbit. In the half-turn arena, linear decoding on
held-out paths and orbits averaged 0.952 for `flip` (`parity` in the code) and 0.501 for `axis`.
Both signals have one bit of marginal heading entropy under a uniform heading prior. They differ
in how a half-turn acts on them and in their temporal statistics.

In connected rooms, an earlier observation can identify the room while the current views are identical.
Linear room decoding declines toward baseline after the last distinguishing input. The position-balanced
room-interior median half-lag was 14.45 steps in eight saved networks. The estimate depends on which
locations enter the probe and how lag is measured. An auxiliary room-report objective sustained decoding
over the delays tested. Value transfer and interference were measured with readouts trained on fixed
representations. The trained-network effects of independently varying forecast benefit and delay remain
open. Observer calibrations specify the manipulations.

## Start here

| To find | Open |
|---|---|
| The current question and scope | [Research program](project5_symmetry/program/PROGRAM.md) |
| The current state and the next test | [Handoff](project5_symmetry/HANDOFF.md) |
| Each experiment, its design and its result | [Experiment ledger](EXPERIMENT_LEDGER.md) |
| The ledger section, code and outputs for one experiment | [Experiment index](EXPERIMENT_INDEX.csv) |
| The research standards for this project | [Project instructions](AGENTS.md) |
| Earlier handoffs | [Handoff archive](project5_symmetry/HANDOFF_ARCHIVE.md) |

The experiment index has one row for each `##` section of the ledger. `python3 audit/ledger_index.py`
builds it from the ledger text. The index finds a section and its files. It does not state a verdict.
Some section numbers occur twice in the ledger, so use the `ledger_line` column to identify a section.

## Manuscripts

All manuscript folders are in `project5_symmetry/Report/`. The status column follows the handoff of
2 December 2026.

| Folder | Contents | Status |
|---|---|---|
| `elife/` | `main_best.tex`, the editable source of *What a Predictive Map Keeps* | Current |
| `biorxiv_full/` | [Full preprint with Supplementary Information](project5_symmetry/Report/biorxiv_full/main_with_supplement.pdf) | Current. Build with `./compile_report.sh full`. Its `main.tex` is a separate edition of `elife/main_best.tex`. |
| `neurreps/` | Workshop poster | Current |
| `biorxiv_updated/` | Preprint build of 30 November 2026 | Superseded by `biorxiv_full/`. `compile_report.sh preprint` still writes here. |
| `biorxiv/` | Manuscript of October 2026 and the bioRxiv template | Historical. The build uses `port_from_elife.py` from this folder. |
| `cosyne/` | Abstract of October 2026 | Historical |
| `slides/`, `archive/` | Talk and backup of September 2026 | Historical |

## Where new work goes

One study answers one question. Each study has one name, and the name is the same in each location.

1. Register the study in the [experiment ledger](EXPERIMENT_LEDGER.md) before you compute a number.
2. Put the code in `project5_symmetry/analysis/<study>/`.
3. Put the tests in `tests/project5_symmetry/`.
4. Put the run artifacts in `outputs/environment_memory/<study>/`. Git tracks the tables, logs, figures
   and source snapshots there. Git ignores checkpoints and arrays.
5. Put each table that a manuscript cites in `project5_symmetry/Report/data/`.
6. Run `python3 audit/ledger_index.py` after you add the ledger section.

The studies of ledger sections 143 to 168 use this layout. The files at the top level of
`project5_symmetry/analysis/` are older. They stay in place because the ledger cites their paths.

---

The follow-up design and experiment preparation tools are in [map_dynamics/](map_dynamics/README.md).

[EXPERIMENT_LEDGER.md](EXPERIMENT_LEDGER.md) records every new experiment in this repository, with its
outcome, its failure cause, and the file and line that each number comes from.

The [environment, memory, and behavior report](project5_symmetry/Report/overfolding_study_report.pdf)
combines the theory, animal literature, and reproducible replots of the saved result tables.
See [the study entrypoint](project5_symmetry/README.md#approximate-symmetry-experiment) for regeneration.

The [research program](project5_symmetry/program/PROGRAM.md#current-research-goal-31-october-2026)
studies representation formation, dynamics, memory, and behavior, with animal modeling and
AI applications. Environmental information distribution is one axis within that program.
[Project instructions](AGENTS.md) preserve the research direction and standards of evidence.
Report section 9 develops the information and internal-state axis.

The [active flat-arena study](project5_symmetry/program/PROGRAM.md#active-study-representation-development-through-experience-1-november-2026)
now has a completed 36-instance initialization pilot with full checkpoints, learning curves,
activity fields, and robustness tests. See [results register 10.16](project5_symmetry/RESULTS_AND_IDEAS.md#1016-flat-arena-initialization-and-representation-development-1-november-2026).

## Repository layout

```
project5_symmetry/          the study
  environments/             arenas (SymmetryArena, compartments, topology), trajectory gen,
                            head-direction encodings
  experiments/              training drivers (vmap ensemble)
  analysis/                 read-out scripts (one per result) + the figure generator
  evaluation/metrics.py     sRSA, isotypic power, place-field coherence, ...
  analysis/<study>/         one folder per study since ledger section 143
  Report/                   manuscripts (see the Manuscripts table above)
  Report/data/              every result CSV behind the paper (see its README)
utils/                      the model: pRNN_th (Architectures.py), the cell (thetaRNN.py),
                            checkpoint (de)serialisation, the trajectory data layer
project7_retention/         follow-up: what sets the retention time of room identity
                            (imports project5_symmetry unchanged; see its README)
docs/                       plan for the extension: what_a_predictive_map_keeps.md (science),
                            build_prompts.md (staged build)
map_dynamics/               follow-up package: design and experiment preparation tools
audit/                      ledger_index.py builds the experiment index
tests/                      pytest suite (1,901 tests collected on 8 December 2026)
```

Large data (trained checkpoints, raw trajectory `.npz`) is **not** in the repo; it is kept
locally and gitignored (`*.pt`, `*.npz`, `*.npy`, `*.safetensors`). The run records in `outputs/` are in the repo. The paper's numbers are reproducible from
the committed CSVs, and the checkpoints can be regenerated by the training step below.

---

## Install

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt      # torch, numpy, scipy, scikit-learn, matplotlib,
                                     # minigrid/gymnasium, ripser, pynapple, ...
```

All commands below are run from the repository root, which must be on `PYTHONPATH` (the scripts
add it themselves when run as files).

Third-party code outside `requirements.txt` (commit, licence, where it is used): [docs/REUSE.md](docs/REUSE.md).

---

## Reproduce the paper

### 0. Sanity check

```bash
python3 -m pytest tests/ -q          # pins the ensemble, metrics, and readouts
```

### 1. Train (GPU)

Training uses one batched job per computation graph (`torch.func.stack_module_state` +
`vmap`), so a whole sweep is a single compute-bound run. Trajectories are generated on first use
and cached under `--data-root`.

```bash
# Main sweep: s1/s2/s4 arenas x {full, parity, axis, const} head-direction encodings.
# n=10 for s1/s2, n=8 for s4 (seeds 0-9; s4 uses 0-3,6-9).
python3 project5_symmetry/experiments/run_hd_invariance.py \
    --seeds s1=6 s2=6 s4=4 --out runs/hd_invariance --data-root data/symmetry
python3 project5_symmetry/experiments/run_hd_invariance.py \
    --seeds s1=4 s2=4 s4=4 --seed-offset 6 --out runs/hd_invariance --data-root data/symmetry

# Prediction-horizon control (k = 0,1,3 in the C2 arena):
python3 project5_symmetry/experiments/run_hd_invariance.py \
    --seeds s2=6 --hd-modes full parity axis const --k 0 --out runs/horizon/k0 --data-root data/symmetry
#   ... repeat with --k 1, --k 3 ...

# Noisy-compass robustness (30% +/-90 deg corruption):
python3 project5_symmetry/experiments/run_hd_invariance.py \
    --seeds s2=6 --hd-modes full parity axis const --hd-noise 0.3 --n-steps 30000 \
    --out runs/hd_noisy --data-root data/symmetry

# Compartments (Grieves), initialisation study, and topology arenas, one ensemble:
python3 project5_symmetry/experiments/run_multi.py \
    --groups compartment init kaiming topology --out runs/multi --data-root data
```

Each run writes `runs/.../<condition>/<seed>/ckpt_final.pt` with metadata the analysis reads.

### 2. Analyse (CPU, on the checkpoints) -> CSVs

```bash
D=project5_symmetry/analysis
python3 $D/run_phase_decoding.py --runs runs/hd_invariance --data-root data/symmetry \
    --group c2 --out project5_symmetry/Report/data/phase_full_n10.csv        # Table 2
python3 $D/run_map_quality.py   --runs runs/hd_invariance --out project5_symmetry/Report/data/map_quality_groupB.csv
python3 $D/run_compartments.py  --runs runs/multi/compartment --data-root data/compartment \
    --out project5_symmetry/Report/data/compartments.csv                     # Grieves
python3 $D/field_stats.py       --runs runs/hd_invariance --data-root data/symmetry \
    --out project5_symmetry/Report/data/field_stats.csv --dump field_counts.npz
python3 $D/run_replay.py        --runs runs/horizon/k1 --out project5_symmetry/Report/data/replay_k1.csv
python3 $D/run_sequenceness.py  --runs runs/hd_invariance --out project5_symmetry/Report/data/sequenceness.csv
python3 $D/run_tda.py           --runs runs/multi/topology --data-root data/topology --out tda_topology.csv
python3 $D/rate_maps.py         --runs runs/hd_invariance --conds s1/full s2/full s2/axis s4/const \
    --out rate_maps.npz         # for the place-cell figure
python3 $D/manifold_pc.py       --runs runs/multi/topology --data-root data/topology --out manifold_pc.npz

# --- neuroscience + geometry read-outs (CPU) ---
RD=project5_symmetry/Report/data
python3 $D/remapping.py         --runs runs/hd_invariance --data-root data/symmetry --out $RD/remapping.csv
python3 $D/cell_types.py        --runs runs/hd_invariance --data-root data/symmetry --out $RD/cell_types.csv
python3 $D/prospective.py       --runs runs/horizon/k0 runs/horizon/k1 runs/horizon/k3 runs/hd_invariance \
    --data-root data/symmetry --hd full --out $RD/prospective.csv          # anticipatory-firing null
python3 $D/manifold_robustness.py --runs runs/hd_invariance --data-root data/symmetry --out $RD/manifold_robustness.csv
python3 $D/topology_robustness.py --runs runs/multi/topology --data-root data/topology --out $RD/topology_robustness.csv
python3 $D/diffusion_maps.py    --topo-runs runs/multi/topology --topo-data data/topology \
    --fold-runs runs/hd_invariance --fold-data data/symmetry \
    --out-csv $RD/diffusion_maps.csv --out-fig project5_symmetry/Report/biorxiv/figures/figS_diffusion.pdf
python3 $D/run_compartments4.py --runs runs/multi/compartment4 --data-root data/compartment4 --out $RD/compartments4.csv
```

### 3. Figures

Every figure is generated from the CSVs/npz above, so no numbers are hand-entered.

```bash
python3 project5_symmetry/analysis/make_paper_figures.py \
    --data project5_symmetry/Report/data \
    --figs project5_symmetry/Report/biorxiv/figures
```

(Point `--data` at a directory holding the CSVs plus `rate_maps.npz`, `manifold_pc.npz`,
`field_counts.npz` from step 2 to regenerate the rate-map and manifold panels as well.)

### 4. Build the paper

The current preprint uses pdfLaTeX, BibTeX, and Python's `pypdf`.

```bash
python3 -m pip install pypdf
bash compile_report.sh preprint
```

The build produces `main.pdf`, `supplementary.pdf`, and `main_with_supplement.pdf` in
`project5_symmetry/Report/biorxiv_updated/`. Edit the main source in
`project5_symmetry/Report/elife/main_best.tex` and rebuild.

---

## Results, and the file each traces to

The archived result tables are in [Report/data](project5_symmetry/Report/data/README.md).
A controlled sweep of hidden size or arena size is outside the current manuscript evidence.
Comparisons across the tested recurrent architectures and the annular arena are separate controls.

| Result | Source |
|---|---|
| Half-turn disambiguation in held-out paths and orbits, ten networks per signal | `phase_block_fresh.csv` |
| The 1/\|G\| ceiling (C4 four-way) | `phase_s4_c4.csv` |
| Simulated compartments: translated versus rotated layouts | `compartments.csv` |
| Map forms and folds (sRSA collapses, cross-seed stays high) | `map_quality_groupB.csv` |
| Field count and single-unit rate-map symmetry | `field_stats.csv` |
| Offline replay coverage and sequenceness | `replay_k*.csv`, `sequenceness.csv` |
| Noisy-compass robustness | `phase_noisy.csv` |
| Prediction-horizon sweep | `phase_horizon_k*.csv`, `phase_groupB.csv` |
| Isotypic spectrum (RA vs odd power) | `isotypic_symmetry.csv`, `isotypic_hd.csv` |
| Fold as remapping (population-vector correlation) | `remapping.csv` |
| Cell-type composition (place/border, multi-field) | `cell_types.csv` |
| Nonlinear-decoder control (kNN/MLP) | `phase_nonlinear.csv` |
| Fold not a PCA artefact (PCA/Isomap/t-SNE); diffusion-map geometry | `manifold_robustness.csv`, `diffusion_maps.csv` |
| Topology recovery by embedding (PCA/Isomap/spectral) | `topology_robustness.csv` |
| Lesion dose-response (HD corruption 0.15/0.50/0.70) | `phase_noise*.csv` |
| Four-room Spiers compartments | `compartments4.csv` |

The topology-before-geometry analysis did not reliably recover loop topology (`tda_topology.csv`).

---

## Hardware

Training is a single compute-bound GPU job (measured on an RTX 5090: a 64-model ensemble at
80k steps in ~90 min). A modern 8 GB+ GPU suffices; CPU works for the analysis and figures. The
analysis and figure steps need no GPU.

## References

- Levenstein, Efremov, Eyono, Peyrache, Richards (2024). *Sequential predictive learning is a
  unifying theory for hippocampal representation and replay.* bioRxiv 2024.04.28.591528.
- Grieves, Jenkins, Harland, Wood, Dudchenko (2016). *Place field repetition and spatial
  learning in a multicompartment environment.* Hippocampus 26(1):118-134.
- Stachenfeld, Botvinick, Gershman (2017). *The hippocampus as a predictive map.* Nature
  Neuroscience 20:1643-1653.
