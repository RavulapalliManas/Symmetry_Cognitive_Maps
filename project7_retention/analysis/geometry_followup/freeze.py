#!/usr/bin/env python3
"""Write G/frozen.json: every choice and bar of the geometry follow-up, before any network is scored.
usage: freeze.py --out DIR   (refuses to overwrite)"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))

from project7_retention.analysis.geometry_followup import score as sc          # noqa: E402

FILES = ['project7_retention/analysis/geometry_followup/measures.py',
         'project7_retention/analysis/geometry_followup/score.py',
         'project7_retention/analysis/geometry_followup/freeze.py',
         'project7_retention/analysis/geometry_g3.py', 'project7_retention/analysis/symmetry_part1.py',
         'project7_retention/analysis/scenes_ed.py', 'project7_retention/rodent.py']

CHOICES = {
    'common': {
        'unit': 'the network; mean and 95% t interval over networks; trained minus step 0 paired by seed (same seed, same world)',
        'networks': 'train.py runs in ~/symm/results/project7/gpu_mirror_*/runs/*, seeds 20-24, matched by (spec_hash, world tag) to the prediction file (geometry_g3.match_runs); trained = ckpt_final.pt, step 0 = ckpt_0.pt',
        'collection': 'geometry_g3.collect_trained on held-out paths of the training policy, n_paths = geometry_g3.n_paths_for(world); per-state mean hidden state; states with fewer than 10 visits dropped (geometry_g3.MIN_VISITS)',
        'oracle_distances': 'geometry_g3.world_distances_subset on a fixed subset of at most 1,500 states (geometry_g3.subset_states), caches reused from earlier runs when the spec_hash matches',
        'pre_scoring_checks': 'tests/project7_retention/test_geometry_followup.py (22 known-answer tests, all passed 24 Nov 2026) and one smoke check on g1_barrier_18 seed 20, trained and step 0: the partial pred_k5|view,euclid,geodesic,sr and every field measure equal the stored fig5 parts to 1e-12',
        'known_deviation': 'that smoke check computed the G7 readout of that one network and did not print it',
    },
    'G7': {
        'registered': 'predictions/G7.json primary_measure, applied as written',
        'readout': 'per network, ridge readout of geodesic goal distance (4-connected cell geodesic, geometry_g3.cell_graph) from the per-state mean hidden state; 20 goal cells drawn without replacement with default_rng(0) from the sorted unique floor cells (all cells if fewer); R^2 per goal on held-out states, mean over goals',
        'folds': '5 folds over cells (all headings of a cell in one fold), cells shuffled with default_rng(0); features standardised with train-fold mean and sd; ridge penalty alpha = 100 on standardised features (primary); alpha 10 and 1000 reported as sensitivity only; R^2 = 1 - SSE/SST pooled over held-out states with a finite target',
        'shuffled_readout_control': 'rows of the code permuted over states with default_rng(1), same readout; reported as r2_shuffled',
        'partial': "geometry_g3.network_partials key 'pred_agg5|controls': partial Spearman of the network's Euclidean distance with D_5 given Euclidean, geodesic and visual similarity (400,000 pairs at most, seed 0)",
        'population': 'Y1 (square arenas, 90 networks; the 85 hexagonal-lattice networks are excluded because the 4-connected geodesic is wrong on a hexagonal lattice), Y2, G1, G2, G3 originals, G4 (all ten tags), G5; plus the 230 earlier networks of geometry_20261120 from their stored codes (trained only, no step 0 exists). Y4, Y5b, Y6, G6 networks are not scored: their worlds are not cell layouts with the G3 machinery',
        'registered_number': 'Spearman rho across all trained networks between the alpha-100 R^2 and the partial; interval: 2,000 resamples of whole world conditions (tag) with default_rng(0), percentile 95%',
        'within_family': 'the same Spearman inside each world family (arena, rooms, box, irregular, maze_tree, maze_loops, lee_shapes, mirror, rectangle, annulus, as labelled by the layout family; the 230 earlier networks are labelled rooms or arena), reported for families with at least 15 networks',
        'survival_bar': 'the registered correlation survives only if all four hold: (A) trained rho > 0 and the condition-cluster interval excludes 0; (B) rho > 0 in at least two thirds of the families with at least 15 networks; (C) the same correlation with the shuffled-readout R^2 has an interval that includes 0 or lies below the trained interval; (D) the step-0 rho is smaller than the trained rho. If (A) holds and (B), (C) or (D) fails, the correlation is reported as present and not attributable to learned geometry',
        'also_reported': 'step-0 rho; trained minus step 0 for R^2 and partial per world condition (paired by seed); rho of R^2 with the visual-similarity partial and with the alpha 10 and 1000 R^2 as sensitivity',
    },
    'G4': {
        'registered': 'predictions/G4.json primary_measure: per network median field area against the vision autocorrelation length along random-walk paths of its world',
        'field_area': "geometry_g3.field_measures median_field_area (spatially tuned units, Skaggs information > 0.3, field = half-peak connected region of at least 3 cells), computed on the network's per-cell rate maps",
        'autocorrelation_length': 'geometry_followup.measures.autocorr_length on 200 held-out random-walk paths of 200 steps (bridge.paths, HELDOUT_STREAM) of the mean vision channel: spatial correlation of the view at pairs of steps with equal heading, lags 1-150, binned by rounded displacement in cells (bins up to 60 with at least 30 pairs); the length is the first bin where the correlation falls below 1/e, interpolated linearly. Primary unit: cells. Secondary: temporal length in steps, all headings',
        'primary_statistic': 'Spearman rho between median_field_area and the length in cells across the 30 fixed-time trained networks (6 worlds x 5 seeds); and across the 6 world means with the exact permutation p (720 orderings, one-sided). The 20 time-scaled networks are reported separately. Step 0 beside it; paired trained minus step 0 per network',
        'arena_size_alternative': 'rho of field area with world side length and with the number of cells, and rho between length and side, reported next to the primary; if rho(length, side) >= 0.9 over the 6 worlds the report states that the two cannot be told apart',
        'survival_bar': 'supports the registered direction only if all hold: world-level rho of the trained networks >= 0.8 (n = 6 worlds; one-sided exact p is reported, p < 0.05 needs a near-perfect order); the sign of the within-family rho (arena 3 worlds, rooms 3 worlds) is positive in both families; the trained world-level rho exceeds the step-0 rho. Any failure is reported as not supported',
    },
    'G1': {
        'networks': 'the 30 G1 networks and the 30 N3a g1 networks, trained and step 0, with geometry_g3.field_measures exactly as figure 5: median log2 elongation (row extent / column extent of the largest field), fraction of units with a field on both sides of the barrier',
        'codes': 'predictive-distance code: the 5-step predicted mean observation P^5 O over all state channels, noise-free (geometry_g3.synthetic_codes with SYN_NOISE = 0, key predictive; one value per world), and its random 500-unit tanh embedding (key predictive_tanh, 5 draws, seeds 20-24); BVC code: geometry_g3.bvc_code, 200 cells, seeds 20-24; rate maps from each code with uniform occupancy over states; the same field_measures call with the same barrier box as the networks',
        'comparisons': 'a2 - a1, a4 - a1, b2 - a1 (median log2 elongation) and barrier - open (second-field fraction), paired by seed or draw; per-code and per-network mean and 95% t interval; the registered direction is positive for a4 - a1 and for barrier - open; a network or code passes when the interval excludes 0 on the positive side',
    },
    'G2': {
        'registered': 'predictions/G2.json primary_measure',
        'matrix': '90 x 90 (shape, partition) population-vector correlation: per partition and aligned position (6 x 6 per partition) the Pearson correlation over features of the per-cell mean vector (mean over headings, visit-weighted for networks, unweighted for models), averaged over aligned positions; blocked partitions NaN; Spearman between the off-diagonal upper triangles over entries finite in both',
        'models': 'predictive d_5 features (P^5 O, all state channels); allocentric BVC (geometry_g3.bvc_code, 200 cells, 5 draws seeds 20-24, rho averaged over draws); successor representation rows (gamma 0.8, per closed room, columns folded to the local 19 x 19 cell grid, summed over headings)',
        'primary': 'per network: rho(network, predictive d_5) minus the larger of rho(network, BVC) and rho(network, SR); mean and 95% t over 5 networks; trained and step 0; positive with an interval above 0 means the registered direction',
        'secondary': 'the same restricted to partition pairs from different shapes',
        'missing': 'the CA1 matrices of Lee et al. 2025 are not loaded (Zenodo 13993254); no comparison with animals is made',
    },
    'N3a': {
        'rows': 'Y1 square-arena rows (17 N3a rows; n3_Y1_s4_full has no N3a network and is taken from the same world in N1, n1_arena_s4_natural_rodent), Y2 (3), G1 (6), each beside its source networks, trained and step 0',
        'measures': 'Y1: symmetry_part1.measure_network F_q and off-quotient mass, pass rule of symmetry_part1.registered_y1; Y2: partner_map gap (fitted R^2 minus identity R^2), eigenvalues near -1, rule symmetry_part1.y2_pass with symmetry_part1.Y2_KIND; G1: the field measures above',
    },
    'N1_N1b': {
        'measure': 'scenes_ed.decode on 200 held-out paths (position_acc, twin_confusion in the rooms, orbit_acc in the arena), trained and step 0; both policies; headline: the rooms arm (twin_confusion and position_acc); arena values measure the view and are labelled so',
        'direction': 'natural > white > random_cells on rooms position decoding, per policy; paired by seed',
        'policy_check': 'scenes_ed.check_policy_kernel: a rodent network whose training rodent.py hash differs from the file now is not scored and is counted as an error row',
    },
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    out = Path(a.out).expanduser()
    pop = sc.scored_population()
    fz = dict(written_utc=sc.now(), purpose='EXPERIMENT_LEDGER.md section 40 workstream G; frozen before any network is scored by this workstream',
              code_sha256={f: sc.sha(REPO / f) for f in FILES},
              population_counts=sc.pop_counts(pop), n_population_trained=len(pop), choices=CHOICES)
    out.mkdir(parents=True, exist_ok=True)
    with (out / 'frozen.json').open('x') as f:
        f.write(json.dumps(fz, indent=1))
    print(json.dumps(dict(counts=fz['population_counts'], n=len(pop), utc=fz['written_utc']), indent=1))


if __name__ == '__main__':
    main()
