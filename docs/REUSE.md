# Reused third-party code

This log records third-party code that the repository runs or that was checked for reuse. Python packages
installed from `requirements.txt` are not listed. The machine-readable copy of the 2026-11-21 entries is
`cpu-angad:~/symm/results/project7/competitors_20261121/reuse.json`.

| Package or repository | Commit or version | Licence | Where it is used | Date checked |
|---|---|---|---|---|
| [vicariousinc/naturecomm_cscg](https://github.com/vicariousinc/naturecomm_cscg) (George et al. 2021, CSCG) | `66c81ea061314d85dd305cfc7deced5b573296dd`; `chmm_actions.py` sha256 `27d7bf4aa2c4466b719a54730abfb971267f08f1293785a5a744d4f51e9cf0bd` | MIT | `project7_retention/models/cscg_adapter.py`; cloned into `~/symm/venv/src/naturecomm_cscg` and put on the venv path by `naturecomm_cscg.pth` | 2026-11-21 |
| [google-deepmind/space_is_a_latent_sequence](https://github.com/google-deepmind/space_is_a_latent_sequence) (Raju et al. 2024, CSCG) | `65a6a2a3b18655304580220395f85860d02217a8` | Apache-2.0 | Not used: it pins jax 0.6.1 and numpy 2.2.5, and JAX is not in `~/symm/venv` | 2026-11-21 |
| [HoniSanders/Sanders-et-al-2020-Elife](https://github.com/HoniSanders/Sanders-et-al-2020-Elife) (hidden-state inference) | `8accdd80d1fe1857f5f6f9c2956c354aae7866fb` | MIT | Not used: `project7_retention/pomdp/oracle.py` is the Bayes-optimal hidden-state observer of each world | 2026-11-21 |
| [RatInABox](https://github.com/RatInABox-Lab/RatInABox) | 1.15.3 | MIT | `project7_retention/rodent.py` (motion model). `BoundaryVectorCells` not used: no geometry world is in the competitor comparison | 2026-11-21 |

The naturecomm_cscg licence was read from the cloned `LICENSE` at the commit above. The other three licences
were read through the GitHub API. The submodule `circstat/pycircstat` of the Sanders repository was not checked.
