# fracdirac v1.1.0 — code and results for the revised manuscript

This release accompanies the revision of *Memory-Induced Geometric Coupling in the
Fractional Dynamics of Laser-Driven Massive Dirac Fermions*.

- Added `fracdirac/channel.py` for arbitrary initial Bloch vectors, thermal equilibrium,
  affine dynamical maps, Choi matrices and covariant dynamics in rephased bases.
- Added memory-history and regression checks, separate Markovian-surrogate error metrics,
  an inverse-square large-gap fit, and a refined fractional-order scan.
- Added numerical Choi-matrix tests, selected 40-digit checks and gauge-covariance checks.
- Added robustness scans over pulse duration, relaxation times, memory time, initial
  thermal state and momentum offset, with Fig. 9 (`revision/figures/FigR1`).
- Redrew Figs. 1–8 with larger labels, distinguishable line styles and a new Fig. 6 inset.
- Integrated the revision into `run_all.py`, with separate baseline/revision and plotting
  modes, fail-on-error validation, and Git rules for the new scientific outputs.
- Corrected the new channel API at alpha = 1: N1 now returns the requested rephased Bloch
  vector. This correction does not change the supplied revision tables.

The original solvers, numerical data and figures of v1.0.0 remain available unchanged in
`fracdirac/solvers.py`, `data/` and `output/`. Revised figures are in `revision/figures/`.
Choi positivity statements are limited to the sampled parameters, grids and time windows.

Reproduce the revision: `python run_all.py --revision-only`.
Reproduce both pipelines: `python run_all.py`.
See `revision/INTEGRATION.md` for the release verification record.

Code: MIT. Data and figures: CC BY 4.0.
All versions: https://doi.org/10.5281/zenodo.23111002.
The version-specific DOI of v1.1.0 will be assigned on Zenodo; v1.0.0 remains archived at
https://doi.org/10.5281/zenodo.23111003.
