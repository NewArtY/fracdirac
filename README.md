# fracdirac — code and data for "Memory-Induced Geometric Coupling in the Fractional Dynamics of Laser-Driven Massive Dirac Fermions"

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.23111002.svg)](https://doi.org/10.5281/zenodo.23111002)

Authors of the manuscript: N. S. Akintsov, A. P. Nevecheria, S. N. Andreev, Q.-H. Qin.

This repository contains the solvers, verification checks, analysis and figure scripts,
and their numerical results for the original manuscript and its revision (v1.1.0).
The default `python run_all.py` runs both calculation pipelines sequentially.

**Version 1.1.0** accompanies the revised manuscript (CNSNS-D-26-06311). The library, scripts,
data and figures of version 1.0.0 are unchanged; the new material is one library module,
`fracdirac/channel.py`, and the folder `revision/` (see "Revision 1.1.0" below).

## Contents

| Path | Purpose |
|---|---|
| `fracdirac/model.py` | dimensionless laser-driven massive Dirac model: pulse, kinematics, Bloch generators in the fixed and instantaneous bases |
| `fracdirac/solvers.py` | Caputo time stepping (L1 and second-order BDF2 convolution quadrature) for the fixed-basis (covariant) model and the reduced models N1 and N2; explicit two-time (covariant) scheme; rephased N1; scalar adiabatic-limit equation; Markovian reference |
| `fracdirac/mittag_leffler.py` | Mittag-Leffler function and exact constant-generator solution (reference values) |
| `fracdirac/style.py` | Matplotlib style shared by the figures |
| `tests/verification.py` | verification suite, tests 1–8 of the verification table of the manuscript → `data/verification.json` |
| `analysis/tables.py` | momentum-integrated excitation, Markovian surrogate fits, sensitivity to the memory time and to the observation time, gauge dependence of N1, residual populations versus the fractional order → `data/tables.json` |
| `figures/fig1_kinematics.py` … `fig8_fringes.py` | one script per figure: computes the data, writes `data/figN_*.csv` and `data/figN_*_meta.json`, draws `output/FigN.pdf` and `output/FigN.png` |
| `figures/graphical_abstract.py` | graphical abstract (uses `data/fig6_adiabatic_gap.csv`) |
| `figures/common.py` | parameter sets A and B, grids, helpers |
| `data/` | data produced by the scripts (CSV, JSON), as used in the manuscript |
| `output/` | figures and run logs |
| `run_all.py` | runs the original calculations and the revision in dependency order; supports `--revision-only`, `--baseline-only`, `--plot-only`, and `--list` |
| `revision/` | added calculations, numerical checks, results and revised figures (see below) |
| `fracdirac/channel.py` | *(new in 1.1.0)* solvers for arbitrary initial states and thermal equilibrium, affine dynamical map and its Choi matrix, covariant model in a rephased basis |
| `revision/` | *(new in 1.1.0)* scripts, results and figures of the revision; see `revision/README.md` |

Dependencies between scripts: `figures/fig6_adiabatic.py` reads the surrogate dephasing time
from `data/tables.json` (run `analysis/tables.py` first); `figures/graphical_abstract.py` reads
`data/fig6_adiabatic_gap.csv`. `run_all.py` respects this order.

## Model

Dimensionless variables: time `x = omega t`, kinetic momentum `q = v_F Pi_k / Delta = sinh(theta)`,
`q(x) = kappa + a_D exp(-x^2 / 2 s_p^2) cos(x + phi)`. Fixed-basis Bloch equation

    tau_m^(alpha-1) D^alpha s = B(x) s + b(x),
    B s = Omega x s - (s.h)h / T1 - (s - (s.h)h) / T2,   b = -h / T1,
    Omega = 2 g (q, 0, 1),   h = (q, 0, 1) / sqrt(1 + q^2),   g = Delta / (hbar omega).

Models (`fracdirac.solvers.population(model, ...)`):

| name | manuscript | description |
|---|---|---|
| `fixed` | fixed-basis model (Section 3) | Caputo equation in the fixed pseudospin basis |
| `covariant` | covariant model (Section 4) and its discretization (Section 6) | the same dynamics in the instantaneous basis with the explicit two-time transporter |
| `naive` | reduced model N1 | Caputo derivative in the instantaneous basis plus the local connection |
| `notransport` | reduced model N2 | covariant integrand with the transporter replaced by the identity |

Further solvers: `solve_naive_gauge` (N1 with rephased eigenvectors), `solve_adiabatic` and
`adiabatic_first_order` (scalar adiabatic-limit equation and its first-order solution),
`solve_markov` (alpha = 1).

## Revision 1.1.0

The folder `revision/` holds the calculations added in the revision of the manuscript. Nothing in
`data/` or `output/` is modified by them; `revision/results/regression_check.json` records that the
numbers of version 1.0.0 are reproduced to rounding accuracy.
The revised Figs. 1–8 are in `revision/figures/`; Fig. 9 is named `FigR1.pdf`/`.png`.
The files in `output/` retain the original presentation. The revision includes numerical
Choi checks at the sampled parameters; these are not a general proof of complete positivity.
The 40-digit checks cover four selected cases over early-time windows, with N1 in the real gauge.

| Script (`revision/scripts/`) | Content | Manuscript |
|---|---|---|
| `p0_memory_check.py` | the runs continued beyond the pulse keep the complete memory history from the lower terminal | Fig. 3, Section 7.3 |
| `p1_postprocess.py` | separate relative errors of the Markovian surrogate, inverse-square fit of the approach to the large-gap plateau, absolute weak-field populations, pulse tail at the lower terminal | Table 5, Fig. 6(a), Sections 3.2, 7.3, 7.4, 7.7 |
| `p2_choi.py`, `p2_choi_mp_check.py` | Choi matrix of the dynamical map of the covariant, N1 and N2 models; check in 40-digit arithmetic | Table 2 (test 9), Section 6.3, Appendix D |
| `p2b_gauge_covariance.py` | covariant model integrated in rephased bases with the rephased transporter | Table 2 (test 10), Section 4.3 |
| `p3_scans.py`, `p3_figure.py` | robustness scans over pulse duration, relaxation times, memory time, initial thermal state and momentum offset | Section 7.8, Fig. 9 |
| `p4_figures.py` | Figs. 1–8 redrawn from the stored data of version 1.0.0 (larger labels, line styles, inset of Fig. 6a) | Figs. 1–8 |
| `regression_check.py` | `fracdirac.channel` against the solvers of version 1.0.0 and against the stored numbers | — |
| `validate_results.py` | fail-on-error checks of the revision outputs and an analytic Markovian rephasing reference | — |

    python revision/scripts/p2_choi.py        # about 5 minutes
    python revision/scripts/p3_scans.py       # about 7 minutes
    python revision/scripts/p4_figures.py     # redraws Figs. 1-8 from data/*.csv

## Requirements

Python ≥ 3.10 with the packages in `requirements.txt` (version 1.0.0 was tested with Python 3.14.3,
NumPy 2.4.2, SciPy 1.18.1, pandas 3.0.5, Matplotlib 3.11.1, mpmath 1.3.0; the revision scripts were
run with Python 3.14, NumPy 2.5.5 and SciPy 1.18.1).
The release-integration validation environment is recorded in
`revision/results/release_validation.json`.

    pip install -r requirements.txt

## Usage

    python run_all.py               # original calculations, then the full revision
    python run_all.py --revision-only  # revision only, using the shipped data/ (about 20–30 min)
    python run_all.py --baseline-only  # original v1.0.0 calculations only (about 45 min)
    python tests/verification.py    # verification suite only
    python figures/fig4_models.py   # one figure: compute + plot
    python figures/fig4_models.py --plot-only   # redraw from the stored CSV
    python run_all.py --plot-only   # redraw original and revised figures; no solver runs
    python run_all.py --revision-only --plot-only  # redraw revised figures only
    python run_all.py --list        # show execution order without running it

Run times depend on the machine. Jobs run sequentially. Revision logs are written to
`revision/logs/` (ignored by Git); calculated results in `revision/results/` remain tracked.
The runner stops on subprocess errors, failed regression checks or failed final validation.
Unlike the v1.0.0 runner, `--plot-only` does not recalculate tests or tables.

All calculations are deterministic (no random numbers). Double precision is used except for
the explicitly identified 40-digit checks in `p2_choi_mp_check.py`. Numerical results should
agree within tolerances across platforms; timings and PDF metadata may differ.

## Numerical parameters

Set A (Figs. 1–6 and the tables): `omega tau_p = 3`, `Delta/(hbar omega) = 1.5`, `omega T1 = 40`,
`omega T2 = 20`, `omega tau_m = 1`, `k = 0`, `phi = 0`; `omega t` from −15 to 16; 6200 steps.
Set B (Figs. 7–8): `omega tau_p = 3.7`, `Delta/(hbar omega) = 0.65`, `hbar v_F k/Delta = 0.35`,
`omega T1 = 80`, `omega T2 = 45`, `omega tau_m = 1`; `omega t` from −18 to 16; 3400 steps.
Zero temperature (`w_eq = -1`) everywhere, except for the thermal initial states of the robustness
scan S4 in `revision/`. Tabulated values and the maps of Figs. 5 and 7 are
Richardson-extrapolated in the time step (N and N/2 steps); error estimates are recorded in the
`*_meta.json` files and in `data/verification.json` (test 3).

## Citation

Please cite the archived release and the article itself. Version 1.0.0, used in the original
submission, is archived on Zenodo: https://doi.org/10.5281/zenodo.23111003. Version 1.1.0 accompanies
the revised article; its version-specific DOI is pending publication.
All versions: https://doi.org/10.5281/zenodo.23111002. Citation metadata are in `CITATION.cff`; the
Zenodo record is described by `.zenodo.json`.
Until the new DOI is assigned, `CITATION.cff` points to the concept DOI; it must not be
interpreted as the version-specific DOI of v1.1.0. Release preparation notes are in
`revision/ZENODO_DRAFT.md`; GitHub release text is in `RELEASE_NOTES.md`.

## Licence

Code: MIT licence (see `LICENSE`). Data and figures (folders `data/`, `output/`, `revision/results/`
and `revision/figures/`): CC BY 4.0.
