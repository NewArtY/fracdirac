# revision/ — calculations added in version 1.1.0

Scripts, results and figures of the revision of the manuscript "Memory-Induced Geometric Coupling
in the Fractional Dynamics of Laser-Driven Massive Dirac Fermions" (CNSNS-D-26-06311).

Rules followed: the stored data of version 1.0.0 (`data/`, `output/`) are read only; scripts are in
`revision/scripts/`, results in `revision/results/`, figures in `revision/figures/`. The default
scheme is BDF2 convolution quadrature with Richardson extrapolation, the default parameters are
set A of the manuscript (`figures/common.py`).

## Scripts

Run from the repository root, e.g. `python revision/scripts/p2_choi.py`.
Run the whole revision in dependency order with `python run_all.py --revision-only`.
Use `python run_all.py --revision-only --plot-only` to redraw the revised figures from
the shipped results without repeating the calculations.

| Script | Run time | Output in `revision/results/` (or `figures/`) |
|---|---|---|
| `p0_memory_check.py` | 20 s | `P0_memory_check.md`, `.json` — the runs to `omega t = 60` use one integration with the complete history |
| `p1_postprocess.py` | 2 min | `P1_1_surrogate_errors.csv`, `P1_2_gap_law.csv`, `P1_3_weak_field.csv`, `P1_4_ratio_stored.csv`, `P1_4b_ratio_fine_alpha_NEW_RUN.csv`, `P1_5_pulse_tail.csv`, `P1_summary.json` |
| `p2_choi.py` | 5 min | `P2_choi.csv` (minimum over time of the smallest Choi eigenvalue), `P2_choi_summary.json`, `P2_choi_validation.json`, `P2_choi_t0_scaling.csv`, `P2_choi_lambda_min_traces.csv` |
| `p2_choi_mp_check.py` | 1.5 min | `P2_choi_mp_check.csv`, `.json` — the most negative cases recomputed in 40-digit arithmetic (mpmath) |
| `p2b_gauge_covariance.py` | 7 s | `P2b_gauge_covariance.json` — covariant model in rephased bases |
| `p3_scans.py` | 6.5 min | `P3_S1_pulse_duration.csv`, `P3_S2_relaxation.csv`, `P3_S3_memory_time.csv`, `P3_S4_initial_state.csv`, `P3_S5_momentum_offset.csv`, `P3_all.csv`, `P3_summary.json` |
| `p3_figure.py` | 2 s | `figures/FigR1.pdf`, `.png` (Fig. 9 of the manuscript) |
| `p4_figures.py` | 14 s | `figures/Fig1.pdf` … `Fig8.pdf`, `.png` — redrawn from `data/*.csv` |
| `regression_check.py` | 50 s | `regression_check.json` |
| `validate_results.py` | 2 s | `release_validation.json` — checks results and the analytic Markovian rephasing endpoint; exits nonzero on failure |

`_common.py` holds the shared paths and parameter sets.

## Main results

- **History after the pulse.** Fig. 3 and the scan over the observation time are computed in a
  single run from `omega t0 = -15` with the complete memory history; the stored data are reproduced
  to `5e-15`.
- **Markovian surrogate (Table 5).** At `alpha = 0.95`: `Z = 0.011`, `sqrt(Z) = 10.4 %`, relative
  L2 errors 4.2 % (population) and 14.1 % (coherence).
- **Large-gap plateau (Fig. 6a).** The deviation from the adiabatic-limit value follows an
  inverse-square law, fitted exponent −2.01 for `Delta/(hbar omega) >= 11`.
- **Choi matrix (Table 2, test 9).** Minimum over time of the smallest eigenvalue: covariant
  approximately `-1.2e-15` for the covariant model and `-6.5e-15` for N1 in the supplied run.
  Selected early-time checks in 40-digit arithmetic find no negative eigenvalue beyond
  arithmetic precision for the covariant model and real-gauge N1; two selected N2 checks
  retain a negative minimum of approximately `-1.6e-14`. The double-precision N2 minimum
  is approximately `-1.7e-14` and grows with the pulse tail at the lower terminal.
  These finite-grid, sampled checks are numerical evidence, not a proof for all parameters.
- **Gauge covariance (Table 2, test 10).** `4e-14` for three rephasing functions.
- **Robustness (Section 7.8, Fig. 9).** At `a_D = 2` the ratio of the covariant to the N1 residual
  population stays within 2.6–4.0 (`alpha = 0.8`), 2.1–3.1 (0.9) and 1.6–2.7 (0.95) over the scans
  of pulse duration, relaxation times, memory time and momentum offset.

## Working notes

`LOG.md` (what was run, run times, files, numbers), `CHANGES_FLAGGED.md` (no published number
changed), `results/P0_memory_check.md`, `results/P2_table2_test9.md` and `ZENODO_DRAFT.md` are
working notes of the revision, written in Russian.
`LOG.md` records the supplied revision work; execution timings there refer to that run.
`INTEGRATION.md` records subsequent import and release checks in this repository.
