# v1.1.0 release integration

Prepared on 2026-12-02 from the author-supplied archive
`fracdirac v1.1.0 — код и результаты ревизии.zip`.
Archive SHA-256: `7482b575fc61ede22c92461104cc070fd4b56a42c80afdad72c634df486fee84`.
Repository base: `5cf1438` on `master`. The worktree was clean before import.

## Imported content

The supplied archive adds `fracdirac/channel.py`, revision scripts, calculation results,
revised Figs. 1–8 and FigR1 (Fig. 9), and updates README/citation/Zenodo metadata.
The original `data/` and `output/` files, model, solvers and original verification script
are retained byte for byte. Incoming files were inspected and imported without replacing
`.git`, the local virtual environment or IDE settings.

## Integration changes

- Set the Python package version to 1.1.0, matching CFF and Zenodo metadata.
- Added sequential execution of the revision to `run_all.py`; `--revision-only` and
  `--baseline-only` select a pipeline, `--plot-only` now performs no solver calculations,
  and `--list` previews the job order.
- Added failure exit status to the regression check and a final results validator.
- Corrected `channel.solve('naive', 1.0, ..., gauge_fraction=...)`: the returned Bloch
  vector now uses the requested rephased basis. An analytic constant-generator check
  with a nonzero initial coherence covers fractions 0, 0.5 and 1. This path is not used
  in the supplied fractional tables, so the correction does not alter those results.
- Extended Git attributes and exclusions for revision results/figures and local logs.
- Removed the unconfirmed release date from CFF. Kept the concept DOI temporarily,
  explicitly distinguished from both the v1.0.0 DOI and the pending v1.1.0 DOI.
- Corrected publication instructions: no commit, tag, push or Zenodo draft was created
  during this integration. Added release text and clarified the scope of Choi checks.

## Validation

`python run_all.py --revision-only` completed successfully (all 10 scripts, approximately
22 minutes). All 16 final checks passed. The 240-point robustness table and all revised
figures were regenerated; Fig. 6 and FigR1 were also visually inspected.

All 16 revision CSV files and the supplied JSON results were compared with the incoming
archive. Excluding timings and locations of near-roundoff Choi minima, the maximum CSV
absolute difference was 7.2e-12 (a derived population ratio). The selected 40-digit Choi
minima agreed at relative tolerance 1e-9 with absolute tolerance 1e-30. In double precision,
some near-zero minima occur at slightly different time-grid points; for example the N2
minimum occurs at -14.710 rather than -14.705. This does not change its reported magnitude
or the high-precision result.

The recomputed original table reference values in the regression test matched exactly
in this environment. The largest difference between the generalized and original solver
APIs was 4.1e-11 in the independently integrated Markovian case (threshold 1e-10).
Gauge-covariance defect: 4.4e-14 or less. Analytic Markovian rephasing error: 1.0e-11 or less.

Citation metadata passed the official CFF 1.2.0 JSON schema; the author names, ORCIDs,
affiliations, version and licences were checked for agreement across metadata files.
Git whitespace checks and Python syntax checks passed. Git attributes preserve LF text,
binary figures and generated scientific outputs; environments, IDE files and local
revision logs are excluded.

The ZIP was extracted into an isolated directory. The results validator and analytic
Markovian rephasing test also passed there using the existing PyCharm environment:
Python 3.13.3, NumPy 2.5.3, SciPy 1.18.1, pandas 3.0.6, Matplotlib 3.11.2, mpmath 1.4.1
and Pillow 12.3.0. This was a validation/smoke check, not a second full numerical rerun.
The final ZIP contains 138 files, with ASCII paths, UTF-8/LF text and standard Unix file
permissions. ZIP CRC checks and byte comparisons against the working tree passed;
53 baseline data/output/reference-source files match the incoming archive byte for byte.

`revision/results/release_validation.json` records the numerical checks and environment.
The original v1.0.0 pipeline is unchanged and was not rerun in full during this update;
the revision regression test recomputes selected original reference values.
The numerical run is on Windows. Paths, UTF-8/LF text and ZIP packaging are prepared for
Windows/Linux use; this does not constitute a separate Linux runtime test.

The Choi scans cover finite parameter grids and times. The 40-digit calculations cover
four selected early-time cases, including real-gauge N1. They do not establish complete
positivity for every parameter choice or a general continuum-limit theorem.
