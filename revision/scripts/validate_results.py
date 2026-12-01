"""Check revision results and the Markovian rephasing endpoint; fail on errors.

These checks validate the sampled calculations, not complete positivity for all
parameters or a continuum-limit theorem. Run the revision pipeline first.
"""
from _common import *  # noqa: F401,F403
import platform
import importlib.metadata
import pandas as pd
from fracdirac import __version__
from fracdirac import channel as ch


def main():
    checks = {}

    def check(name, condition):
        checks[name] = bool(condition)

    def read(name):
        return json.loads((RES / name).read_text(encoding="utf-8"))

    reg = read("regression_check.json")
    check("regression", reg["passed"] and np.isfinite(reg["worst"]) and reg["worst"] < 1e-10)
    p0 = read("P0_memory_check.json")
    check("history_reproduction", all(
        r["max_abs_diff_n_c_vs_stored_fig3"] < 1e-10
        and r["max_abs_diff_prefix_vs_run_to_16"] < 1e-10 for r in p0["fig3"].values()))
    check("observation_times", all(r["max_abs_diff_vs_stored"] < 1e-10
                                  for r in p0["tobs_scan_alpha0.8"].values()))
    val = read("P2_choi_validation.json")
    check("choi_identity", np.allclose(val["identity_channel_eigenvalues"], [0, 0, 0, 1], atol=1e-14, rtol=0))
    check("choi_transposition", abs(val["transposition_min_eigenvalue (non-CP reference, expected -1/2)"] + 0.5) < 1e-14)
    check("choi_depolarizing", np.allclose(val["completely_depolarizing_eigenvalues (expected 1/4)"], 0.25, atol=1e-14, rtol=0))
    check("map_affinity", all(v < 1e-10 for k, v in val.items() if k.startswith("affinity_defect")))
    choi = read("P2_choi_summary.json")
    check("choi_trace", choi["max_abs_trace_minus_1"] < 1e-12)
    check("cov_N1_sampled_choi_roundoff", choi["cov_bdf2_min"] > -1e-10 and choi["N1_bdf2_min_all_gauges"] > -1e-10)
    mp = read("P2_choi_mp_check.json")
    check("N2_negative_in_selected_high_precision_cases", all(mp[k]["min_lambda_min_mpmath"] < -1e-15 for k in ("A", "B")))
    check("cov_N1_selected_high_precision_windows", all(mp[k]["min_lambda_min_mpmath"] > -1e-35 for k in ("C", "D")))
    gauge = read("P2b_gauge_covariance.json")
    check("gauge_covariance", gauge["worst_defect_covariant"] < 1e-10)
    df = pd.read_csv(RES / "P3_all.csv")
    check("robustness_grid", len(df) == 240 and df["scan"].nunique() == 5)
    check("robustness_finite", np.isfinite(df.select_dtypes(include="number").to_numpy()).all())
    check("robustness_bloch_norm", df.max_bloch_norm.max() <= 1 + 1e-10)

    # Independent analytic constant-generator reference, with nonzero coherence.
    prm = md.Params(a_D=0.0, **SET_A)
    s0 = np.array([0.4, 0.2, -0.3])
    errors = {}
    for fraction in (0.0, 0.5, 1.0):
        x, st = ch.solve("naive", 1.0, prm, 0.0, 2.0, 200, s0=s0,
                         gauge_fraction=fraction)
        coherence = (s0[0] + 1j * s0[1]) * np.exp(
            (-1 / prm.T2 + 2j * prm.g * (1 - fraction)) * x)
        ref = np.column_stack([coherence.real, coherence.imag,
                               -1 + (s0[2] + 1) * np.exp(-x / prm.T1)])
        errors[str(fraction)] = float(np.max(np.abs(st[:, 0] - ref)))
    check("markov_rephasing_analytic", max(errors.values()) < 1e-9)
    out = dict(passed=all(checks.values()), software_version=__version__, checks=checks,
               markov_rephasing_max_abs_error=errors,
               environment=dict(python=platform.python_version(), platform=platform.platform(),
                                packages={p: importlib.metadata.version(p) for p in
                                          ("numpy", "scipy", "pandas", "matplotlib", "mpmath", "pillow")}))
    write_json(RES / "release_validation.json", out)
    print(json.dumps(out, indent=2))
    if not out["passed"]:
        raise SystemExit("Failed checks: " + ", ".join(k for k, v in checks.items() if not v))


if __name__ == "__main__":
    main()
