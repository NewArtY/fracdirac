"""P3 -- robustness of the model comparison over parameter space (new Section 7.8).

One parameter of set A is varied at a time; for every point the residual population of the
covariant model, of N1 and of N2 is computed for alpha in {0.8, 0.9, 0.95} (and alpha = 1),
Richardson-extrapolated in the time step (N and N/2 steps, omega dt = 0.005), exactly as for
the tables of the manuscript. Every scan is run for a_D in {0.5, 1, 2, 3} (vectorized).

  S1  pulse duration        omega tau_p in {2, 3, 5, 8}; the time window is scaled with the
                            pulse, omega t_0 = -5 omega tau_p, omega t_obs = 5 omega tau_p + 1
                            (set A: -15, 16)
  S2  relaxation            omega T2 in {5, 10, 20, 40}, omega T1 = 2 omega T2
  S3  memory time           omega tau_m in {0.25, 0.5, 1, 2, 4}
  S4  initial state         thermal state, Eq. (14): |w_eq| at the gap edge in {1, 0.9, 0.7}
  S5  momentum offset       hbar v_F k / Delta in {0, 0.35, 0.7, 1.0}

Output: revision/results/P3_S*.csv, P3_all.csv, P3_summary.json; figure revision/figures/FigR1
"""
from _common import *  # noqa: F401,F403
import pandas as pd
from fracdirac import channel as ch

ALPHAS = (0.8, 0.9, 0.95)
A_D = np.array([0.5, 1.0, 2.0, 3.0])
DT = 0.005
SCANS = {
    "S1_pulse_duration": ("omega_tau_p", [2.0, 3.0, 5.0, 8.0]),
    "S2_relaxation": ("omega_T2", [5.0, 10.0, 20.0, 40.0]),
    "S3_memory_time": ("omega_tau_m", [0.25, 0.5, 1.0, 2.0, 4.0]),
    "S4_initial_state": ("w_gap", [1.0, 0.9, 0.7]),
    "S5_momentum_offset": ("kappa", [0.0, 0.35, 0.7, 1.0]),
}


def point(name, val):
    """Parameter set, time window and temperature of one scan point."""
    st, xr, w_gap, kap = dict(SET_A), XA, 1.0, 0.0
    if name == "omega_tau_p":
        st["s_p"] = val
        xr = (-5.0 * val, 5.0 * val + 1.0)
    elif name == "omega_T2":
        st["T2"], st["T1"] = val, 2.0 * val
    elif name == "omega_tau_m":
        st["tau_m"] = val
    elif name == "w_gap":
        w_gap = val
    elif name == "kappa":
        kap = val
    return md.Params(a_D=A_D, kappa=kap, **st), xr, w_gap


def nres(model, alpha, prm, xr, N, w_gap):
    _, St = ch.solve(model, alpha, prm, xr[0], xr[1], N, w_gap=w_gap)
    return 0.5 * (1.0 + St[-1, :, 2]), float(np.linalg.norm(St, axis=-1).max())


def main():
    t_all, rows, timing = time.time(), [], {}
    for scan, (name, vals) in SCANS.items():
        t_scan = time.time()
        for val in vals:
            prm, xr, w_gap = point(name, val)
            N = int(round((xr[1] - xr[0]) / DT))
            n_eq = 0.5 * (1.0 + ch.w_eq_of_x(xr[1], prm, w_gap))       # thermal background
            nm, _ = nres("fixed", 1.0, prm, xr, N // 10, w_gap)
            for al in ALPHAS:
                r, err, nrm = {}, 0.0, 0.0
                for m, tag in MODELS:
                    a, n1 = nres(m, al, prm, xr, N, w_gap)
                    b, n2 = nres(m, al, prm, xr, N // 2, w_gap)
                    r[tag] = (4.0 * a - b) / 3.0
                    err, nrm = max(err, float(np.abs(a - b).max() / 3.0)), max(nrm, n1, n2)
                for p, aD in enumerate(A_D):
                    rows.append(dict(
                        scan=scan, parameter=name, value=val, a_D=aD, alpha=al,
                        omega_t0=xr[0], omega_t_obs=xr[1], N=N,
                        n_markov=nm[p], n_cov=r["cov"][p], n_N1=r["N1"][p], n_N2=r["N2"][p],
                        ratio_cov_N1=r["cov"][p] / r["N1"][p], ratio_cov_N2=r["cov"][p] / r["N2"][p],
                        n_eq_at_t_obs=n_eq[p],
                        excess_cov=r["cov"][p] - n_eq[p], excess_N1=r["N1"][p] - n_eq[p],
                        excess_N2=r["N2"][p] - n_eq[p],
                        excess_ratio_cov_N1=(r["cov"][p] - n_eq[p]) / (r["N1"][p] - n_eq[p]),
                        excess_ratio_cov_N2=(r["cov"][p] - n_eq[p]) / (r["N2"][p] - n_eq[p]),
                        max_error_estimate_before_extrapolation=err, max_bloch_norm=nrm))
            print(f"{scan} {name}={val}: N={N}, {time.time() - t_scan:.0f} s", flush=True)
        timing[scan] = time.time() - t_scan
        pd.DataFrame([r for r in rows if r["scan"] == scan]).to_csv(
            RES / f"P3_{scan}.csv", index=False, lineterminator="\n")
    df = pd.DataFrame(rows)
    df.to_csv(RES / "P3_all.csv", index=False, lineterminator="\n")

    # consistency with the stored v1.0.0 values at the set-A point (a_D = 2)
    tabs = json.loads((DATA / "tables.json").read_text())
    ref = {al: tabs["A5_residual_vs_alpha"]["rows"][str(al)] for al in ALPHAS}
    base = df[(df.scan == "S2_relaxation") & np.isclose(df.value, 20.0) & np.isclose(df.a_D, 2.0)]
    chk = {str(al): {t: float(abs(base[np.isclose(base.alpha, al)][f"n_{t}"].iloc[0] - ref[al][t]))
                     for t in ("cov", "N1", "N2")} for al in ALPHAS}
    summ = dict(
        timing_s=timing, wall_time_s=time.time() - t_all,
        set_A_point_abs_diff_vs_tables_json_A5=chk,
        note_on_check="tables.json A5 uses N = 12400/6200, the scans N = 6200/3100",
        max_bloch_norm=float(df.max_bloch_norm.max()),
        max_error_estimate_before_extrapolation=float(df.max_error_estimate_before_extrapolation.max()))
    d2 = df[np.isclose(df.a_D, 2.0)]
    summ["ratio_cov_N1_range_aD2"] = {
        scan: {str(al): [float(g[np.isclose(g.alpha, al)].ratio_cov_N1.min()),
                         float(g[np.isclose(g.alpha, al)].ratio_cov_N1.max())] for al in ALPHAS}
        for scan, g in d2.groupby("scan")}
    summ["ratio_cov_N2_range_aD2"] = {
        scan: {str(al): [float(g[np.isclose(g.alpha, al)].ratio_cov_N2.min()),
                         float(g[np.isclose(g.alpha, al)].ratio_cov_N2.max())] for al in ALPHAS}
        for scan, g in d2.groupby("scan")}
    summ["ratio_cov_N1_all_points"] = dict(
        n_points=int(len(df)), min=float(df.ratio_cov_N1.min()), max=float(df.ratio_cov_N1.max()),
        n_points_ratio_below_1=int((df.ratio_cov_N1 < 1).sum()))
    summ["ratio_cov_N2_all_points"] = dict(
        min=float(df.ratio_cov_N2.min()), max=float(df.ratio_cov_N2.max()),
        n_points_ratio_below_1=int((df.ratio_cov_N2 < 1).sum()))
    write_json(RES / "P3_summary.json", summ)
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
