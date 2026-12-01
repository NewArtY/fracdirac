"""Regression check for release 1.1.0.

1. With default arguments the generalized solver `fracdirac.channel.solve` must reproduce the
   solvers of `fracdirac.solvers` (v1.0.0).
2. The stored key numbers of data/tables.json and data/verification.json must be reproduced
   by the current code and environment (nothing in data/ is overwritten).

Output: revision/results/regression_check.json
"""
from _common import *  # noqa: F401,F403
from fracdirac import channel as ch

out, worst = {}, 0.0
with Timer() as T:
    prm = md.Params(a_D=np.array([0.5, 2.0, 3.0]), **SET_A)
    r = {}
    for al in (0.7, 0.95):
        for m in ("fixed", "naive", "notransport"):
            for scheme in ("bdf2", "l1"):
                _, a = sv.population(m, al, prm, *XA, 1240, scheme)
                _, b = ch.solve(m, al, prm, *XA, 1240, scheme=scheme)
                r[f"{m}_alpha{al}_{scheme}"] = float(np.abs(a - b).max())
        for f in (0.5, 1.0):
            _, a = sv.solve_naive_gauge(al, prm, *XA, 1240, gauge_fraction=f)
            _, b = ch.solve("naive", al, prm, *XA, 1240, gauge_fraction=f)
            r[f"naive_gauge{f}_alpha{al}"] = float(np.abs(a - b).max())
    _, a = sv.population("fixed", 1.0, prm, *XA, 620)
    _, b = ch.solve("fixed", 1.0, prm, *XA, 620)
    r["markov"] = float(np.abs(a - b).max())
    out["channel_solve_vs_solvers_max_abs_diff"] = r

    tabs = json.loads((DATA / "tables.json").read_text())
    ver = json.loads((DATA / "verification.json").read_text())
    p1 = md.Params(a_D=2.0, **SET_A)

    def nres(m, al, p, N):
        return float(0.5 * (1 + sv.population(m, al, p, *XA, N)[1][-1, 0, 2]))
    s = {}
    for al in ("0.95", "0.9", "0.8", "0.7"):
        for m, tag in MODELS:
            v = (4 * nres(m, float(al), p1, 12400) - nres(m, float(al), p1, 6200)) / 3
            s[f"A5_{tag}_alpha{al}"] = abs(v - tabs["A5_residual_vs_alpha"]["rows"][al][tag])
    for tm in (0.5, 2.0):
        p = md.Params(a_D=2.0, **{**SET_A, "tau_m": tm})
        for m, tag in MODELS:
            v = (4 * nres(m, 0.8, p, 6200) - nres(m, 0.8, p, 3100)) / 3
            s[f"A3_{tag}_tau_m{tm:g}"] = abs(v - tabs["A3_tau_m_sensitivity_alpha0.8"][f"tau_m_{tm:g}"][tag])
    for al in ("0.9", "0.8", "0.7"):
        for f in (0.0, 0.5, 1.0):
            _, S = sv.solve_naive_gauge(float(al), p1, *XA, 6200, gauge_fraction=f)
            s[f"A4_alpha{al}_f{f:g}"] = abs(float(0.5 * (1 + S[-1, 0, 2]))
                                           - tabs["A4_N1_gauge_dependence"][al][f"gauge_fraction_{f:g}"])
    for al in (0.7, 0.9):
        k = f"alpha{al}_fixed"
        for N, ref in zip(ver["T3_driven_convergence"][k]["N"], ver["T3_driven_convergence"][k]["n_res"]):
            s[f"T3_{k}_N{N}"] = abs(nres("fixed", al, p1, N) - ref)
    out["stored_numbers_max_abs_diff"] = s
worst = max(max(r.values()), max(s.values()))
out["worst"] = worst
out["passed"] = bool(worst < 1e-10)
out["wall_time_s"] = T.dt
write_json(RES / "regression_check.json", out)
print(json.dumps(out, indent=1))
if not out["passed"]:
    raise SystemExit("Regression check failed: maximum difference exceeds 1e-10")
