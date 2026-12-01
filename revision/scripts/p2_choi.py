"""P2 -- Choi-matrix test of complete positivity (Table 2, test 9).

The dynamics of every model is affine in the initial Bloch vector, s(t) = T(t) s_0 + d(t);
four propagations (s_0 = 0, x, y, z) give the dynamical map and its Choi matrix C(t)
(`fracdirac.channel`). The initial states are not stationary, so the first BDF2 step carries
the starting correction (1/2)(B(t_0) s_0 + b(t_0)) of Section 6.1.

Parts
  0  validation of the formula: identity channel, a non-CP reference (transposition),
     Markovian case alpha = 1 (lambda_min >= 0)
  1  main table: covariant model, N1 in three gauges, N2; alpha in {0.7, 0.8, 0.9, 0.95},
     a_D in {0.5, 2, 3}; BDF2 with N = 6200 and 12400 (set A, omega t in [-15, 16])
  2  the same with the fully implicit L1 scheme (N = 6200), for which complete positivity
     of the covariant model and of N1 holds by construction (Appendix D)
  3  origin of the negative eigenvalue of N2: dependence on the lower terminal t_0
     (i.e. on the pulse tail at t_0) and convergence with the time step

Output: revision/results/P2_choi.csv, P2_choi_validation.json, P2_choi_t0_scaling.csv,
        P2_choi_lambda_min_traces.csv, P2_choi_summary.json
P2_table2_test9.md is a retained working note, not an automatically generated output.
"""
from _common import *  # noqa: F401,F403
import pandas as pd
from fracdirac import channel as ch

ALPHAS = (0.7, 0.8, 0.9, 0.95)
A_D = np.array([0.5, 2.0, 3.0])
CASES = (("cov", "fixed", None), ("N1, real gauge", "naive", None),
         ("N1, half dynamical phase", "naive", 0.5), ("N1, full dynamical phase", "naive", 1.0),
         ("N2", "notransport", None))
prm = md.Params(a_D=A_D, **SET_A)
T_all = time.time()

# ------------------------------------------------------------------ 0. validation
val = {}
ev = np.linalg.eigvalsh(ch.choi_matrix(np.eye(3), np.zeros(3)))
val["identity_channel_eigenvalues"] = ev.tolist()
val["transposition_min_eigenvalue (non-CP reference, expected -1/2)"] = float(
    ch.choi_min_eigenvalue(np.diag([1.0, -1.0, 1.0]), np.zeros(3)))
val["completely_depolarizing_eigenvalues (expected 1/4)"] = np.linalg.eigvalsh(
    ch.choi_matrix(np.zeros((3, 3)), np.zeros(3))).tolist()
x, T, d = ch.affine_map("fixed", 1.0, prm, *XA, NA)
C = ch.choi_matrix(T, d)
lam = np.linalg.eigvalsh(C)[..., 0]
val["markov_alpha1"] = dict(
    a_D=A_D.tolist(), min_t_lambda_min=lam.min(axis=0).tolist(),
    lambda_min_at_t_obs=lam[-1].tolist(),
    max_abs_trace_minus_1=float(np.abs(np.trace(C, axis1=-2, axis2=-1) - 1).max()),
    ode_tolerances="DOP853, rtol 1e-11, atol 1e-13")
# affinity check: a fifth propagation from a generic state must coincide with T s0 + d
s_gen = np.array([0.3, -0.5, 0.4])
for name, model, gf in CASES:
    kw = dict(gauge_fraction=gf) if gf else {}
    x, T, d = ch.affine_map(model, 0.8, prm, *XA, 1240, **kw)
    _, Sg = ch.solve(model, 0.8, prm, *XA, 1240, s0=np.tile(s_gen, (3, 1)), **kw)
    val[f"affinity_defect_{name}"] = float(np.abs(Sg - (T @ s_gen + d)).max())
write_json(RES / "P2_choi_validation.json", val)
print(json.dumps(val, indent=1), flush=True)


def analyse(x, T, d):
    C = ch.choi_matrix(T, d)
    lam = np.linalg.eigvalsh(C)[..., 0]
    i = lam.argmin(axis=0)
    pulse = np.abs(x) <= 9.0                                    # |t| <= 3 tau_p
    return dict(lam=lam, min=lam.min(axis=0), t_min=x[i], end=lam[-1],
                min_pulse=lam[pulse].min(axis=0),
                tr=np.abs(np.trace(C, axis1=-2, axis2=-1) - 1).max(axis=0))


# ------------------------------------------------------------------ 1., 2. main table
rows, traces = [], {}
for scheme, Ns in (("bdf2", (6200, 12400)), ("l1", (6200,))):
    for name, model, gf in CASES:
        kw = dict(gauge_fraction=gf) if gf else {}
        for al in ALPHAS:
            for N in Ns:
                t = time.time()
                x, T, d = ch.affine_map(model, al, prm, *XA, N, scheme=scheme, **kw)
                r = analyse(x, T, d)
                for p, a in enumerate(A_D):
                    rows.append(dict(model=name, alpha=al, a_D=a, scheme=scheme, N=N,
                                     min_t_lambda_min=r["min"][p], omega_t_of_min=r["t_min"][p],
                                     min_lambda_min_for_abs_omega_t_le_9=r["min_pulse"][p],
                                     lambda_min_at_t_obs=r["end"][p],
                                     max_abs_trace_minus_1=r["tr"][p]))
                if scheme == "bdf2" and N == 6200 and al in (0.7, 0.9):
                    traces[(name, al)] = (x, r["lam"])
                print(f"{scheme} {name:26s} alpha={al} N={N}: min={r['min']} "
                      f"end={r['end']} ({time.time() - t:.1f} s)", flush=True)
df = pd.DataFrame(rows)
df.to_csv(RES / "P2_choi.csv", index=False, lineterminator="\n")

# lambda_min(t) traces (every 10th point) for the figure / inspection
tr = []
for (name, al), (x, lam) in traces.items():
    for p, a in enumerate(A_D):
        for i in range(0, len(x), 10):
            tr.append((name, al, a, x[i], lam[i, p]))
pd.DataFrame(tr, columns=["model", "alpha", "a_D", "omega_t", "lambda_min"]).to_csv(
    RES / "P2_choi_lambda_min_traces.csv", index=False, lineterminator="\n")

# ------------------------------------------------------------------ 3. t_0 dependence
rows3 = []
for x0 in (-20.0, -15.0, -12.0, -9.0, -6.0):
    env = float(np.exp(-x0 ** 2 / (2 * SET_A["s_p"] ** 2)))
    for name, model, scheme in (("N2", "notransport", "bdf2"), ("N2", "notransport", "l1"),
                                ("cov", "fixed", "bdf2"), ("cov", "fixed", "l1"),
                                ("N1, real gauge", "naive", "bdf2")):
        for al in (0.7, 0.9):
            for mult in (1, 2):
                N = int(round((XA[1] - x0) / 0.005)) * mult
                x, T, d = ch.affine_map(model, al, prm, x0, XA[1], N, scheme=scheme)
                r = analyse(x, T, d)
                for p, a in enumerate(A_D):
                    rows3.append(dict(model=name, scheme=scheme, alpha=al, a_D=a, omega_t0=x0,
                                      envelope_at_t0=env, N=N, omega_dt=(XA[1] - x0) / N,
                                      min_t_lambda_min=r["min"][p],
                                      omega_t_minus_t0_of_min=r["t_min"][p] - x0,
                                      lambda_min_at_t_obs=r["end"][p]))
        print("t0 =", x0, name, scheme, "done", flush=True)
d3 = pd.DataFrame(rows3)
d3.to_csv(RES / "P2_choi_t0_scaling.csv", index=False, lineterminator="\n")

# ------------------------------------------------------------------ summary for Table 2
b = df[df.scheme == "bdf2"]
l1 = df[df.scheme == "l1"]


def mn(frame, sel):
    return frame[frame.model.str.startswith(sel)].min_t_lambda_min.min()


n2 = b[b.model == "N2"]
j = n2.min_t_lambda_min.idxmin()
n2_12400 = n2[(n2.N == 12400)]
n2_6200 = n2[(n2.N == 6200)]
conv = float(np.abs(n2_12400.min_t_lambda_min.values - n2_6200.min_t_lambda_min.values).max())
sc = d3[(d3.model == "N2") & (d3.scheme == "bdf2") & np.isclose(d3.alpha, 0.7)
        & np.isclose(d3.a_D, 3.0)]
sc_fine = sc[np.isclose(sc.omega_dt, 0.0025)].set_index("omega_t0").min_t_lambda_min
sc_coarse = sc[np.isclose(sc.omega_dt, 0.005)].set_index("omega_t0").min_t_lambda_min
summ = dict(
    cov_bdf2_min=float(mn(b, "cov")), N1_bdf2_min_all_gauges=float(mn(b, "N1")),
    N2_bdf2_min=float(n2.min_t_lambda_min[j]), N2_min_at=dict(
        alpha=float(n2.alpha[j]), a_D=float(n2.a_D[j]), N=int(n2.N[j]),
        omega_t=float(n2.omega_t_of_min[j])),
    N2_max_abs_change_6200_vs_12400=conv,
    N2_min_per_alpha_N12400={str(al): float(n2_12400[np.isclose(n2_12400.alpha, al)].min_t_lambda_min.min())
                             for al in ALPHAS},
    N2_min_per_aD_N12400={str(a): float(n2_12400[np.isclose(n2_12400.a_D, a)].min_t_lambda_min.min())
                          for a in A_D},
    cov_l1_min=float(mn(l1, "cov")), N1_l1_min_all_gauges=float(mn(l1, "N1")),
    N2_l1_min=float(mn(l1, "N2")),
    lambda_min_at_t_obs_range_bdf2={m: [float(b[b.model == m].lambda_min_at_t_obs.min()),
                                        float(b[b.model == m].lambda_min_at_t_obs.max())]
                                    for m in b.model.unique()},
    min_for_abs_omega_t_le_9_bdf2={m: float(b[b.model == m].min_lambda_min_for_abs_omega_t_le_9.min())
                                   for m in b.model.unique()},
    max_abs_trace_minus_1=float(df.max_abs_trace_minus_1.max()),
    N2_t0_scaling_alpha0p7_aD3_dt0p0025={str(k): float(v) for k, v in sc_fine.items()},
    N2_t0_scaling_alpha0p7_aD3_dt0p005={str(k): float(v) for k, v in sc_coarse.items()},
    wall_time_s=time.time() - T_all)
write_json(RES / "P2_choi_summary.json", summ)
print(json.dumps(summ, indent=1))
