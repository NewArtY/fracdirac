"""P1 -- post-processing of the stored v1.0.0 data (no solver run except item 4b).

  1  Markovian surrogate (Eq. (57), Table 5): relative L2 errors eps_n, eps_p and sqrt(Z)
     from the stored Z_n, Z_p of data/tables.json
  2  inverse-square approach to the adiabatic plateau (Fig. 6a): |n_cov(G) - n_ad| versus
     G = Delta/(hbar omega), fitted exponent
  3  absolute populations in the weak-field limit (Fig. 4c), theta_max = 0.05
  4  largest ratio n_cov / n_N2 over alpha (Table 4), from unrounded stored values;
     4b: NEW run on a finer alpha grid to locate the maximum
  5  pulse tail at the lower terminal t_0 for sets A and B

Output: revision/results/P1_*.csv, revision/results/P1_summary.json
"""
from _common import *  # noqa: F401,F403
import pandas as pd

S = {}
tabs = json.loads((DATA / "tables.json").read_text())

# ------------------------------------------------------------------ 1. surrogate
rows = []
for al in ("0.95", "0.9", "0.8", "0.7"):
    r = tabs["A2_markov_surrogate"]["rows"][al]
    for fit, key in (("T2", "both"), ("T1,T2", "both_T1_free")):
        f = r[key]
        Z, Zn, Zp = f["mismatch"], f["Z_n"], f["Z_p"]
        rows.append(dict(
            alpha=float(al), fit=fit, T1_eff=f.get("T1_eff", SET_A["T1"]), T2_eff=f["T2_eff"],
            Z=Z, sqrtZ=np.sqrt(Z), eps_n=np.sqrt(Zn), eps_p=np.sqrt(Zp),
            check_half_sum_minus_Z=0.5 * (Zn + Zp) - Z,
            n_peak_frac=r["n_peak_fractional"], n_peak_surrogate=f["n_peak_surrogate"],
            rel_peak_diff=abs(f["n_peak_surrogate"] - r["n_peak_fractional"]) / r["n_peak_fractional"],
            n_res_frac=r["n_res_fractional"], n_res_surrogate=f["n_res_surrogate"]))
sur = pd.DataFrame(rows)
sur.to_csv(RES / "P1_1_surrogate_errors.csv", index=False, lineterminator="\n")
S["1_surrogate"] = rows
print(sur.to_string(float_format=lambda v: f"{v:.5g}"))

# ------------------------------------------------------------------ 2. Delta^-2 law
g = pd.read_csv(DATA / "fig6_adiabatic_gap.csv")
n_ad = float(g.n_adiabatic_scalar[0])
dev = (g.n_cov - n_ad).values
G = g.gap_ratio.values
loc = np.diff(np.log(np.abs(dev))) / np.diff(np.log(G))
fits = {}
for k in (4, 6, 8, 10):
    p = np.polyfit(np.log(G[-k:]), np.log(np.abs(dev[-k:])), 1)
    fits[f"last_{k}_points"] = dict(G_min=float(G[-k]), G_max=float(G[-1]), exponent=float(p[0]),
                                    prefactor=float(np.exp(p[1])))
pd.DataFrame({"gap_ratio": G, "n_cov": g.n_cov, "n_adiabatic_scalar": n_ad, "deviation": dev,
              "deviation_times_G2": dev * G ** 2,
              "local_exponent_to_next_point": np.r_[loc, np.nan]}).to_csv(
    RES / "P1_2_gap_law.csv", index=False, lineterminator="\n")
S["2_gap_law"] = dict(n_adiabatic_scalar=n_ad, deviation_at_G20=float(dev[-1]),
                      deviation_times_G2_at_G20=float(dev[-1] * G[-1] ** 2), fits=fits,
                      local_exponent_last_interval=float(loc[-1]),
                      reference_models_fitted_exponents="see manuscript: -2.03, -2.03, -2.02")
print("gap law:", json.dumps(S["2_gap_law"], indent=1))

# ------------------------------------------------------------------ 3. weak field
sc = pd.read_csv(DATA / "fig4_models_scan.csv")
wf = sc[np.isclose(sc.theta_max, 0.05) & sc.alpha.round(4).isin([0.7, 0.8, 0.9, 0.95])].copy()
wf["a_D"] = np.sinh(wf.theta_max)
wf["eta_N1"] = (wf.n_N1 - wf.n_cov).abs() / wf.n_cov
wf["eta_N2"] = (wf.n_N2 - wf.n_cov).abs() / wf.n_cov
wf.to_csv(RES / "P1_3_weak_field.csv", index=False, lineterminator="\n")
S["3_weak_field_theta_max_0.05"] = wf.to_dict(orient="records")
print(wf.to_string(float_format=lambda v: f"{v:.4e}"))

# ------------------------------------------------------------------ 4. ratio cov / N2
a5 = tabs["A5_residual_vs_alpha"]["rows"]
rat = pd.DataFrame([dict(alpha=float(a), cov=v["cov"], N1=v["N1"], N2=v["N2"],
                         ratio_cov_N1=v["cov"] / v["N1"], ratio_cov_N2=v["cov"] / v["N2"],
                         ratio_from_3_decimals=round(v["cov"], 3) / round(v["N2"], 3))
                    for a, v in a5.items()])
rat.to_csv(RES / "P1_4_ratio_stored.csv", index=False, lineterminator="\n")
imax = rat.ratio_cov_N2.idxmax()
S["4_ratio_N2_stored"] = dict(max_ratio=float(rat.ratio_cov_N2[imax]), at_alpha=float(rat.alpha[imax]),
                              from_rounded_table_values=float(rat.ratio_from_3_decimals[imax]))
print(rat.to_string(float_format=lambda v: f"{v:.6f}"))

# 4b. NEW run: finer alpha grid (same protocol as tables.py A5: Richardson from N = 12400, 6200)
with Timer() as T:
    prm = md.Params(a_D=2.0, **SET_A)
    fine = []
    for al in np.round(np.arange(0.86, 0.9601, 0.01), 4):
        r = {}
        for m, tag in MODELS:
            a = 0.5 * (1 + sv.population(m, al, prm, *XA, 12400)[1][-1, 0, 2])
            b = 0.5 * (1 + sv.population(m, al, prm, *XA, 6200)[1][-1, 0, 2])
            r[tag] = float((4 * a - b) / 3)
        fine.append(dict(alpha=float(al), **r, ratio_cov_N1=r["cov"] / r["N1"],
                         ratio_cov_N2=r["cov"] / r["N2"]))
fine = pd.DataFrame(fine)
fine.to_csv(RES / "P1_4b_ratio_fine_alpha_NEW_RUN.csv", index=False, lineterminator="\n")
j = fine.ratio_cov_N2.idxmax()
S["4b_ratio_N2_fine_grid_new_run"] = dict(
    max_ratio=float(fine.ratio_cov_N2[j]), at_alpha=float(fine.alpha[j]), wall_time_s=T.dt,
    check_alpha0p9_vs_stored=float(abs(fine[np.isclose(fine.alpha, 0.9)]["cov"].iloc[0] - a5["0.9"]["cov"])))
print(fine.to_string(float_format=lambda v: f"{v:.6f}"))

# ------------------------------------------------------------------ 5. pulse tail
tail = []
for name, st, x0, kap in (("A", SET_A, XA[0], 0.0), ("B", SET_B, XB[0], KAPPA_B)):
    xs = np.linspace(-40, 40, 800001)
    env0 = np.exp(-x0 ** 2 / (2 * st["s_p"] ** 2))
    for phi in (0.0, None):
        if phi is None:                       # worst case over the carrier-envelope phase
            phis = np.linspace(0, 2 * np.pi, 721)
        else:
            phis = np.array([phi])
        rA, rF, rchi = [], [], []
        for ph in phis:
            prm = md.Params(a_D=1.0, phi_cep=ph, kappa=0.0, **st)
            A0 = abs(md.q_of_x(x0, prm)[0])
            Fmax = np.abs(md.dq_of_x(xs, md.Params(a_D=1.0, phi_cep=ph, kappa=0.0, **st))).max()
            rA.append(A0)
            rF.append(abs(md.dq_of_x(x0, prm)[0]) / Fmax)
        tail.append(dict(set=name, omega_t0=x0, omega_tau_p=st["s_p"],
                         phi="0" if phi is not None else "max over phi",
                         envelope_at_t0=env0, abs_A_t0_over_A0=float(max(rA)),
                         abs_F_t0_over_Fmax=float(max(rF))))
tail = pd.DataFrame(tail)
tail.to_csv(RES / "P1_5_pulse_tail.csv", index=False, lineterminator="\n")
S["5_pulse_tail"] = tail.to_dict(orient="records")
print(tail.to_string(float_format=lambda v: f"{v:.3e}"))

write_json(RES / "P1_summary.json", S)
