"""P2b -- numerical test of the gauge covariance of the covariant model (Table 2, test 10).

The covariant equation is integrated in rephased instantaneous bases,
U -> U exp(-i vartheta(t) sigma_z / 2), with the rephased two-time transporter
(`fracdirac.channel.solve_covariant_gauge`), for three time-dependent rephasing angles:
one half of the dynamical phase, the full dynamical phase (interaction picture), and an
arbitrary non-monotonic function. The population and the modulus of the coherence are
compared with the fixed-basis solution; for N1 the same rephasings change the result
(Section 7.3).

Output: revision/results/P2b_gauge_covariance.json
"""
from _common import *  # noqa: F401,F403
from scipy.integrate import cumulative_simpson
from fracdirac import channel as ch

N = 1240
prm = md.Params(a_D=np.array([0.5, 2.0, 3.0]), **SET_A)
out = {"N": N, "a_D": [0.5, 2.0, 3.0], "rows": {}}
with Timer() as T:
    x, _ = sv.grid(*XA, N)
    q = np.stack([md.q_of_x(xi, prm) for xi in x])
    dyn = cumulative_simpson(2.0 * prm.g * np.sqrt(1 + q * q), x=x, axis=0, initial=0.0)
    gauges = {"half dynamical phase": 0.5 * dyn, "full dynamical phase": dyn,
              "arbitrary: 2 sin(1.3 x) + 0.05 x^2": np.tile((2 * np.sin(1.3 * x) + 0.05 * x ** 2)[:, None], (1, 3))}
    for al in (0.7, 0.9, 0.95):
        _, S = sv.solve_fixed(al, prm, *XA, N)
        St = sv.inst_from_fixed(x, S, prm)
        n_ref, p_ref = 0.5 * (1 + St[..., 2]), 0.5 * np.hypot(St[..., 0], St[..., 1])
        row = {}
        for name, vth in gauges.items():
            _, Sp = ch.solve_covariant_gauge(al, prm, *XA, N, vth)
            back = np.einsum('jpab,jpb->jpa', ch.rot_z(vth), Sp)          # s~ = Rot_z(vartheta) s'
            row[name] = dict(
                max_abs_diff_population=float(np.abs(0.5 * (1 + Sp[..., 2]) - n_ref).max()),
                max_abs_diff_abs_coherence=float(np.abs(0.5 * np.hypot(Sp[..., 0], Sp[..., 1]) - p_ref).max()),
                max_abs_diff_bloch_vector_after_back_rotation=float(np.abs(back - St).max()),
                max_rephasing_angle_rad=float(np.abs(vth).max()))
        # N1 with the same rephasing (half and full dynamical phase): change of n_res
        n1 = [float(0.5 * (1 + sv.solve_naive_gauge(al, prm, *XA, N, gauge_fraction=f)[1][-1, 1, 2]))
              for f in (0.0, 0.5, 1.0)]
        row["N1_n_res_aD2_gauge_fraction_0_0.5_1 (for contrast, N = 1240)"] = n1
        out["rows"][str(al)] = row
out["worst_defect_covariant"] = max(v[k] for r in out["rows"].values() for n, v in r.items()
                                    if isinstance(v, dict) for k in v if k.startswith("max_abs_diff"))
out["wall_time_s"] = T.dt
write_json(RES / "P2b_gauge_covariance.json", out)
print(json.dumps(out, indent=1))
