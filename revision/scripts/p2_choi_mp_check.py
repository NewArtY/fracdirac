"""P2 (supplement) -- extended-precision check of the smallest Choi eigenvalue near t_0.

For the lower terminal of the manuscript (omega t_0 = -15) the smallest Choi eigenvalue of
every model is of order 1e-14 or below in magnitude, i.e. close to double-precision rounding.
To separate properties of the equations and of the scheme from rounding, the BDF2 recursions
of the covariant model, N1 and N2 (convolution quadrature with the starting correction, identical to
`fracdirac.channel.solve`) are repeated here in 40-digit arithmetic (mpmath) over the first
few hundred steps, and the Choi matrix is diagonalized in the same arithmetic.

Cases
  A  N2, alpha = 0.7,  a_D = 3,   omega dt = 0.005   (the most negative value of the main table)
  B  N2, alpha = 0.7,  a_D = 3,   omega dt = 0.0025  (step dependence)
  C  N1, alpha = 0.95, a_D = 0.5, omega dt = 0.0025  (most negative BDF2 value found for N1)
  D  covariant model (fixed-basis recursion), alpha = 0.95, a_D = 0.5, omega dt = 0.0025

Output: revision/results/P2_choi_mp_check.csv, P2_choi_mp_check.json
"""
from _common import *  # noqa: F401,F403
import mpmath as mp
import pandas as pd
from fracdirac import channel as ch

mp.mp.dps = 40
sp, g, T1, T2, tm = (mp.mpf(SET_A[k]) for k in ("s_p", "g", "T1", "T2", "tau_m"))
X0 = mp.mpf(XA[0])
SIG = [mp.matrix([[1, 0], [0, 1]]), mp.matrix([[0, 1], [1, 0]]),
       mp.matrix([[0, -1j], [1j, 0]]), mp.matrix([[1, 0], [0, -1]])]


def bdf2_weights(a, N):
    a1, a2 = mp.mpf(-4) / 3, mp.mpf(1) / 3
    c = [mp.mpf(1), a * a1]
    for n in range(2, N + 1):
        c.append(((a - (n - 1)) * a1 * c[n - 1] + (2 * a - (n - 2)) * a2 * c[n - 2]) / n)
    f = mp.mpf("1.5") ** a
    return [f * v for v in c]


def cross(wx, wy, wz):
    return mp.matrix([[0, -wz, wy], [wz, 0, -wx], [-wy, wx, 0]])


def kron(A, B):
    K = mp.matrix(4, 4)
    for i in range(2):
        for j in range(2):
            for k in range(2):
                for l in range(2):
                    K[2 * i + k, 2 * j + l] = A[i, j] * B[k, l]
    return K


def run(model, alpha, a_D, h, nstep):
    al, aD, H = mp.mpf(str(alpha)), mp.mpf(str(a_D)), mp.mpf(str(h))

    def q(x):
        return aD * mp.exp(-x * x / (2 * sp ** 2)) * mp.cos(x)

    def dchi(x):
        dq = aD * mp.exp(-x * x / (2 * sp ** 2)) * (-(x / sp ** 2) * mp.cos(x) - mp.sin(x))
        return dq / (1 + q(x) ** 2)

    def gen(x, connection):
        if model == "fixed":                       # fixed-basis generator (covariant model)
            qq = q(x)
            n = mp.matrix([qq, 0, 1]) / mp.sqrt(1 + qq * qq)
            nn = n * n.T
            return (cross(2 * g * qq, 0, 2 * g) - nn / T1 - (mp.eye(3) - nn) / T2), -n / T1
        D = mp.diag([1 / T2, 1 / T2, 1 / T1])
        wy = -dchi(x) if connection else 0
        return cross(0, wy, 2 * g * mp.sqrt(1 + q(x) ** 2)) - D, mp.matrix([0, 0, -1 / T1])

    w = bdf2_weights(al, nstep)
    v = bdf2_weights(-(1 - al), nstep)
    c = tm ** (al - 1) / H ** al
    ci = tm ** (al - 1) * H ** (1 - al)
    xs = [X0 + n * H for n in range(nstep + 1)]
    n2 = model == "notransport"
    traj = []
    for s0 in ([0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]):
        S = [mp.matrix(s0)]
        G = [cross(0, dchi(xs[0]), 0) * S[0]]
        for n in range(1, nstep + 1):
            M, b = gen(xs[n], not n2)
            rhs = c * w[0] * S[0] + b
            for j in range(1, n):
                rhs -= c * w[n - j] * (S[j] - S[0])
            if n == 1:
                M0, b0 = gen(xs[0], not n2)
                rhs += (M0 * S[0] + b0) / 2
            A = c * w[0] * mp.eye(3) - M
            if n2:
                Cy = cross(0, dchi(xs[n]), 0)
                for j in range(0, n):
                    rhs -= ci * v[n - j] * G[j]
                A += ci * v[0] * Cy
            S.append(mp.lu_solve(A, rhs))
            if n2:
                G.append(Cy * S[n])
        traj.append(S)
    lam = []
    for n in range(nstep + 1):
        d = traj[0][n]
        C = kron(SIG[0], SIG[0])
        for b_ in range(3):
            C += d[b_] * kron(SIG[0], SIG[b_ + 1])
            for a_ in range(3):
                C += (traj[a_ + 1][n][b_] - d[b_]) * kron(SIG[a_ + 1].T, SIG[b_ + 1])
        lam.append(float(min(mp.eigh(C / 4, eigvals_only=True))))
    lam = np.array(lam)
    # the same quantity in double precision with the library on [-15, 16]
    N = int(round((XA[1] - XA[0]) / h))
    prm = md.Params(a_D=a_D, **SET_A)
    x, Tm, dm = ch.affine_map(model, alpha, prm, *XA, N)
    lam_d = ch.choi_min_eigenvalue(Tm, dm)[:nstep + 1, 0]
    return x[:nstep + 1], lam, lam_d


CASES = (("A", "N2", "notransport", 0.7, 3.0, 0.005, 160),
         ("B", "N2", "notransport", 0.7, 3.0, 0.0025, 320),
         ("C", "N1", "naive", 0.95, 0.5, 0.0025, 400),
         ("D", "cov", "fixed", 0.95, 0.5, 0.0025, 400))
out, frames = {}, []
for tag, name, model, alpha, a_D, h, nstep in CASES:
    with Timer() as T:
        x, lam, lam_d = run(model, alpha, a_D, h, nstep)
    i = int(lam.argmin())
    out[tag] = dict(model=name, alpha=alpha, a_D=a_D, omega_dt=h, steps=nstep, digits=mp.mp.dps,
                    min_lambda_min_mpmath=float(lam[i]), omega_t_of_min=float(x[i]),
                    min_lambda_min_double=float(lam_d.min()),
                    omega_t_of_min_double=float(x[int(lam_d.argmin())]),
                    max_abs_difference_double_vs_mpmath=float(np.abs(lam_d - lam).max()),
                    lambda_min_mpmath_at_last_step=float(lam[-1]), wall_time_s=T.dt)
    frames.append(pd.DataFrame({"case": tag, "model": name, "alpha": alpha, "a_D": a_D,
                                "omega_dt": h, "omega_t": x, "lambda_min_mpmath_40_digits": lam,
                                "lambda_min_double": lam_d}))
    print(tag, json.dumps(out[tag], indent=1), flush=True)
pd.concat(frames).to_csv(RES / "P2_choi_mp_check.csv", index=False, lineterminator="\n")
write_json(RES / "P2_choi_mp_check.json", out)
