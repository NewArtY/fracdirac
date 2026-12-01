"""Affine dynamical map, Choi matrix and finite-temperature generators (release 1.1.0).

The solvers of `fracdirac.solvers` start from the zero-temperature valence-band state. The
functions below integrate the same equations

  * from an arbitrary initial Bloch vector (needed for the dynamical map), and
  * for a thermal equilibrium inversion w_eq(t) = -tanh[eps_k(t) / (2 k_B Theta)]
    (Eq. (14) of the manuscript),

without changing any of the existing code paths: with the default arguments every function
reproduces the corresponding solver of `fracdirac.solvers` to rounding error
(`revision/scripts/regression_check.py`).

Dynamical map
-------------
All models are linear inhomogeneous Volterra equations, so the Bloch vector depends affinely
on the initial one,

    s(t) = T(t) s_0 + d(t).

Four propagations (s_0 = 0, x, y, z) give d(t) and T(t). The (normalized) Choi matrix of the
map rho_0 -> rho(t) is

    C(t) = (1/4) [ sigma_0 (x) sigma_0 + sum_b d_b sigma_0 (x) sigma_b
                   + sum_ab T_ba sigma_a^T (x) sigma_b ],        Tr C = 1,

and the map is completely positive if and only if C(t) >= 0. The spectrum of C is invariant
under unitary changes of the input and output bases, so that it can be evaluated in the
instantaneous (or a rephased) basis.
"""
import numpy as np
from scipy.integrate import solve_ivp, cumulative_simpson

from . import model as md
from . import solvers as sv

MODELS = ("fixed", "naive", "notransport")
_SIG = np.array([[[1, 0], [0, 1]], [[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]]],
                dtype=complex)


# ----------------------------------------------------------------------------
# thermal equilibrium inversion and generators
# ----------------------------------------------------------------------------
def w_eq_of_x(x, prm, w_gap=1.0):
    """Equilibrium inversion w_eq(x) = -tanh[eps(x) / (2 k_B Theta)], shape (P,).

    The temperature is specified through w_gap = tanh[Delta / (2 k_B Theta)], the magnitude
    of the equilibrium inversion at the gap edge (eps = Delta); w_gap = 1 is zero temperature
    (w_eq = -1 at all times, the case of `fracdirac.solvers`).
    """
    q = md.q_of_x(x, prm)
    if w_gap >= 1.0:
        return -np.ones_like(q)
    return -np.tanh(np.arctanh(w_gap) * np.sqrt(1.0 + q * q))


def gen_fixed(x, prm, w_gap=1.0):
    """Fixed-basis generator with b = w_eq n / T1."""
    M, _ = md.gen_fixed(x, prm)
    return M, w_eq_of_x(x, prm, w_gap)[:, None] * md.n_of_x(x, prm) / prm.T1


def gen_inst(x, prm, connection=True, w_gap=1.0):
    """Instantaneous-basis generator with b = (0, 0, w_eq / T1)."""
    M, _ = md.gen_inst(x, prm, connection=connection)
    b = np.zeros((M.shape[0], 3))
    b[:, 2] = w_eq_of_x(x, prm, w_gap) / prm.T1
    return M, b


def equilibrium_state_inst(x0, prm, w_gap=1.0):
    """Thermal equilibrium state at x0 in the instantaneous basis: s~ = w_eq z."""
    s = np.zeros((prm.P, 3))
    s[:, 2] = w_eq_of_x(x0, prm, w_gap)
    return s


# ----------------------------------------------------------------------------
# solvers with arbitrary initial state
# ----------------------------------------------------------------------------
def _solve_notransport(alpha, prm, x0, xf, N, scheme, s0, w_gap):
    """Model N2 (identical to solvers.solve_notransport) with a general initial state and
    equilibrium inversion."""
    x, h = sv.grid(x0, xf, N)
    P = prm.P
    w = sv.get_weights(alpha, N, scheme)
    v = sv.get_integral_weights(1 - alpha, N, scheme)
    c = prm.tau_m ** (alpha - 1) / h ** alpha
    ci = prm.tau_m ** (alpha - 1) * h ** (1 - alpha)
    St = np.empty((N + 1, P, 3))
    St[0] = s0
    D = np.zeros_like(St)
    G = np.zeros_like(St)
    ey = np.zeros((P, 3)); ey[:, 1] = 1.0
    dchi0 = md.dchi_of_x(x[0], prm)
    if scheme == 'bdf2':
        G[0] = dchi0[:, None] * np.cross(ey, St[0])
    I = np.eye(3)[None]
    for n in range(1, N + 1):
        M, b = gen_inst(x[n], prm, connection=False, w_gap=w_gap)
        dchi = md.dchi_of_x(x[n], prm)
        Cy = md.cross_matrix(dchi[:, None] * ey)
        hist_g = np.tensordot(v[n:0:-1], G[0:n], axes=(0, 0))
        rhs = c * w[0] * St[0] - c * sv._hist(w, D, n) - ci * hist_g + b
        if n == 1 and scheme == 'bdf2':
            M0, b0 = gen_inst(x[0], prm, connection=False, w_gap=w_gap)
            rhs = rhs + 0.5 * (np.einsum('pij,pj->pi', M0, St[0]) + b0)
        A = c * w[0] * I + ci * v[0] * Cy - M
        St[n] = np.linalg.solve(A, rhs[..., None])[..., 0]
        D[n] = St[n] - St[0]
        G[n] = np.einsum('pij,pj->pi', Cy, St[n])
    return x, St


def _gauge_generator(prm, x, gauge_fraction, w_gap):
    """Generator of model N1 formulated with rephased eigenvectors (see
    solvers.solve_naive_gauge); returns a function gen(x_n, prm) valid on the grid x."""
    P = prm.P
    g = np.broadcast_to(np.asarray(prm.g, float), (P,))
    q = np.stack([md.q_of_x(xi, prm) for xi in x])
    prec = 2.0 * g[None] * np.sqrt(1.0 + q * q)
    vth = gauge_fraction * cumulative_simpson(prec, x=x, axis=0, initial=0.0)
    dchi = np.stack([md.dchi_of_x(xi, prm) for xi in x])
    D3 = np.diag([1.0 / prm.T2, 1.0 / prm.T2, 1.0 / prm.T1])[None]
    h = x[1] - x[0]

    def gen(xn, _prm):
        n = int(round((xn - x[0]) / h))
        Om = np.stack([-dchi[n] * np.sin(vth[n]), -dchi[n] * np.cos(vth[n]),
                       (1.0 - gauge_fraction) * prec[n]], axis=-1)
        b = np.zeros((P, 3))
        b[:, 2] = w_eq_of_x(x[n], prm, w_gap) / prm.T1
        return md.cross_matrix(Om) - D3, b
    return gen


def solve(model, alpha, prm, x0, xf, N, scheme='bdf2', s0=None, w_gap=1.0,
          gauge_fraction=None):
    """Integrate one of the models from a general initial state.

    model          : 'fixed' (= covariant), 'naive' (N1) or 'notransport' (N2)
    alpha          : fractional order; alpha >= 1 gives the Markovian solution (all models)
    s0             : initial Bloch vectors in the instantaneous basis at x0, shape (P, 3);
                     None = thermal equilibrium state w_eq(x0) z
    w_gap          : |equilibrium inversion| at the gap edge (1 = zero temperature)
    gauge_fraction : for model 'naive' only; None or 0 = real gauge, otherwise the rephased
                     formulation with vartheta = gauge_fraction * dynamical phase
    scheme         : 'bdf2' (with the starting correction of the first step) or 'l1'

    Returns x (N+1,) and the Bloch vectors in the instantaneous basis (in the rephased frame
    if gauge_fraction is used), shape (N+1, P, 3); the population is (1 + s_z) / 2.
    """
    if s0 is None:
        s0 = equilibrium_state_inst(x0, prm, w_gap)
    s0 = np.broadcast_to(np.asarray(s0, float), (prm.P, 3)).copy()
    if alpha >= 1.0:
        x, St = _solve_markov(prm, x0, xf, N, s0, w_gap)
        if model == 'naive' and gauge_fraction:
            q = np.stack([md.q_of_x(xi, prm) for xi in x])
            g = np.broadcast_to(np.asarray(prm.g, float), (prm.P,))
            prec = 2.0 * g[None] * np.sqrt(1.0 + q * q)
            vartheta = gauge_fraction * cumulative_simpson(prec, x=x, axis=0, initial=0.0)
            St = np.einsum('npij,npj->npi', rot_z(-vartheta), St)
        return x, St
    if model == 'fixed':
        x, S = sv.solve_fixed(alpha, prm, x0, xf, N, scheme, s0=md.to_fixed(x0, s0, prm),
                              gen=lambda z, p: gen_fixed(z, p, w_gap))
        return x, sv.inst_from_fixed(x, S, prm)
    if model == 'naive':
        if gauge_fraction:
            x, _ = sv.grid(x0, xf, N)
            gen = _gauge_generator(prm, x, gauge_fraction, w_gap)
        else:
            def gen(z, p):
                return gen_inst(z, p, connection=True, w_gap=w_gap)
        # the stepping of solve_fixed is that of a generic Caputo equation D^alpha u = M u + b
        return sv.solve_fixed(alpha, prm, x0, xf, N, scheme, s0=s0, gen=gen)
    if model == 'notransport':
        return _solve_notransport(alpha, prm, x0, xf, N, scheme, s0, w_gap)
    raise ValueError(model)


def _solve_markov(prm, x0, xf, N, s0, w_gap, rtol=1e-11, atol=1e-13):
    x, _ = sv.grid(x0, xf, N)
    P = prm.P

    def rhs(z, y):
        M, b = gen_inst(z, prm, connection=True, w_gap=w_gap)
        return (np.einsum('pij,pj->pi', M, y.reshape(P, 3)) + b).ravel()
    sol = solve_ivp(rhs, (x0, xf), s0.ravel(), t_eval=x, method='DOP853', rtol=rtol, atol=atol)
    return x, sol.y.T.reshape(N + 1, P, 3)


# ----------------------------------------------------------------------------
# dynamical map and Choi matrix
# ----------------------------------------------------------------------------
def _tile(prm, m):
    """Parameter set with every parameter point repeated m times (point-major order)."""
    a, p, k = prm.arrays()
    g = np.broadcast_to(np.asarray(prm.g, float), a.shape)
    return md.Params(a_D=np.repeat(a, m), s_p=prm.s_p, phi_cep=np.repeat(p, m),
                     kappa=np.repeat(k, m), g=np.repeat(g, m), T1=prm.T1, T2=prm.T2,
                     tau_m=prm.tau_m)


def affine_map(model, alpha, prm, x0, xf, N, **kw):
    """Dynamical map s(t) = T(t) s_0 + d(t) from four propagations (s_0 = 0, x, y, z).

    Returns x (N+1,), T (N+1, P, 3, 3) with T[..., b, a] = d s_b(t) / d s_{0,a}, and
    d (N+1, P, 3). Keyword arguments are passed to `solve`.
    """
    P = prm.P
    s0 = np.tile(np.vstack([np.zeros(3), np.eye(3)]), (P, 1))          # (4P, 3)
    x, S = solve(model, alpha, _tile(prm, 4), x0, xf, N, s0=s0, **kw)
    S = S.reshape(len(x), P, 4, 3)
    d = S[:, :, 0, :]
    T = np.swapaxes(S[:, :, 1:, :] - d[:, :, None, :], -1, -2)
    return x, T, d


def choi_matrix(T, d):
    """Normalized Choi matrices (..., 4, 4) of the affine Bloch maps (T, d); Tr C = 1."""
    T = np.asarray(T, float)
    d = np.asarray(d, float)
    C = np.zeros(T.shape[:-2] + (4, 4), dtype=complex)
    C += np.kron(_SIG[0], _SIG[0])
    for b in range(3):
        C += d[..., b, None, None] * np.kron(_SIG[0], _SIG[b + 1])
        for a in range(3):
            C += T[..., b, a, None, None] * np.kron(_SIG[a + 1].T, _SIG[b + 1])
    return 0.25 * C


def choi_min_eigenvalue(T, d):
    """Smallest eigenvalue of the Choi matrix; the map is completely positive iff >= 0."""
    return np.linalg.eigvalsh(choi_matrix(T, d))[..., 0]


# ----------------------------------------------------------------------------
# covariant model in a rephased instantaneous basis (numerical test of gauge covariance)
# ----------------------------------------------------------------------------
def rot_z(phi):
    """Rotation matrices about the z axis by angles phi (...,); returns (..., 3, 3)."""
    c, s = np.cos(phi), np.sin(phi)
    R = np.zeros(np.shape(phi) + (3, 3))
    R[..., 0, 0] = c; R[..., 0, 1] = -s
    R[..., 1, 0] = s; R[..., 1, 1] = c
    R[..., 2, 2] = 1.0
    return R


def solve_covariant_gauge(alpha, prm, x0, xf, N, vartheta, scheme='bdf2'):
    """Covariant model integrated in a rephased instantaneous basis.

    The eigenvectors are rephased, U -> U exp(-i vartheta(t) sigma_z / 2), with an ARBITRARY
    rephasing angle vartheta given on the grid (shape (N+1,) or (N+1, P)). The unknown is the
    rephased Bloch vector s' = Rot_z(-vartheta) s~, and every history term is carried to the
    current frame by the rephased transporter

        Q'_{n,j} = Rot_z(-vartheta_n) Rot_y(chi_j - chi_n) Rot_z(vartheta_j),

    the Bloch-vector form of R^G(t_n, t_j) = G^dagger(t_n) R(t_n, t_j) G(t_j). The generator
    without the connection is invariant under rotations about z. By the gauge covariance of
    the covariant derivative the population (1 + s'_z)/2 must not depend on vartheta.
    Returns x and s' (N+1, P, 3).
    """
    x, h = sv.grid(x0, xf, N)
    P = prm.P
    w = sv.get_weights(alpha, N, scheme)
    c = prm.tau_m ** (alpha - 1) / h ** alpha
    chi = np.stack([md.chi_of_x(xi, prm) for xi in x])                    # (N+1, P)
    vth = np.broadcast_to(np.asarray(vartheta, float).reshape(N + 1, -1), (N + 1, P))
    Sp = np.empty((N + 1, P, 3))
    Sp[0] = np.einsum('pij,pj->pi', rot_z(-vth[0]), md.to_inst(x0, sv.initial_state(x0, prm), prm))
    I = np.eye(3)[None]

    def transport(n, j0, j1, V):
        """Q'_{n,j} V_j for j = j0..j1-1, V of shape (j1-j0, P, 3)."""
        V = np.einsum('jpab,jpb->jpa', rot_z(vth[j0:j1]), V)
        V = np.einsum('jpab,jpb->jpa', md.rot_y(chi[j0:j1] - chi[n][None]), V)
        return np.einsum('pab,jpb->jpa', rot_z(-vth[n]), V)

    for n in range(1, N + 1):
        M, b = md.gen_inst(x[n], prm, connection=False)
        Q0s0 = transport(n, 0, 1, Sp[0:1])[0]
        hist = 0.0
        if n > 1:
            hist = np.tensordot(w[n - 1:0:-1], transport(n, 1, n, Sp[1:n]) - Q0s0[None], axes=(0, 0))
        rhs = c * w[0] * Q0s0 - c * hist + b
        if n == 1 and scheme == 'bdf2':
            M0, b0 = md.gen_inst(x[0], prm, connection=False)
            f0 = np.einsum('pij,pj->pi', M0, Sp[0]) + b0
            rhs = rhs + 0.5 * transport(1, 0, 1, f0[None])[0]
        Sp[n] = np.linalg.solve(c * w[0] * I - M, rhs[..., None])[..., 0]
    return x, Sp
