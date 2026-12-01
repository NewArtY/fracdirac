"""P4 -- revised figures (larger labels, ticks and legends; curves distinguished by line style
as well as by colour; inverse-square inset in Fig. 6a).

All figures are redrawn from the STORED data of release 1.0.0 (data/*.csv, read only); no
number is recomputed. Output: revision/figures/Fig1.pdf ... Fig8.pdf (+ .png).

    python revision/scripts/p4_figures.py            # all figures
    python revision/scripts/p4_figures.py 3 6        # selected figures
"""
from _common import *  # noqa: F401,F403
import pandas as pd
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from fracdirac import style

W = style.COL2                                   # 190 mm
FS, FS_TICK, FS_LEG, FS_PANEL = 11.5, 10.5, 10.5, 12.5
LW = 1.6
# line styles for the ordered family of fractional orders (alpha = 1 is always dotted black)
LS_ALPHA = {1.0: ":", 0.95: "-", 0.9: (0, (3.2, 1.8)), 0.8: "-.", 0.7: (0, (9, 2.5))}
COL_ALPHA = {1.0: style.INK, 0.95: style.BLUES[0], 0.9: style.BLUES[1], 0.8: style.BLUES[2],
             0.7: style.BLUES[3]}
LS_SURR = (0, (6, 1.5, 1, 1.5, 1, 1.5))          # dash-dot-dot


def setup():
    style.setup()
    mpl.rcParams.update({
        "font.size": FS, "axes.labelsize": FS, "axes.titlesize": FS,
        "xtick.labelsize": FS_TICK, "ytick.labelsize": FS_TICK, "legend.fontsize": FS_LEG,
        "lines.linewidth": LW, "axes.linewidth": 0.8,
        "xtick.major.size": 3.5, "ytick.major.size": 3.5, "xtick.minor.size": 2.0,
        "ytick.minor.size": 2.0, "xtick.major.width": 0.8, "ytick.major.width": 0.8,
        "legend.handlelength": 2.6, "legend.labelspacing": 0.3,
    })


def plabel(ax, s, dx=-0.16, dy=1.03):
    ax.text(dx, dy, s, transform=ax.transAxes, ha="left", va="bottom", fontsize=FS_PANEL,
            fontweight="bold")


def save(fig, name):
    style.save(fig, name, outdir=FIG)


# ------------------------------------------------------------------ Fig. 1
def fig1():
    d = pd.read_csv(DATA / "fig1_kinematics.csv")
    fig, ax = plt.subplots(2, 2, figsize=(W, 0.70 * W), sharex=True, constrained_layout=True)
    a = ax[0, 0]
    a.plot(d.omega_t, d.A_over_A0, color=style.CAT[0], label=r"$A/A_0$")
    a.plot(d.omega_t, d.F_over_Fmax, color=style.CAT[1], ls="--", label=r"$F/F_{\max}$")
    a.set_ylabel("Normalized field"); a.legend(loc="upper right")
    a = ax[0, 1]
    a.plot(d.omega_t, d.theta, color=style.CAT[0], label=r"rapidity $\theta_k$")
    a.plot(d.omega_t, d.chi, color=style.CAT[1], ls="--", label=r"mixing angle $\chi_k$")
    a.axhline(0, color=style.GRID, lw=0.7, zorder=0)
    a.set_ylabel(r"$\theta_k$, $\chi_k$"); a.legend(loc="upper right")
    a.set_ylim(top=a.get_ylim()[1] * 1.25)
    a = ax[1, 0]
    a.plot(d.omega_t, d.eps_over_Delta, color=style.CAT[0])
    a.axhline(1, color=style.NEUTRAL, lw=0.9, ls=":")
    a.set_ylabel(r"$\varepsilon_k/\Delta=\cosh\theta_k$"); a.set_xlabel(r"$\omega t$")
    a = ax[1, 1]
    a.plot(d.omega_t, d.beta, color=style.CAT[0])
    for y in (-1, 1):
        a.axhline(y, color=style.NEUTRAL, lw=0.9, ls=":")
    a.set_ylabel(r"$\beta_k=\tanh\theta_k$"); a.set_xlabel(r"$\omega t$")
    a.set_ylim(-1.08, 1.08)
    for a, s in zip(ax.flat, "abcd"):
        plabel(a, f"({s})")
    save(fig, "Fig1")


# ------------------------------------------------------------------ Fig. 2
def fig2():
    d = pd.read_csv(DATA / "fig2_markov.csv")
    fig, ax = plt.subplots(2, 2, figsize=(W, 0.70 * W), sharex=True, constrained_layout=True)
    a = ax[0, 0]
    for c, lab, col, ls in (("s_x", r"$\tilde s_{x,k}$", style.CAT[0], "-"),
                            ("s_y", r"$\tilde s_{y,k}$", style.CAT[1], "--"),
                            ("s_z", r"$\tilde s_{z,k}$", style.CAT[2], "-.")):
        a.plot(d.omega_t, d[c], color=col, ls=ls, label=lab)
    a.set_ylabel("Bloch components"); a.set_ylim(-1.05, 1.45)
    a.legend(loc="upper left", ncol=3, columnspacing=1.0, handlelength=2.4)
    a = ax[0, 1]
    a.plot(d.omega_t, d.n_c, color=style.CAT[0]); a.set_ylabel(r"Population $n_{c,k}$")
    a = ax[1, 0]
    a.plot(d.omega_t, d.abs_p, color=style.CAT[0]); a.set_ylabel(r"Coherence $|p_k|$")
    a.set_xlabel(r"$\omega t$")
    a = ax[1, 1]
    a.plot(d.omega_t, d.bloch_norm, color=style.CAT[0])
    a.axhline(1, color=style.NEUTRAL, lw=0.9, ls=":")
    a.set_ylabel(r"Bloch-vector norm $\|\tilde{\mathbf{s}}_k\|$"); a.set_xlabel(r"$\omega t$")
    a.set_xlim(-10, 16)
    for a, s in zip(ax.flat, "abcd"):
        plabel(a, f"({s})")
    save(fig, "Fig2")


# ------------------------------------------------------------------ Fig. 3
def fig3():
    d = pd.read_csv(DATA / "fig3_fractional.csv")
    fig, ax = plt.subplots(2, 2, figsize=(W, 0.76 * W), constrained_layout=True)
    for al in (1.0, 0.95, 0.9, 0.8, 0.7):
        g = d[np.isclose(d.alpha, al)]
        kw = dict(color=COL_ALPHA[al], ls=LS_ALPHA[al], label=rf"$\alpha={al:g}$")
        w = g[(g.omega_t >= -8) & (g.omega_t <= 16)]
        ax[0, 0].plot(w.omega_t, w.n_c, **kw)
        ax[0, 1].semilogy(w.omega_t, w.abs_p, **kw)
        t = g[g.omega_t >= 12]
        ax[1, 0].semilogy(t.omega_t, t.n_c, **kw)
        ax[1, 1].plot(t.omega_t, t.lambda_eff_over_omega, **kw)
    ax[0, 0].set_ylabel(r"Population $n_{c,k}$"); ax[0, 0].set_xlabel(r"$\omega t$")
    h, l = ax[0, 0].get_legend_handles_labels()
    ax[1, 0].legend(h, l, loc="lower left", handlelength=3.4)
    ax[0, 1].set_ylabel(r"Coherence $|p_k|$"); ax[0, 1].set_xlabel(r"$\omega t$")
    ax[0, 1].set_ylim(1e-4, 1)
    ax[1, 0].set_ylabel(r"Post-pulse population $n_{c,k}$"); ax[1, 0].set_xlabel(r"$\omega t$")
    ax[1, 1].axhline(1 / SET_A["T1"], color=style.NEUTRAL, lw=0.8, ls=(0, (8, 3)))
    ax[1, 1].text(59.5, 1 / SET_A["T1"] + 0.0017, r"$1/(\omega T_1)$", ha="right",
                  fontsize=FS_LEG, color=style.INK2)
    ax[1, 1].set_ylabel(r"Effective rate $\lambda_{\mathrm{eff}}/\omega$")
    ax[1, 1].set_xlabel(r"$\omega t$"); ax[1, 1].set_ylim(0, 0.05)
    for a, s in zip(ax.flat, "abcd"):
        plabel(a, f"({s})", dx=-0.19)
    save(fig, "Fig3")


# ------------------------------------------------------------------ Fig. 4
def fig4():
    t = pd.read_csv(DATA / "fig4_models_traces.csv")
    s = pd.read_csv(DATA / "fig4_models_scan.csv")
    NU = np.array([0.3, 0.2, 0.1, 0.05, 0.02, 0.01, 0.005])
    fig, ax = plt.subplots(2, 2, figsize=(W, 0.82 * W), constrained_layout=True)
    w = t[t.omega_t >= -8]
    a = ax[0, 0]
    a.plot(w.omega_t, w.n_markov, color=style.INK, ls=":", label=r"Markovian ($\alpha=1$)")
    a.plot(w.omega_t, w.n_cov, color=style.CAT[0], label="covariant")
    a.plot(w.omega_t, w.n_N1, color=style.CAT[1], ls="--", label="N1")
    a.plot(w.omega_t, w.n_N2, color=style.CAT[2], ls="-.", label="N2")
    a.set_xlabel(r"$\omega t$"); a.set_ylabel(r"Population $n_{c,k}$")
    a.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, columnspacing=1.2,
             handlelength=2.6)
    a = ax[0, 1]
    sc = 0.1 * np.abs(w.dchi) / np.abs(w.dchi).max()
    a.fill_between(w.omega_t, 0, sc, color=style.GRID, lw=0, label=r"$|\dot\chi_k|$ (arb. units)")
    a.fill_between(w.omega_t, 0, -sc, color=style.GRID, lw=0)
    a.plot(w.omega_t, w.n_N1 - w.n_cov, color=style.CAT[1], ls="--",
           label=r"$\delta n^{\mathrm{N1}}_{c,k}$")
    a.plot(w.omega_t, w.n_N2 - w.n_cov, color=style.CAT[2], ls="-.",
           label=r"$\delta n^{\mathrm{N2}}_{c,k}$")
    a.axhline(0, color=style.INK2, lw=0.6)
    a.set_xlabel(r"$\omega t$"); a.set_ylabel(r"Difference $\delta n^{X}_{c,k}$")
    a.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, columnspacing=1.2,
             handlelength=2.6)
    a = ax[1, 0]
    for al in (0.95, 0.9, 0.8, 0.7):
        g = s[np.isclose(s.alpha, al)]
        a.plot(g.theta_max, np.abs(g.n_N1 - g.n_cov) / g.n_cov, color=COL_ALPHA[al],
               ls=LS_ALPHA[al], label=rf"$\alpha={al:g}$")
    a.set_xlabel(r"Maximum rapidity $\theta_{\max}$")
    a.set_ylabel(r"Relative discrepancy $\eta_{\mathrm{N1}}$")
    a.set_ylim(0, 1); a.legend(loc="lower left", ncol=1, handlelength=3.4)
    a = ax[1, 1]
    d1, d2 = [], []
    for nu in NU:
        g = s[np.isclose(s.alpha, 1 - nu)]
        d1.append(np.abs(g.n_N1 - g.n_cov).max()); d2.append(np.abs(g.n_N2 - g.n_cov).max())
    a.loglog(NU, d1, "o--", color=style.CAT[1], ms=5, label="N1")
    a.loglog(NU, d2, "s-.", color=style.CAT[2], ms=5, label="N2")
    a.loglog(NU, d1[-1] * NU / NU[-1], color=style.INK2, lw=1.0, ls=":", label=r"$\propto 1-\alpha$")
    a.set_xlabel(r"$1-\alpha$")
    a.set_ylabel(r"Largest $|\delta n^{\mathrm{res},X}_{c,k}|$")
    a.legend(loc="upper left")
    for a, lab in zip(ax.flat, "abcd"):
        plabel(a, f"({lab})", dx=-0.19)
    save(fig, "Fig4")


# ------------------------------------------------------------------ Fig. 5
def fig5():
    d = pd.read_csv(DATA / "fig5_phase_diagram.csv")
    ALPHA = np.sort(d.alpha.unique()); THETA = np.sort(d.theta_max.unique())
    piv = lambda c: d.pivot(index="theta_max", columns="alpha", values=c).values  # noqa: E731
    ncov, n1, n2 = piv("n_cov"), piv("n_N1"), piv("n_N2")
    fig, ax = plt.subplots(1, 3, figsize=(W, 0.47 * W), sharey=True, constrained_layout=True)
    m0 = ax[0].pcolormesh(ALPHA, THETA, ncov, cmap=style.SEQ, vmin=0, shading="gouraud",
                          rasterized=True)
    cb = fig.colorbar(m0, ax=ax[0], location="top", fraction=0.06, pad=0.02)
    cb.set_label(r"$n^{\mathrm{res,cov}}_{c,k}$")
    lim = max(np.abs(n1 - ncov).max(), np.abs(n2 - ncov).max())
    for a, z, tag, lev in ((ax[1], n1, "N1", [0.2, 0.4, 0.6, 0.8]), (ax[2], n2, "N2", [0.1, 0.2, 0.4])):
        m = a.pcolormesh(ALPHA, THETA, z - ncov, cmap=style.DIV, vmin=-lim, vmax=lim,
                         shading="gouraud", rasterized=True)
        rel = np.abs(z - ncov) / ncov
        sel = ALPHA <= 0.951
        cs = a.contour(ALPHA[sel], THETA, rel[:, sel], levels=lev, colors=style.INK, linewidths=0.9)
        manual = [(0.93, 2.2), (0.86, 2.02), (0.80, 1.78), (0.86, 0.9)] if tag == "N1" else None
        a.clabel(cs, fmt="%g", fontsize=9.5, inline=True, inline_spacing=3, manual=manual)
        cb = fig.colorbar(m, ax=a, location="top", fraction=0.06, pad=0.02)
        cb.set_label(rf"$\delta n^{{\mathrm{{res}},\mathrm{{{tag}}}}}_{{c,k}}$")
        cb.set_ticks([-0.15, 0, 0.15])
    for a, lab in zip(ax, "abc"):
        a.set_xlabel(r"Fractional order $\alpha$")
        a.set_xticks([0.7, 0.8, 0.9, 1.0])
        for sp in ("top", "right"):
            a.spines[sp].set_visible(True)
        a.text(0.04, 0.045, f"({lab})", transform=a.transAxes, fontsize=FS_PANEL - 1,
               fontweight="bold", va="bottom", ha="left",
               bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85))
    ax[0].set_ylabel(r"Maximum rapidity $\theta_{\max}$")
    save(fig, "Fig5")


# ------------------------------------------------------------------ Fig. 6
def fig6():
    g = pd.read_csv(DATA / "fig6_adiabatic_gap.csv")
    v = pd.read_csv(DATA / "fig6_adiabatic_nu.csv")
    fig, ax = plt.subplots(1, 2, figsize=(W, 0.56 * W), constrained_layout=True)
    a = ax[0]
    a.loglog(g.gap_ratio, g.n_markov, color=style.INK, ls=":", lw=1.3, label=r"Markovian ($\alpha=1$)")
    a.loglog(g.gap_ratio, g.n_markov_surrogate, color=style.INK2, ls=LS_SURR, lw=1.3,
             label=r"Markovian, $T_2=T_2^{\mathrm{eff}}$")
    a.loglog(g.gap_ratio, g.n_cov, color=style.CAT[0], label="covariant")
    a.loglog(g.gap_ratio, g.n_N1, color=style.CAT[1], ls="--", label="N1")
    a.loglog(g.gap_ratio, g.n_N2, color=style.CAT[2], ls="-.", label="N2")
    n_ad = g.n_adiabatic_scalar[0]
    a.axhline(n_ad, color=style.INK2, lw=0.9, ls=(0, (1, 2)))
    a.set_ylim(5e-8, 1.0)
    a.set_xlabel(r"Gap ratio $\Delta/(\hbar\omega)$")
    a.set_ylabel(r"Residual population $n^{\mathrm{res}}_{c,k}$")
    a.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, columnspacing=1.0,
             handlelength=2.8)
    # inset: approach of the covariant model to the adiabatic plateau
    ins = a.inset_axes([0.215, 0.135, 0.40, 0.34])
    dev = np.abs(g.n_cov - n_ad)
    sel = g.gap_ratio >= 1.4
    ins.loglog(g.gap_ratio[sel], dev[sel], "o", color=style.CAT[0], ms=3.2, mfc="white", mew=0.9)
    G = np.array([2.0, 20.0])
    ins.loglog(G, dev.iloc[-1] * (G / g.gap_ratio.iloc[-1]) ** -2, color=style.INK, lw=1.0, ls="--")
    ins.text(0.95, 0.90, r"$\propto[\Delta/(\hbar\omega)]^{-2}$", transform=ins.transAxes,
             ha="right", va="top", fontsize=9.5)
    ins.set_xlabel(r"$\Delta/(\hbar\omega)$", fontsize=9.5, labelpad=2)
    ins.set_ylabel(r"$|n^{\mathrm{res,cov}}_{c,k}-n^{\mathrm{ad}}|$", fontsize=9.5, labelpad=1)
    ins.tick_params(labelsize=8.5, length=2.5, pad=2)
    ins.set_xlim(1.3, 23); ins.set_ylim(1e-4, 0.15)
    ins.set_xticks([2, 5, 10, 20]); ins.set_xticklabels(["2", "5", "10", "20"])
    ins.xaxis.set_minor_formatter(mpl.ticker.NullFormatter())
    ins.set_yticks([1e-4, 1e-3, 1e-2, 1e-1])
    ins.yaxis.set_minor_formatter(mpl.ticker.NullFormatter())
    ins.patch.set_alpha(0.0)
    a = ax[1]
    a.loglog(v.one_minus_alpha, v.n_adiabatic_scalar, color=style.CAT[0], label="scalar equation")
    a.loglog(v.one_minus_alpha, v.n_first_order, color=style.INK2, ls=":", lw=1.3,
             label=r"first order in $1-\alpha$")
    a.loglog(v.one_minus_alpha, v.n_cov_full_gap20, "o", color=style.CAT[0], ms=5, mfc="white",
             mew=1.1, label=r"covariant, $\Delta/(\hbar\omega)=20$")
    a.set_xlabel(r"$1-\alpha$")
    a.set_ylabel(r"Adiabatic-limit $n^{\mathrm{res}}_{c,k}$")
    a.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=1, handlelength=2.8)
    for a, lab in zip(ax, "ab"):
        plabel(a, f"({lab})", dx=-0.25, dy=1.03)
    save(fig, "Fig6")


# ------------------------------------------------------------------ Fig. 7
def fig7():
    d = pd.read_csv(DATA / "fig7_lzs_maps.csv")
    ALPHAS = [1.0, 0.98, 0.95, 0.9]
    PHI = np.sort(d.phi_cep.unique()); AMP = np.sort(d.a_D.unique())
    maps = {al: d[np.isclose(d.alpha, al)].pivot(index="a_D", columns="phi_cep",
                                                 values="n_res_cov").values for al in ALPHAS}
    vmax = max(m.max() for m in maps.values())
    fig, ax = plt.subplots(2, 2, figsize=(W, 0.70 * W), sharex=True, sharey=True,
                           constrained_layout=True)
    for a, al, lab in zip(ax.flat, ALPHAS, "abcd"):
        z = np.c_[maps[al], maps[al][:, :1]]
        m = a.pcolormesh(np.r_[PHI, 2 * np.pi] / np.pi, AMP, z, cmap=style.SEQ, vmin=0, vmax=vmax,
                         shading="gouraud", rasterized=True)
        a.set_title(rf"$\alpha={al:g}$", pad=4)
        a.set_xticks([0, 0.5, 1, 1.5, 2])
        plabel(a, f"({lab})", dx=-0.13, dy=1.01)
        for sp in ("top", "right"):
            a.spines[sp].set_visible(True)
    for a in ax[1]:
        a.set_xlabel(r"Carrier-envelope phase $\varphi/\pi$")
    for a in ax[:, 0]:
        a.set_ylabel(r"Field parameter $a_D$")
    cb = fig.colorbar(m, ax=ax, fraction=0.035, pad=0.02)
    cb.set_label(r"Residual population $n^{\mathrm{res}}_{c,k}$")
    save(fig, "Fig7")


# ------------------------------------------------------------------ Fig. 8
def fig8():
    d = pd.read_csv(DATA / "fig8_fringes.csv").sort_values("alpha")
    pr = pd.read_csv(DATA / "fig8_fringes_profiles.csv")
    fig, ax = plt.subplots(1, 3, figsize=(W, 0.47 * W), constrained_layout=True)
    a = ax[0]
    for al in (1.0, 0.95, 0.9, 0.8, 0.7):
        y = pr[f"cov_alpha_{al:g}"].values
        a.plot(np.r_[pr.phi_cep, 2 * np.pi] / np.pi, np.r_[y, y[0]], color=COL_ALPHA[al],
               ls=LS_ALPHA[al], label=rf"$\alpha={al:g}$")
    a.set_xlabel(r"$\varphi/\pi$"); a.set_ylabel(r"$n^{\mathrm{res,cov}}_{c,k}$")
    a.set_xticks([0, 0.5, 1, 1.5, 2])
    fig.legend(*a.get_legend_handles_labels(), loc="outside upper center", ncol=5,
               columnspacing=1.6, handlelength=2.8)
    a = ax[1]
    a.plot(d.alpha, d.dphi_max_cov / np.pi, color=style.CAT[0], label="covariant")
    a.plot(d.alpha, d.dphi_max_N1 / np.pi, color=style.CAT[1], ls="--", label="N1")
    a.axhline(0, color=style.INK2, lw=0.6)
    a.set_xlabel(r"Fractional order $\alpha$")
    a.set_ylabel(r"Fringe displacement $\delta\varphi_{\max}/\pi$"); a.legend()
    a = ax[2]
    a.plot(d.alpha, d.visibility_cov, color=style.CAT[0], label="covariant")
    a.plot(d.alpha, d.visibility_N1, color=style.CAT[1], ls="--", label="N1")
    a.set_xlabel(r"Fractional order $\alpha$"); a.set_ylabel(r"Fringe visibility $\mathcal{V}$")
    a.set_ylim(bottom=0); a.legend(loc="upper left")
    for a in ax[1:]:
        a.set_xticks([0.7, 0.8, 0.9, 1.0])
    for a, lab in zip(ax, "abc"):
        plabel(a, f"({lab})", dx=-0.36, dy=1.03)
    save(fig, "Fig8")


if __name__ == "__main__":
    setup()
    todo = [int(a) for a in sys.argv[1:]] or list(range(1, 9))
    for i in todo:
        globals()[f"fig{i}"]()
        print(f"Fig{i} written to {FIG}", flush=True)
