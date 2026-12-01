"""P3 -- summary figure of the robustness scans (new Fig. 9 of the manuscript, Section 7.8).

Reads revision/results/P3_all.csv (written by p3_scans.py); nothing is recomputed.
Output: revision/figures/FigR1.pdf / .png (copied into the manuscript folder as Fig9.pdf).
"""
from _common import *  # noqa: F401,F403
import pandas as pd
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FixedFormatter, NullFormatter
from fracdirac import style
import p4_figures as p4

PANELS = [
    ("S1_pulse_duration", r"Pulse duration $\omega\tau_p$", False),
    ("S2_relaxation", r"Dephasing time $\omega T_2$ ($T_1=2T_2$)", True),
    ("S3_memory_time", r"Memory time $\omega\tau_m$", True),
    ("S4_initial_state", r"Initial inversion $|w^{\mathrm{eq}}_k|$ at the gap edge", False),
    ("S5_momentum_offset", r"Momentum offset $\hbar v_Fk/\Delta$", False),
]
ALPHAS = (0.95, 0.9, 0.8)
MK = {0.95: "o", 0.9: "s", 0.8: "^"}


def main():
    p4.setup()
    d = pd.read_csv(RES / "P3_all.csv")
    fig, ax = plt.subplots(2, 3, figsize=(p4.W, 0.64 * p4.W), constrained_layout=True)
    ax = ax.ravel()
    for a, (scan, xlabel, logx) in zip(ax, PANELS):
        s = d[d.scan == scan]
        col = "excess_ratio_cov_N1" if scan == "S4_initial_state" else "ratio_cov_N1"
        for al in ALPHAS:
            q = s[s.alpha == al]
            band = q.groupby("value")[col].agg(["min", "max"]).sort_index()
            a.fill_between(band.index, band["min"], band["max"], color=p4.COL_ALPHA[al], alpha=0.13,
                           lw=0, zorder=1)
            m = q[q.a_D == 2.0].sort_values("value")
            a.plot(m.value, m[col], color=p4.COL_ALPHA[al], ls=p4.LS_ALPHA[al], marker=MK[al], ms=5,
                   zorder=3)
            if scan == "S4_initial_state":       # ratio of the total populations, thermal background included
                a.plot(m.value, m.ratio_cov_N1, color=p4.COL_ALPHA[al], ls=p4.LS_ALPHA[al], lw=0.9,
                       marker=MK[al], ms=5, mfc="white", zorder=2)
        a.axhline(1.0, color=style.INK2, lw=0.8, ls=":", zorder=0)
        a.set_yscale("log"); a.set_ylim(0.9, 14)
        if logx:
            a.set_xscale("log")
            v = sorted(s.value.unique())
            a.xaxis.set_major_locator(FixedLocator(v))
            a.xaxis.set_major_formatter(FixedFormatter([f"{x:g}" for x in v]))
            a.xaxis.set_minor_formatter(NullFormatter()); a.xaxis.set_minor_locator(FixedLocator([]))
        else:
            a.set_xticks(sorted(s.value.unique()))
        a.yaxis.set_major_locator(FixedLocator([1, 2, 3, 5, 10]))
        a.yaxis.set_major_formatter(FixedFormatter(["1", "2", "3", "5", "10"]))
        a.yaxis.set_minor_formatter(NullFormatter())
        a.set_xlabel(xlabel)
    ax[3].invert_xaxis()
    ax[3].text(0.96, 0.97, "open symbols: thermal\nbackground included", transform=ax[3].transAxes,
               fontsize=p4.FS_LEG - 1.5, va="top", ha="right", color=style.INK)
    # (f) field dependence at the parameters of set A
    a = ax[5]
    base = d[(d.scan == "S5_momentum_offset") & (d.value == 0.0)]
    for al in ALPHAS:
        m = base[base.alpha == al].sort_values("a_D")
        a.plot(m.a_D, m.ratio_cov_N1, color=p4.COL_ALPHA[al], ls=p4.LS_ALPHA[al], marker=MK[al], ms=5,
               label=rf"$\alpha={al:g}$")
    a.axhline(1.0, color=style.INK2, lw=0.8, ls=":", zorder=0)
    a.set_yscale("log"); a.set_ylim(0.9, 14)
    a.yaxis.set_major_locator(FixedLocator([1, 2, 3, 5, 10]))
    a.yaxis.set_major_formatter(FixedFormatter(["1", "2", "3", "5", "10"]))
    a.yaxis.set_minor_formatter(NullFormatter())
    a.set_xticks([0.5, 1, 2, 3]); a.set_xlabel(r"Field parameter $a_D$ (set A)")
    a.legend(loc="upper right", frameon=False)
    for i, (a, lab) in enumerate(zip(ax, "abcdef")):
        if i % 3 == 0:
            a.set_ylabel(r"$n^{\mathrm{res,cov}}_{c,k}\,/\,n^{\mathrm{res,N1}}_{c,k}$")
        p4.plabel(a, f"({lab})", dx=-0.12, dy=1.02)
    style.save(fig, "FigR1", outdir=FIG)
    print("FigR1 written to", FIG)


if __name__ == "__main__":
    main()
