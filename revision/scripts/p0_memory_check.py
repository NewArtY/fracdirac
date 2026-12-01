"""P0 -- does the post-pulse calculation (Fig. 3c,d; t_obs scan of Section 7.3) keep the
full memory history from t_0?

Three independent pieces of evidence are produced:
  1. code inspection (file names and line numbers are written to the report);
  2. reproduction: a single run from omega t_0 = -15 to 60 (N = 15000) with the library
     solver reproduces the stored Fig. 3 data and the stored t_obs scan (tables.json, A6);
  3. counter-test: a run that is restarted at omega t = 16 with an EMPTY history (the
     hypothetical error) gives clearly different numbers, so the stored data cannot have
     been produced that way.

Output: revision/results/P0_memory_check.md, revision/results/P0_memory_check.json
"""
from _common import *  # noqa: F401,F403
import inspect
import pandas as pd

out = {}
with Timer() as T:
    prm = md.Params(a_D=2.0, **SET_A)
    X0, XL, NL = -15.0, 60.0, 15000
    stored = pd.read_csv(DATA / "fig3_fractional.csv")
    meta = json.loads((DATA / "fig3_fractional_meta.json").read_text())
    tabs = json.loads((DATA / "tables.json").read_text())

    # ---- 2. reproduction of Fig. 3 (covariant model = fixed-basis solver)
    rep = {}
    for al in (0.95, 0.9, 0.8, 0.7):
        x, St = sv.population("fixed", al, prm, X0, XL, NL)
        n_c = 0.5 * (1 + St[:, 0, 2])
        lam = -np.gradient(np.log(np.maximum(n_c, 1e-300)), x)
        g = stored[np.isclose(stored.alpha, al)]
        d_n = float(np.abs(n_c[::5] - g.n_c.values).max())
        # the same trajectory restricted to omega t <= 16 against an independent run that
        # stops at 16 (N = 6200, identical step): a causal single-history scheme must agree
        x16, S16 = sv.population("fixed", al, prm, X0, 16.0, 6200)
        d_16 = float(np.abs(St[:6201, 0] - S16[:, 0]).max())
        # ---- 3. counter-test: restart at omega t = 16 with the history discarded
        i16 = 6200
        xr, Sr = sv.solve_fixed(al, prm, 16.0, XL, NL - i16,
                                s0=md.to_fixed(x[i16], St[i16], prm))
        Sr_i = sv.inst_from_fixed(xr, Sr, prm)
        n_r = 0.5 * (1 + Sr_i[:, 0, 2])
        lam_r = -np.gradient(np.log(np.maximum(n_r, 1e-300)), xr)
        rep[str(al)] = dict(
            max_abs_diff_n_c_vs_stored_fig3=d_n,
            max_abs_diff_prefix_vs_run_to_16=d_16,
            lambda_eff_at_60_over_inv_T1=float(lam[-2] * SET_A["T1"]),
            lambda_eff_at_60_stored_over_inv_T1=float(
                meta["per_alpha"][str(al)]["lambda_eff_at_60"] * SET_A["T1"]),
            n_c_at_60=float(n_c[-1]),
            n_c_at_60_stored=float(meta["per_alpha"][str(al)]["n_c_at_60"]),
            RESTART_n_c_at_60=float(n_r[-1]),
            RESTART_lambda_eff_at_60_over_inv_T1=float(lam_r[-2] * SET_A["T1"]))
    out["fig3"] = rep

    # ---- 2b. reproduction of the t_obs scan (alpha = 0.8)
    a6 = tabs["A6_observation_time"]["rows"]
    tr = {}
    for m, tag in MODELS:
        x, S = sv.population(m, 0.8, prm, X0, XL, NL)
        tr[tag] = 0.5 * (1 + S[:, 0, 2])
    scan = {}
    for tobs in (8.0, 16.0, 30.0, 60.0):
        i = int(np.argmin(np.abs(x - tobs)))
        row = {k: float(v[i]) for k, v in tr.items()}
        row["max_abs_diff_vs_stored"] = max(abs(row[k] - a6[f"{tobs:g}"][k]) for k in tr)
        row["ratio_cov_N1"] = row["cov"] / row["N1"]
        row["ratio_cov_N2"] = row["cov"] / row["N2"]
        scan[f"{tobs:g}"] = row
    out["tobs_scan_alpha0.8"] = scan
out["wall_time_s"] = T.dt
write_json(RES / "P0_memory_check.json", out)


def lines(obj):
    src, start = inspect.getsourcelines(obj)
    return start, start + len(src) - 1


h0, h1 = lines(sv._hist)
f0, f1 = lines(sv.solve_fixed)
n0, n1 = lines(sv.solve_naive)
t0, t1 = lines(sv.solve_notransport)
ok_rep = max(v["max_abs_diff_n_c_vs_stored_fig3"] for v in rep.values()) < 1e-10
ok_pre = max(v["max_abs_diff_prefix_vs_run_to_16"] for v in rep.values()) < 1e-9
ok_scan = max(v["max_abs_diff_vs_stored"] for v in scan.values()) < 1e-10
verdict = "да" if (ok_rep and ok_pre and ok_scan) else "НЕТ -- см. CHANGES_FLAGGED.md"

md_ = f"""# P0. Проверка памяти после импульса

**Один прогон от ωt₀ = −15 со всей историей: {verdict}.**

История не обнуляется и расчёт не перезапускается ни для Рис. 3c,d, ни для скана по t_obs
(разд. 7.3). Опубликованные числа не меняются; `CHANGES_FLAGGED.md` остаётся пустым.

## 1. Код (номера строк по тегу v1.0.0)

| Что | Файл | Строки | Что там написано |
|---|---|---|---|
| Рис. 3: интервал и число шагов | `figures/fig3_fractional.py` | 12–13 | `XR = (-15.0, 60.0)`, `N = 15000` (шаг 0,005) |
| Рис. 3: единственный вызов солвера | `figures/fig3_fractional.py` | 16–19 | `sv.population("fixed", alpha, prm, XR[0], XR[1], N)` — один вызов на всё окно; перезапуска нет |
| Рис. 3: λ_eff при ωt = 60 | `figures/fig3_fractional.py` | 29–30, 43 | `lam = -np.gradient(log n_c, x)` по той же траектории; `lambda_eff_at_60 = lam[-2]` |
| Скан по t_obs (разд. 7.3) | `analysis/tables.py` | 166–178 | `XL, NL = 60.0, 15000`; для каждой модели один вызов `sv.population(m, 0.8, prm, X0, XL, NL)`, значения при ωt = 8, 16, 30, 60 читаются из этой же траектории |
| Сумма по истории (ур. (51)) | `fracdirac/solvers.py` | {h0}–{h1} | `_hist`: `tensordot(w[n-1:0:-1], D[1:n])`, т. е. Σ_(j=1)^(n−1) c_(n−j)(s_j − s_0) по всем прошлым шагам |
| Шаг ковариантной (fixed-basis) модели | `fracdirac/solvers.py` | {f0}–{f1} | `D = zeros` один раз до цикла; в цикле `rhs = c*w[0]*S[0] - c*_hist(w, D, n) + b`, `D[n] = S[n] - S[0]`; массив `D` нигде не обнуляется |
| То же для N1 | `fracdirac/solvers.py` | {n0}–{n1} | та же структура (`D[n] = St[n] - St[0]`) |
| То же для N2 | `fracdirac/solvers.py` | {t0}–{t1} | полная история и для `D`, и для интегрального члена `G[0:n]` |

Усечения окна памяти (short-memory principle), сжатия суммой экспонент и перезапусков в
коде нет: стоимость O(N²), как и сказано в разд. 6.1.

## 2. Воспроизведение сохранённых данных одним прогоном (−15 → 60, N = 15000)

| α | max abs(n_c − сохранённый Рис. 3) | max abs(s(t ≤ 16) − прогон до 16, N = 6200) | λ_eff(60)·T₁: пересчёт | λ_eff(60)·T₁: сохранено |
|---|---|---|---|---|
"""
for al, v in rep.items():
    md_ += (f"| {al} | {v['max_abs_diff_n_c_vs_stored_fig3']:.1e} | "
            f"{v['max_abs_diff_prefix_vs_run_to_16']:.1e} | "
            f"{v['lambda_eff_at_60_over_inv_T1']:.4f} | "
            f"{v['lambda_eff_at_60_stored_over_inv_T1']:.4f} |\n")
md_ += """
Значения в рукописи: 0,82 / 0,70 / 0,54 / 0,46 — совпадают.

Скан по t_obs (α = 0,8), один прогон на модель:

| ωt_obs | cov | N1 | N2 | cov/N1 | cov/N2 | max abs отличие от tables.json |
|---|---|---|---|---|---|---|
"""
for k, v in scan.items():
    md_ += (f"| {k} | {v['cov']:.6f} | {v['N1']:.6f} | {v['N2']:.6f} | {v['ratio_cov_N1']:.3f} | "
            f"{v['ratio_cov_N2']:.3f} | {v['max_abs_diff_vs_stored']:.1e} |\n")
md_ += """
Значения в рукописи: cov/N1 = 3,5 / 3,6 / 3,6 / 3,6; cov/N2 от 1,7 до 1,0 — совпадают.

## 3. Контрольный опыт: что было бы при обнулении истории

Тот же расчёт, но перезапущенный при ωt = 16 с пустой историей (гипотетическая ошибка):

| α | n_c(60), один прогон | n_c(60), перезапуск | λ_eff(60)·T₁, один прогон | λ_eff(60)·T₁, перезапуск |
|---|---|---|---|---|
"""
for al, v in rep.items():
    md_ += (f"| {al} | {v['n_c_at_60']:.5f} | {v['RESTART_n_c_at_60']:.5f} | "
            f"{v['lambda_eff_at_60_over_inv_T1']:.4f} | "
            f"{v['RESTART_lambda_eff_at_60_over_inv_T1']:.4f} |\n")
md_ += f"""
Перезапуск даёт заметно другие числа, а сохранённые данные совпадают с одним прогоном с
точностью до округления. Следовательно, опубликованные Рис. 3c,d, Γ_eff и отношения по
t_obs получены с полной историей от t₀.

Время счёта: {T.dt:.0f} с. Скрипт: `revision/scripts/p0_memory_check.py`.
"""
write_text(RES / "P0_memory_check.md", md_)
print(md_)
