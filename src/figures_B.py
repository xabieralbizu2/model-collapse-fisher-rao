"""
figures_B.py -- Figuras F2, F4 y F5 y tabla de umbrales (Miembro B).

  F4  mu_emp(n) (nivel 1, con IC bootstrap entre semillas), mu del equilibrio de la
      EDO (límite de datos infinitos), y mu*_FR(n), mu*_Euc(n) de A.
  F2  EDO con perturbaciones: d_FR(theta(t), theta_e) frente a la cota (8) del
      Teorema 1 (n = 10, mu = 2 mu*_FR), y contraste con mu pequeños sin garantía.
  F5  Ablación acumular frente a reemplazar.

Criterio de "no colapso" (acordar con A y C):
  principal  d_FR(Theta_K, theta_0) <= EPS (0.1), mediana entre semillas, última generación
  robustez   tail_min_ratio >= 0.5  (todos los tokens conservan al menos la mitad de su masa)

Uso: python src/figures_B.py      (lee results/level1.csv, escribe figures/ y results/)
"""

from __future__ import annotations

import math
import os
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mu_star as A                                   # noqa: E402
from metrics import zipf, d_fr                         # noqa: E402
import ode                                             # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
plt.style.use(os.path.join(ROOT, "style.mplstyle"))
FIG = os.path.join(ROOT, "figures")
os.makedirs(FIG, exist_ok=True)

T, ETA, KAPPA, S = A.DEFAULT_T, A.DEFAULT_ETA, A.DEFAULT_KAPPA, A.DEFAULT_S
EPS = 0.1
TAIL = 0.5
NS = [10, 100, 1000]


# ----------------------------------------------------------------------------
# Umbrales empíricos
# ----------------------------------------------------------------------------

def threshold(mus: np.ndarray, vals: np.ndarray, crit: float, below: bool) -> float:
    """Menor mu con vals <= crit (below) o >= crit, interpolando en log-log."""
    ok = vals <= crit if below else vals >= crit
    if not ok.any():
        return math.inf
    i = int(np.argmax(ok))
    if i == 0:
        return float(mus[0])
    x0, x1 = math.log(mus[i - 1]), math.log(mus[i])
    y0, y1 = math.log(max(vals[i - 1], 1e-300)), math.log(max(vals[i], 1e-300))
    c = math.log(crit)
    return math.exp(x0 + (c - y0) * (x1 - x0) / (y1 - y0)) if y1 != y0 else math.exp(x1)


def emp_threshold(df: pd.DataFrame, n: int, col: str, crit: float, below: bool,
                  B: int = 1000, seed: int = 0) -> tuple[float, float, float]:
    """Umbral con la mediana entre semillas y IC 95 % por bootstrap de semillas."""
    sub = df[(df.n == n)]
    piv = sub.pivot_table(index="seed", columns="mu", values=col)
    mus = piv.columns.to_numpy(float)
    X = piv.to_numpy()
    point = threshold(mus, np.median(X, axis=0), crit, below)
    rng = np.random.default_rng(seed)
    bs = [threshold(mus, np.median(X[rng.integers(0, len(X), len(X))], axis=0), crit, below)
          for _ in range(B)]
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return point, lo, hi


def ode_threshold(n: int, crit: float = EPS) -> float:
    """mu con d_FR(theta_e(mu), theta_0) = crit (equilibrio de la EDO, datos infinitos)."""
    th0 = zipf(n, S)
    f = lambda m: d_fr(ode.equilibrium(th0, T, m), th0) - crit
    lo, hi = 1e-2, 1e3
    for _ in range(60):
        mid = math.sqrt(lo * hi)
        lo, hi = (lo, mid) if f(mid) <= 0 else (mid, hi)
    return hi


# ----------------------------------------------------------------------------
# F4
# ----------------------------------------------------------------------------

def fig_F4(df: pd.DataFrame) -> pd.DataFrame:
    last = df[(df.gen == df.gen.max()) & (df["mode"] == "accumulate")]
    rows = []
    for n in NS:
        e, elo, ehi = emp_threshold(last, n, "d_fr", EPS, below=True)
        t, tlo, thi = emp_threshold(last, n, "tail_min_ratio", TAIL, below=False)
        rows.append(dict(
            n=n, delta=zipf(n, S).min(),
            mu_emp=e, mu_emp_lo=elo, mu_emp_hi=ehi,
            mu_emp_tail=t, mu_emp_tail_lo=tlo, mu_emp_tail_hi=thi,
            mu_ode=ode_threshold(n),
            mu_star_FR=A.mu_star_fr(n, T, ETA, KAPPA, S),
            mu_star_Euc=A.mu_star_euc(n, T, ETA, KAPPA, S),
        ))
    tab = pd.DataFrame(rows)
    tab["FR_over_emp"] = tab.mu_star_FR / tab.mu_emp
    tab["Euc_over_emp"] = tab.mu_star_Euc / tab.mu_emp
    tab.to_csv(os.path.join(ROOT, "results", "thresholds_F4.csv"), index=False)

    fig, ax = plt.subplots()
    n = tab.n.to_numpy()
    ax.plot(n, tab.mu_star_FR, "o-", color="C1", label=r"$\mu^*_{FR}(n)$ (Teorema 1)")
    ax.plot(n, tab.mu_star_Euc, "s--", color="C3", label=r"$\mu^*_{Euc}(n)$ (cota euclídea)")
    ax.errorbar(n, tab.mu_emp, yerr=[tab.mu_emp - tab.mu_emp_lo, tab.mu_emp_hi - tab.mu_emp],
                fmt="D-", color="C0", capsize=3,
                label=rf"$\mu_{{emp}}(n)$: $d_{{FR}}(\Theta_K,\theta_0)\leq{EPS}$")
    ax.errorbar(n, tab.mu_emp_tail,
                yerr=[tab.mu_emp_tail - tab.mu_emp_tail_lo, tab.mu_emp_tail_hi - tab.mu_emp_tail],
                fmt="v:", color="C2", capsize=3,
                label=rf"$\mu_{{emp}}(n)$: $\min_i \Theta_i/\theta_{{0,i}}\geq{TAIL}$")
    ax.plot(n, tab.mu_ode, "x", color="k", ms=7, label="equilibrio de la EDO (datos infinitos)")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel(r"número de resultados $n$")
    ax.set_ylabel(r"proporción humano/sintético $\mu$")
    ax.set_xticks(NS); ax.set_xticklabels([str(v) for v in NS])
    ax.set_title(rf"Zipf $s={S}$, $T={T}$, $\eta=10^{{-3}}$, $\kappa={KAPPA}$")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=1)
    fig.savefig(os.path.join(FIG, "F4_umbrales.pdf"))
    fig.savefig(os.path.join(FIG, "F4_umbrales.png"), dpi=150)
    plt.close(fig)
    return tab


# ----------------------------------------------------------------------------
# F2
# ----------------------------------------------------------------------------

def fig_F2() -> dict:
    n = 10
    th0 = zipf(n, S)
    init = np.full(n, 1e-3); init[0] = 1 - 1e-3 * (n - 1)     # modelo casi colapsado
    mu_s = A.mu_star_fr(n, T, ETA, KAPPA, S)
    mu = 2 * mu_s
    bp = ode.bound_params(th0, T, mu, ETA, KAPPA)
    t_end = 120 / (1 + mu)

    fig, axs = plt.subplots(1, 2, figsize=(7.6, 3.2))
    ax = axs[0]
    info = dict(mu=mu, mu_star=mu_s, eps_FR=bp.eps_FR, lam=bp.lam)
    for kind, c, ls in [("none", "C5", ":"), ("random", "C0", "-"), ("adversarial", "C1", "-")]:
        eps = ode.make_perturbation(kind, n, ETA, mu, seed=1)
        t, Y = ode.integrate(init, th0, T, mu, eps, t_end)
        d = np.array([d_fr(y / y.sum(), bp.theta_e) for y in Y])
        b = ode.theorem1_bound(t, Y, bp)
        m = ~np.isnan(b)
        info[f"viol_{kind}"] = int(np.sum(d[m] > b[m]))
        info[f"final_d_{kind}"] = float(d[-1])
        lab = {"none": r"$\varepsilon=0$", "random": r"$\varepsilon$ aleatoria",
               "adversarial": r"$\varepsilon$ adversaria"}[kind]
        ax.plot((1 + mu) * t[1:], np.maximum(d[1:], 1e-12), ls, color=c, label=lab)
        if kind == "adversarial":
            ax.plot((1 + mu) * t[m], b[m], "-", color="k", lw=2, label="cota (8)")
    ax.axhline(bp.eps_FR, color="k", ls="--", lw=0.8)
    ax.text(2e-2, bp.eps_FR * 1.6, r"$\epsilon_{FR}$ (radio final de la cota)", ha="left", va="bottom",
            fontsize=8)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_ylim(1e-9, 2)
    ax.set_xlabel(r"$(1+\mu)\,t$")
    ax.set_ylabel(r"$d_{FR}(\theta(t),\theta_e)$")
    ax.set_title(rf"(a) $n={n}$, $\mu=2\mu^*_{{FR}}\approx{mu:.0f}$")
    ax.legend(loc="lower left")

    ax = axs[1]
    for mu2, c in [(0.3, "C3"), (1.0, "C2"), (3.0, "C0"), (30.0, "C4")]:
        th_e = ode.equilibrium(th0, T, mu2)
        eps = ode.make_perturbation("adversarial", n, ETA, mu2)
        t, Y = ode.integrate(init, th0, T, mu2, eps, 40 / (1 + mu2))
        d = np.array([d_fr(y / y.sum(), th_e) for y in Y])
        d0 = np.array([d_fr(y / y.sum(), th0) for y in Y])
        ax.plot((1 + mu2) * t[1:], d[1:], "-", color=c, label=rf"$\mu={mu2:g}$")
        ax.plot((1 + mu2) * t[1:], d0[1:], ":", color=c)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_ylim(1e-6, 2)
    ax.set_xlabel(r"$(1+\mu)\,t$")
    ax.set_ylabel(r"$d_{FR}$ a $\theta_e$ (—) y a $\theta_0$ (···)")
    ax.set_title(r"(b) $\mu\ll\mu^*_{FR}$: sin garantía, converge igual")
    ax.legend(loc="lower left", ncol=2)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "F2_cota_teorema1.pdf"))
    fig.savefig(os.path.join(FIG, "F2_cota_teorema1.png"), dpi=150)
    plt.close(fig)
    return info


# ----------------------------------------------------------------------------
# F5
# ----------------------------------------------------------------------------

def fig_F5(df: pd.DataFrame) -> None:
    last = df[df.gen == df.gen.max()]
    fig, axs = plt.subplots(1, 2, figsize=(7.6, 3.0))
    for n, c in zip(NS, ["C0", "C1", "C2"]):
        for mode, ls, mk in [("accumulate", "-", "o"), ("replace", "--", "x")]:
            g = last[(last.n == n) & (last["mode"] == mode)].groupby("mu")
            med = g.median(numeric_only=True)
            lab = f"n={n}, {'acumular' if mode == 'accumulate' else 'reemplazar'}"
            axs[0].plot(med.index, med.d_fr, ls, marker=mk, color=c, ms=3, label=lab)
            axs[1].plot(med.index, med.tail_min_ratio, ls, marker=mk, color=c, ms=3)
    axs[0].axhline(EPS, color="k", lw=0.8, ls=":")
    axs[0].set_yscale("log"); axs[0].set_ylabel(r"$d_{FR}(\Theta_K,\theta_0)$")
    axs[1].set_ylabel(r"$\min_i \Theta_{K,i}/\theta_{0,i}$")
    for ax in axs:
        ax.set_xscale("log"); ax.set_xlabel(r"$\mu$")
    axs[0].legend(fontsize=7, ncol=1)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "F5_acumular_vs_reemplazar.pdf"))
    fig.savefig(os.path.join(FIG, "F5_acumular_vs_reemplazar.png"), dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    df = pd.read_csv(os.path.join(ROOT, "results", "level1.csv"))
    tab = fig_F4(df)
    pd.set_option("display.width", 200)
    print(tab.to_string(float_format=lambda v: f"{v:.3g}"))
    info = fig_F2()
    print("F2:", {k: (f"{v:.3g}" if isinstance(v, float) else v) for k, v in info.items()})
    fig_F5(df)
    print("Figuras en", FIG)
