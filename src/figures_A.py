"""Figuras de la parte A (teoría), con el estilo común del proyecto.

  F1_geometria  (a) bolas de Fisher-Rao frente a euclídeas en el símplex de 3
                resultados; (b) distancia entre dos distribuciones con
                soportes disjuntos en función de n.
  F3_mustar     umbrales teóricos mu*_FR(n) y mu*_Euc(n) en escala log-log.

Uso (desde la raíz del repo):  python src/figures_A.py
Guarda PDF (vectorial) y PNG en figures/.
"""
from __future__ import annotations

import os
import sys

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from mu_star import mu_star_fr, mu_star_euc, DEFAULT_S, DEFAULT_ETA, DEFAULT_KAPPA  # noqa: E402

plt.style.use(os.path.join(ROOT, "style.mplstyle"))
FIG = os.path.join(ROOT, "figures")
os.makedirs(FIG, exist_ok=True)

# Colores coherentes con F4 (figures_B.py): Fisher-Rao = C1, euclídea = C3
C_FR, C_EUC = "C1", "C3"


def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(FIG, f"{name}.{ext}"))
    plt.close(fig)
    print("guardado", name)


# -----------------------------------------------------------------------------
# F1: geometría
# -----------------------------------------------------------------------------
V = np.array([[0.0, 0.0], [1.0, 0.0], [0.5, np.sqrt(3) / 2]])  # vértices del triángulo


def to2d(theta):
    return np.asarray(theta) @ V


def fr_circle(center, r, m=400):
    """Frontera de {d_FR(theta, c) = r} con d_FR = arccos(sum sqrt(theta c)):
    un círculo de radio angular r en la esfera unidad vía s = sqrt(theta)."""
    s0 = np.sqrt(center)
    A = np.linalg.svd(s0[None, :])[2][1:]
    phi = np.linspace(0, 2 * np.pi, m)
    s = np.cos(r) * s0[None, :] + np.sin(r) * (np.cos(phi)[:, None] * A[0] + np.sin(phi)[:, None] * A[1])
    theta = s ** 2
    return theta / theta.sum(1, keepdims=True)


def euc_circle(center, r, m=400):
    A = np.linalg.svd(np.ones((1, 3)))[2][1:]
    phi = np.linspace(0, 2 * np.pi, m)
    return center[None, :] + r * (np.cos(phi)[:, None] * A[0] + np.sin(phi)[:, None] * A[1])


def fig_F1():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.0, 3.6), gridspec_kw={"width_ratios": [1.0, 1.05]})

    tri = np.vstack([V, V[:1]])
    ax1.plot(tri[:, 0], tri[:, 1], "k-", lw=1)
    for v, lab, o in zip(V, [r"$e_1$", r"$e_2$", r"$e_3$"], [(-0.07, -0.05), (0.02, -0.05), (-0.02, 0.03)]):
        ax1.text(v[0] + o[0], v[1] + o[1], lab)
    r = 0.12
    for k, c in enumerate([np.array([1, 1, 1]) / 3, np.array([0.50, 0.47, 0.03])]):
        fr, eu = to2d(fr_circle(c, r)), to2d(euc_circle(c, r))
        ax1.plot(fr[:, 0], fr[:, 1], color=C_FR, lw=1.8, label="bola Fisher-Rao" if k == 0 else None)
        ax1.plot(eu[:, 0], eu[:, 1], color=C_EUC, lw=1.3, ls="--", label="bola euclídea" if k == 0 else None)
        ax1.plot(*to2d(c), "ko", ms=3)
    ax1.set_title(rf"(a) Bolas de radio {r} en $\Delta^3$")
    ax1.set_aspect("equal")
    ax1.axis("off")
    ax1.legend(loc="upper left", bbox_to_anchor=(-0.02, 1.0))

    ns = 2 * np.unique(np.logspace(0.5, 4, 40).astype(int))
    ax2.semilogx(ns, np.full(ns.shape, np.pi / 2), color=C_FR, lw=1.8, label=r"$d_{\mathrm{FR}}(p,q)=\pi/2$")
    ax2.semilogx(ns, 2 / np.sqrt(ns), color=C_EUC, lw=1.8, ls="--", label=r"$\|p-q\|_2=2/\sqrt{n}$")
    ax2.set_xlabel(r"dimensión $n$")
    ax2.set_ylabel("distancia")
    ax2.set_ylim(0, 1.8)
    ax2.set_title("(b) Dos distribuciones con soportes disjuntos")
    ax2.legend(loc="center right")
    fig.tight_layout()
    save(fig, "F1_geometria")


# -----------------------------------------------------------------------------
# F3: umbrales teóricos
# -----------------------------------------------------------------------------
def fig_F3(T_main=0.8, T_band=(0.7, 1.2)):
    ns = np.unique(np.logspace(1, 4, 13).astype(int))

    def curves(T):
        fr = np.array([mu_star_fr(n, T, DEFAULT_ETA, DEFAULT_KAPPA, DEFAULT_S) for n in ns])
        eu = np.array([mu_star_euc(n, T, DEFAULT_ETA, DEFAULT_KAPPA, DEFAULT_S) for n in ns])
        return fr, eu

    fr, eu = curves(T_main)
    fr_lo, eu_lo = curves(T_band[1])
    fr_hi, eu_hi = curves(T_band[0])
    sf = np.polyfit(np.log(ns), np.log(fr), 1)[0]
    se = np.polyfit(np.log(ns), np.log(eu), 1)[0]

    fig, ax = plt.subplots()
    ax.fill_between(ns, fr_lo, fr_hi, color=C_FR, alpha=0.15, lw=0)
    ax.fill_between(ns, eu_lo, eu_hi, color=C_EUC, alpha=0.15, lw=0)
    ax.loglog(ns, fr, "o-", color=C_FR, label=r"$\mu^*_{\mathrm{FR}}$ (Teorema 1)")
    ax.loglog(ns, eu, "s--", color=C_EUC, label=r"$\mu^*_{\mathrm{Euc}}$ (cota euclídea)")
    ax.text(ns[7], fr[7] * 4, rf"pendiente $\approx {sf:.2f}$", color=C_FR, fontsize=8.5, ha="right")
    ax.text(ns[7], eu[7] / 6, rf"pendiente $\approx {se:.2f}$", color=C_EUC, fontsize=8.5, ha="left")
    ax.set_xlabel(r"dimensión $n$")
    ax.set_ylabel(r"umbral $\mu^*$")
    ax.legend(loc="upper left")
    fig.tight_layout()
    save(fig, "F3_mustar")
    print(f"pendientes: FR={sf:.3f}  Euc={se:.3f}")


if __name__ == "__main__":
    fig_F1()
    fig_F3()
