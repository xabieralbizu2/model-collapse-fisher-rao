"""Figuras F6, F7, F8 y F10 (Miembro C), con el estilo común. Salida: figures/ en PDF y PNG."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
RES, FIG = ROOT / "results" / "bigramas", ROOT / "figures"
FIG.mkdir(exist_ok=True)

# Colores del ciclo de style.mplstyle y rampa ordinal azul para mu.
CAT = ["#1f4e79", "#c0504d", "#2e8b57", "#d98c1f"]
RAMP = ["#9dc8f7", "#519ced", "#2370cd", "#0e3d7e"]
INK, INK2, GRID = "#1f1f1f", "#6b6b6b", "#e3e3e3"

plt.style.use(ROOT / "style.mplstyle")
plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "lines.markersize": 5})


def save(fig, name):
    fig.savefig(FIG / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(FIG / f"{name}.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def mu_x(mu):
    """Eje x: mu=0 se dibuja a la izquierda de 0.1 en escala logarítmica."""
    return np.where(np.asarray(mu) == 0, 0.05, mu)


def set_mu_axis(ax):
    ax.set_xscale("log")
    ax.set_xticks([0.05, 0.1, 0.25, 0.5, 1, 2, 4, 8])
    ax.set_xticklabels(["0", "0,1", "0,25", "0,5", "1", "2", "4", "8"])
    ax.minorticks_off()
    ax.set_xlabel("proporción de datos humanos μ (humanos / sintéticos)")


sweep = pd.read_csv(RES / "sweep.csv")
ode = pd.read_csv(RES / "ode_prediction.csv")
rows = pd.read_csv(RES / "row_sampling_check.csv")
thr = pd.read_csv(RES / "thresholds.csv")
bound = pd.read_csv(RES / "theorem_bound.csv")
reg = pd.read_csv(RES / "regularizer.csv")

# ---------- F6a: dinámica por generación ----------
fig, ax = plt.subplots(figsize=(5.6, 3.2))
sub = sweep[(sweep.n == 300) & (sweep["T"] == 0.7)]
for col, mu in zip(RAMP, [0.0, 0.25, 1.0, 4.0]):
    g = sub[sub.mu == mu].groupby("gen").entropy_ratio
    m, lo, hi = g.mean(), g.min(), g.max()
    ax.fill_between(m.index, lo, hi, color=col, alpha=0.25, linewidth=0)
    ax.plot(m.index, m.values, color=col)
    ax.annotate(f"μ = {str(mu).replace('.', ',').rstrip('0').rstrip(',')}", (30, m.values[-1]),
                xytext=(6, 0), textcoords="offset points", va="center", color=INK, fontsize=8)
ax.axhline(0.9, color=INK2, lw=1, ls=(0, (4, 3)))
ax.text(12, 0.893, "criterio: 90 % de la entropía humana", color=INK2, fontsize=7.5, va="top")
ax.set_xlim(0, 30)
ax.set_ylim(0.3, 1.0)
ax.set_xlabel("generación k")
ax.set_ylabel("entropía del modelo / entropía humana")
save(fig, "F6_bigramas_dinamica")

# ---------- F6b: estado final frente a mu, simulación y ecuación diferencial ----------
fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.2), sharey=True)
fin = sweep[sweep.gen == 30].groupby(["n", "T", "mu"]).entropy_ratio.mean().reset_index()
for ax, T in zip(axes, [0.7, 0.85]):
    for col, n in zip(CAT, [100, 300, 1000]):
        s = fin[(fin.n == n) & (fin["T"] == T)]
        o = ode[(ode.n == n) & (ode["T"] == T)]
        ax.plot(mu_x(s.mu), s.entropy_ratio, color=col, marker="o", label=f"simulación, n = {n}")
        ax.plot(mu_x(o.mu), o.entropy_ratio_ode, color=col, lw=1.2, ls=(0, (3, 2)))
    if T == 0.7:
        r = rows.groupby("mu").entropy_ratio.mean()
        ax.plot(mu_x(r.index), r.values, ls="none", marker="s", mfc="white", mec=INK, ms=5,
                label="n = 300, contextos repartidos\ncomo en el texto humano")
    ax.axhline(0.9, color=INK2, lw=1, ls=(0, (4, 3)))
    set_mu_axis(ax)
    ax.set_xlabel("")
    ax.set_title(f"temperatura T = {str(T).replace('.', ',')}", loc="left", color=INK)
axes[0].set_ylabel("entropía / entropía humana (gen. 30)")
axes[0].plot([], [], color=INK2, lw=1.2, ls=(0, (3, 2)), label="ecuación diferencial (sin ruido)")
axes[0].legend(loc="lower right", frameon=False, fontsize=7)
fig.supxlabel("proporción de datos humanos μ (humanos / sintéticos)", fontsize=9, color=INK)
fig.tight_layout()
save(fig, "F7_bigramas_final")

# ---------- F6c: umbral empírico frente a la cota del Teorema 1 ----------
fig, ax = plt.subplots(figsize=(5.6, 3.4))
t90 = thr[thr.crit == 0.9].groupby(["T", "n"]).mu_emp.mean().reset_index()
for col, T in zip(CAT, [0.7, 0.85]):
    e = t90[t90["T"] == T]
    b = bound[bound["T"] == T]
    lab = str(T).replace(".", ",")
    ax.plot(e.n, e.mu_emp, color=col, marker="o", label=f"umbral observado, T = {lab}")
    ax.plot(b.n, b.bound_median, color=col, marker="D", ls=(0, (4, 2)), lw=1.5,
            label=f"cota inferior del Teorema 1 (mediana por contexto), T = {lab}")
b = bound[bound["T"] == 0.7]
ax.plot(b.n, b.bound_global, color=INK2, lw=1, ls=":", label="(n + 1)·n / T, T = 0,7 (filas completas)")
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xticks([100, 300, 1000])
ax.set_xticklabels(["100", "300", "1000"])
ax.minorticks_off()
ax.set_xlabel("tamaño del vocabulario n")
ax.set_ylabel("proporción de datos humanos μ")
ax.set_ylim(0.5, 3e8)
ax.annotate("", xy=(300, 3.6), xytext=(300, 6e6),
            arrowprops=dict(arrowstyle="<->", color=INK2, lw=1))
ax.text(330, 4e3, "≈ 6 órdenes\nde magnitud", color=INK, fontsize=8, va="center")
ax.legend(loc="upper left", bbox_to_anchor=(0, -0.2), frameon=False, fontsize=7.5, ncol=1)
save(fig, "F8_bigramas_umbral")

# ---------- F7: regularizador ----------
fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.2))
base = sweep[(sweep.n == 300) & (sweep["T"] == 0.7) & (sweep.gen == 30) & (sweep.mu >= 0.5)]
base = base.groupby("mu")[["entropy_ratio", "dfr"]].mean()
r30 = reg[(reg.gen == 30) & (reg.kind == "reg") & (reg.mu == 0.5)]
series = [("oraculo", "regularizador, referencia = P0 exacta", CAT[1], "s"),
          ("R=500k", "regularizador, referencia con 500 000 tokens", CAT[2], "^"),
          ("R=20k", "regularizador, referencia con 20 000 tokens", CAT[3], "v")]
for ax, metric, ylab in zip(axes, ["entropy_ratio", "dfr"],
                            ["entropía / entropía humana (gen. 30)", "distancia de Fisher–Rao a P0 (gen. 30)"]):
    ax.plot(base.index, base[metric], color=CAT[0], marker="o", label="solo datos humanos reales, μ")
    for ref, lab, col, mk in series:
        s = r30[r30.ref == ref].groupby("mu_eff")[metric].mean()
        ax.plot(s.index, s.values, color=col, marker=mk, lw=1.5, label=lab)
    ax.set_xscale("log")
    ax.set_xticks([0.5, 1, 2, 4, 8])
    ax.set_xticklabels(["0,5", "1", "2", "4", "8"])
    ax.minorticks_off()
    ax.set_xlabel("μ efectivo = $\\mu + \\lambda_{\\mathrm{reg}}$")
    ax.set_ylabel(ylab)

axes[0].set_title("(a) diversidad", loc="left")
axes[1].set_title("(b) distancia al texto humano", loc="left")
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=2, frameon=False, fontsize=7.5, bbox_to_anchor=(0.5, -0.12))
fig.tight_layout()
save(fig, "F10_regularizador")
print("ok")
