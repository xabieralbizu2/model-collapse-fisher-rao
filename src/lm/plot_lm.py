"""Figura del nivel 3. Media y rango (banda) de las semillas. Salida: figures/F9_lm.(pdf|png)

Uso: python plot_lm.py                              (semillas 0 y 1)
     python plot_lm.py --res ../../results/lm/tasa_1e-4 --out otra_figura
"""
import argparse
import glob
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.ticker  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

RAMP = {0.0: "#9dc8f7", 1.0: "#2370cd", 4.0: "#0e3d7e"}   # misma rampa que F6
REG, CTRL = "#c0504d", "#4d4d4d"
INK, INK2, GRID = "#1f1f1f", "#6b6b6b", "#e3e3e3"
ROOT = Path(__file__).resolve().parents[2]
plt.style.use(ROOT / "style.mplstyle")
plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "lines.linewidth": 1.8})


def fmt(x):
    return f"{x:g}".replace(".", ",")


def load(dirs):
    parts = []
    for seed, d in enumerate(dirs):
        for sub, kind in [("", "bucle"), ("/control_humano", "control")]:
            for f in glob.glob(f"{d}{sub}/metrics_mu*_lam*.csv"):
                parts.append(pd.read_csv(f).assign(seed=seed, kind=kind))
    return pd.concat(parts, ignore_index=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", nargs="+", default=[str(ROOT / "results/lm" / d) for d in ("semilla0", "semilla1")])
    ap.add_argument("--out", default=str(ROOT / "figures" / "F9_lm"))
    a = ap.parse_args()
    df = load(a.res)
    loop = df[df.kind == "bucle"]
    series = [(loop[(loop.mu == m) & (loop.lam == 0)], dict(color=RAMP.get(m, INK), marker="o", label=f"μ = {fmt(m)}"))
              for m in sorted(loop[loop.lam == 0].mu.unique())]
    for (m, lam), g in loop[loop.lam > 0].groupby(["mu", "lam"]):
        series.append((g, dict(color=REG, marker="s", ls=(0, (4, 2)),
                               label=f"μ = {fmt(m)} + regularizador λ′ = {fmt(lam)}")))
    ctrl = df[df.kind == "control"]
    if len(ctrl):
        series.append((ctrl, dict(color=CTRL, marker="^", ls=(0, (1, 1.3)), label="control: solo texto humano")))
    panels = [("distinct2_ratio", "bigramas distintos generados\n(relativo al texto humano)"),
              ("pred_entropy", "entropía predictiva media\nsobre texto humano (nats)"),
              ("ppl_human", "perplejidad sobre\ntexto humano reservado")]
    fig, axes = plt.subplots(1, 3, figsize=(9.6, 3.4))
    for ax, (col, lab) in zip(axes, panels):
        for g, st in series:
            s = g.groupby("gen")[col].agg(["mean", "min", "max"])
            ax.plot(s.index, s["mean"], **st)
            ax.fill_between(s.index, s["min"], s["max"], color=st["color"], alpha=0.25, lw=0)
        ax.set_xlabel("generación k")
        ax.set_ylabel(lab)
        ax.set_xticks(sorted(df.gen.unique()))
        ax.yaxis.set_major_locator(matplotlib.ticker.MultipleLocator(0.05))
        ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:.2f}".replace(".", ",")))
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, frameon=False, fontsize=8, ncol=len(l), loc="lower center", bbox_to_anchor=(0.5, -0.06))
    fig.tight_layout()
    fig.savefig(a.out + ".pdf", bbox_inches="tight")
    fig.savefig(a.out + ".png", dpi=180, bbox_inches="tight")
    print("figura:", a.out + ".pdf")


if __name__ == "__main__":
    main()
