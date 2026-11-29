"""Umbral empírico, predicción de la ecuación diferencial y cota del Teorema 1.
Salidas: results/bigramas/thresholds.csv, results/bigramas/ode_prediction.csv, results/bigramas/theorem_bound.csv"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "bigramas"))

from bigram_loop import Human  # noqa: E402
from corpus import build_ids, load_tokens  # noqa: E402
from metrics_filas import normalize_rows  # noqa: E402
from theory import (entropy_ratio, integrate_rows, ode_time,  # noqa: E402
                    theorem1_lower_bound_rows, weighted_quantile)

K, ALPHA, L = 30, 50_000, 100
CRIT = [0.9, 0.8]


def crossing(mus, vals, c):
    """Menor mu con valor >= c, interpolando en log(mu) (mu=0 se trata como 0.05)."""
    m = np.where(np.asarray(mus) == 0, 0.05, mus)
    v = np.asarray(vals)
    if v[0] >= c:
        return float(mus[0])
    idx = np.where(v >= c)[0]
    if len(idx) == 0:
        return np.nan
    i = idx[0]
    x0, x1, y0, y1 = np.log(m[i - 1]), np.log(m[i]), v[i - 1], v[i]
    return float(np.exp(x0 + (c - y0) * (x1 - x0) / (y1 - y0)))


def main():
    df = pd.read_csv(ROOT / "results" / "bigramas" / "sweep.csv")
    last = df[df.gen == K]
    rows = []
    for (n, T, seed), g in last.groupby(["n", "T", "seed"]):
        g = g.sort_values("mu")
        for c in CRIT:
            rows.append(dict(n=n, T=T, seed=seed, crit=c,
                             mu_emp=crossing(g.mu.values, g.entropy_ratio.values, c)))
    thr = pd.DataFrame(rows)

    toks = load_tokens()
    bound_rows, ode_rows = [], []
    for n in sorted(df.n.unique()):
        ids, vocab = build_ids(toks, n)
        h = Human(ids, n)
        for T in sorted(df["T"].unique()):
            b = theorem1_lower_bound_rows(h.P0, T)
            top = np.argsort(-h.pi0)[:5]
            bound_rows.append(dict(
                n=n, T=T,
                bound_median=weighted_quantile(b, h.pi0, 0.5),
                bound_q10=weighted_quantile(b, h.pi0, 0.1),
                bound_max=float(b.max()),
                bound_min=float(b.min()),
                bound_global=(n + 1) * n / T,
                top_contexts="; ".join(f"{vocab[i]}:{b[i]:.2e}" for i in top)))
        # Predicción determinista: mismo modelo inicial que la semilla 0 del barrido.
        rng = np.random.default_rng(7)
        P_init = normalize_rows(h.sample_counts(ALPHA, rng, L))
        empty = P_init.sum(axis=1) == 0
        P_init[empty] = h.pi0
        for T in sorted(df["T"].unique()):
            for mu in sorted(df.mu.unique()):
                tK = ode_time(K, mu)
                th = integrate_rows(P_init, h.P0, mu, T, tK)
                ode_rows.append(dict(n=n, T=T, mu=mu, t_K=tK,
                                     entropy_ratio_ode=entropy_ratio(th, h.P0, h.pi0)))
        print("n", n, "ok", flush=True)

    thr.to_csv(ROOT / "results" / "bigramas" / "thresholds.csv", index=False)
    pd.DataFrame(bound_rows).to_csv(ROOT / "results" / "bigramas" / "theorem_bound.csv", index=False)
    pd.DataFrame(ode_rows).to_csv(ROOT / "results" / "bigramas" / "ode_prediction.csv", index=False)
    print(thr.groupby(["crit", "T", "n"]).mu_emp.agg(["mean", "std"]).round(2))
    print(pd.DataFrame(bound_rows).drop(columns="top_contexts"))
    print(pd.DataFrame(bound_rows)[["n", "T", "top_contexts"]].to_string())


if __name__ == "__main__":
    main()
