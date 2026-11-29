"""
sim_level1.py -- Simulación de nivel 1 del proceso del paper (Miembro B).

Modelo: categórica sobre n tokens, "entrenar" = estimador de máxima verosimilitud
= frecuencias empíricas del conjunto de datos (ecuación (3) del paper).

  D_0      : l_0 muestras humanas ~ theta_0 (Zipf)
  gen k    : alpha muestras sintéticas ~ tau(Theta(k), T)
             beta = round(mu * alpha) muestras humanas ~ theta_0
  accumulate: D_{k+1} = D_k ∪ sintéticas ∪ humanas   (lo que analiza el paper)
  replace   : D_{k+1} = sintéticas ∪ humanas          (ablación F5)

Se trabaja con contadores (multinomiales), así que el coste por generación es
O(n) aunque alpha sea enorme. alpha = ceil(c_alpha / delta), de modo que el
token más raro recibe ~c_alpha muestras sintéticas por generación.

Equivalencia con la EDO (modo accumulate):
  Theta(k+1) - Theta(k) = h_k [tau - Theta + mu (theta_0 - Theta)] + ruido,
  h_k = alpha / l_{k+1} ~ 1/((1+mu) k),
  así que la generación k corresponde a un tiempo t_k = sum h_j ~ ln(k)/(1+mu).
  Se guarda t_k en la columna ode_time (fuera del CSV común, en otro archivo).

Uso:
  python src/sim_level1.py --quick                 # prueba rápida
  python src/sim_level1.py                         # barrido completo -> results/level1.csv
"""

from __future__ import annotations

import argparse
import math
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from metrics import zipf, tau, metrics_row, write_rows  # noqa: E402
from ode import equilibrium                              # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def log_gens(K: int, n_points: int = 40) -> set[int]:
    g = np.unique(np.round(np.geomspace(1, K, n_points)).astype(int))
    return set(int(x) for x in g) | {0, K}


def run(n: int, mu: float, T: float, seed: int, *, s: float = 1.1, K: int = 2000,
        c_alpha: float = 10.0, mode: str = "accumulate", record=None) -> list[dict]:
    rng = np.random.default_rng(seed)
    theta0 = zipf(n, s)
    th_eq = equilibrium(theta0, T, mu)
    alpha = int(math.ceil(c_alpha / theta0.min()))
    beta = int(round(mu * alpha))
    record = log_gens(K) if record is None else record

    counts = rng.multinomial(alpha, theta0).astype(np.int64)   # D_0: l_0 = alpha humanas
    rows = []
    for k in range(K + 1):
        Theta = counts / counts.sum()
        if k in record:
            rows.append(metrics_row(Theta, theta0, level="sim1", mode=mode, mu=mu, T=T,
                                    seed=seed, gen=k, theta_eq=th_eq))
        if k == K:
            break
        syn = rng.multinomial(alpha, tau(Theta, T))
        hum = rng.multinomial(beta, theta0) if beta > 0 else 0
        if mode == "accumulate":
            counts = counts + syn + hum
        elif mode == "replace":
            counts = syn + hum
        else:
            raise ValueError(mode)
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, nargs="+", default=[10, 100, 1000])
    p.add_argument("--mu", type=float, nargs="+", default=list(np.round(np.logspace(-2, 2, 17), 6)))
    p.add_argument("--T", type=float, default=0.8)
    p.add_argument("--s", type=float, default=1.1)
    p.add_argument("--seeds", type=int, default=10)
    p.add_argument("--K", type=int, default=2000)
    p.add_argument("--c-alpha", type=float, default=10.0)
    p.add_argument("--modes", nargs="+", default=["accumulate", "replace"])
    p.add_argument("--out", default=os.path.join(ROOT, "results", "level1.csv"))
    p.add_argument("--quick", action="store_true")
    a = p.parse_args()
    if a.quick:
        a.n, a.mu, a.seeds, a.K = [10, 100], [0.1, 1.0, 10.0], 2, 300
        a.out = os.path.join(ROOT, "results", "level1_quick.csv")
    if os.path.exists(a.out):
        os.remove(a.out)

    t0 = time.time()
    total = len(a.n) * len(a.mu) * a.seeds * len(a.modes)
    done = 0
    for mode in a.modes:
        for n in a.n:
            for mu in a.mu:
                rows = []
                for seed in range(a.seeds):
                    rows += run(n, mu, a.T, seed, s=a.s, K=a.K, c_alpha=a.c_alpha, mode=mode)
                    done += 1
                write_rows(a.out, rows)
            print(f"[{time.time()-t0:6.0f}s] {done}/{total}  mode={mode} n={n} hecho", flush=True)
    print("CSV:", a.out)


if __name__ == "__main__":
    main()
