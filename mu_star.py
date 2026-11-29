"""
mu_star.py -- Umbrales teóricos de dato humano mu* para evitar el colapso.

Basado en Marchi, Silvestre, Gharesifard, Tabuada (arXiv:2609.18878),
"Preventing Model Collapse: A Fisher-Rao Perspective...".

Calcula, para cada dimensión n:

  mu*_FR(n)   Menor mu que cumple las hipótesis del Teorema 1:
                  mu*delta > eta   y   la condición (7)
                  mu >= max{ (1 + T*eta_FR*kappa) / (T*delta*kappa),
                             (eta + 2*eta_FR/kappa) / delta },
              con eta_FR = 1 / (T * min_i theta_e,i).
              El umbral es IMPLÍCITO: theta_e depende de mu a través de
              la ecuación de equilibrio (6)
                  theta_e = (tau(theta_e) + mu*theta_0) / (1 + mu),
              así que se resuelve el punto fijo para cada mu y se busca el
              menor mu que cumple la condición (barrido logarítmico + bisección).

  mu*_Euc(n)  Menor mu para el que la cota euclídea (10) (heredada de [15])
              es válida, es decir, su denominador es positivo:
                  kappa*(mu*delta - eta)*T > 1
              =>  mu > (1/(kappa*T) + eta) / delta.
              OJO: deducido de (10) tal como aparece en el paper; no tenemos
              el enunciado original de [15].

Opcionalmente (--radius r) calcula también el menor mu que garantiza un
radio final <= r en cada métrica, usando (9) para Fisher-Rao y (10) para
la euclídea.

Elecciones por defecto (acordadas en el grupo, cambiables por CLI):
  theta_0 ~ Zipf(s=1.1), T = 0.8, eta = 1e-3, kappa = 0.99, n in {10,100,1000}.

Uso como módulo (para B):
    from mu_star import mu_star_fr, mu_star_euc, zipf
    mu_star_fr(n=100, T=0.8, eta=1e-3, kappa=0.99, s=1.1)

Uso por terminal:
    python mu_star.py                          # valores por defecto
    python mu_star.py --n 10 100 1000 --T 0.7 1.0 --out results/mu_star.csv
    python mu_star.py --radius 0.1
"""

from __future__ import annotations

import argparse
import csv
import math
from dataclasses import dataclass, asdict

import numpy as np

# Valores por defecto del proyecto
DEFAULT_N = (10, 100, 1000)
DEFAULT_S = 1.1
DEFAULT_T = 0.8
DEFAULT_ETA = 1e-3
DEFAULT_KAPPA = 0.99

MU_GRID = np.logspace(-3, 18, 600)  # rango de búsqueda de mu


# ----------------------------------------------------------------------------
# Distribuciones y temperatura
# ----------------------------------------------------------------------------

def zipf(n: int, s: float = DEFAULT_S) -> np.ndarray:
    """Distribución humana theta_0 tipo Zipf: theta_0,i ∝ i^(-s), i = 1..n."""
    w = np.arange(1, n + 1, dtype=float) ** (-s)
    return w / w.sum()


def tau(theta: np.ndarray, T: float) -> np.ndarray:
    """Función de temperatura (2): tau_i = theta_i^(1/T) / sum_j theta_j^(1/T).
    Equivale a softmax(logits / T). Se calcula en escala log por estabilidad."""
    z = np.log(theta) / T
    z -= z.max()
    e = np.exp(z)
    return e / e.sum()


def theta_e(mu: float, theta0: np.ndarray, T: float,
            tol: float = 1e-14, max_iter: int = 100_000) -> tuple[np.ndarray, bool]:
    """Equilibrio de (6): theta_e = (tau(theta_e) + mu*theta_0) / (1 + mu).

    Iteración de punto fijo empezando en theta_0. Para mu grande la aplicación
    es contractiva y converge rápido; para mu pequeño puede haber varios
    equilibrios (colapso) y la iteración puede no converger.
    Devuelve (theta_e, convergió).
    """
    th = theta0.copy()
    for _ in range(max_iter):
        new = (tau(th, T) + mu * theta0) / (1.0 + mu)
        if np.max(np.abs(new - th)) < tol:
            return new, True
        th = new
    return th, False


# ----------------------------------------------------------------------------
# Condiciones y radios
# ----------------------------------------------------------------------------

@dataclass
class FRQuantities:
    mu: float
    theta_e_min: float
    theta_e_max: float
    eta_FR: float
    rhs7: float          # lado derecho de la condición (7)
    holds: bool          # ¿se cumplen mu*delta > eta y (7)?
    converged: bool      # ¿convergió el punto fijo de theta_e?


def fr_quantities(mu: float, theta0: np.ndarray, T: float,
                  eta: float, kappa: float) -> FRQuantities:
    delta = theta0.min()
    th, ok = theta_e(mu, theta0, T)
    tmin, tmax = th.min(), th.max()
    eta_FR = 1.0 / (T * tmin)
    term1 = (1.0 + T * eta_FR * kappa) / (T * delta * kappa)
    term2 = (eta + 2.0 * eta_FR / kappa) / delta
    rhs = max(term1, term2)
    holds = ok and (mu * delta > eta) and (mu >= rhs)
    return FRQuantities(mu, tmin, tmax, eta_FR, rhs, holds, ok)


def eps_fr(mu: float, theta0: np.ndarray, T: float, eta: float, kappa: float) -> float:
    """Radio Fisher-Rao (9). Devuelve inf si no se cumplen las hipótesis."""
    q = fr_quantities(mu, theta0, T, eta, kappa)
    if not q.holds:
        return math.inf
    n = theta0.size
    delta = theta0.min()
    gap = kappa * (mu * delta - eta)
    factor = 1.0 - 2.0 * q.eta_FR * q.theta_e_max / gap
    if factor <= 0:
        return math.inf
    return math.pi * eta * math.sqrt(n * q.theta_e_max) / (math.sqrt(2.0) * gap * factor)


def eps_euc(mu: float, delta: float, T: float, eta: float, kappa: float) -> float:
    """Radio euclídeo (10) de [15]. Devuelve inf si la cota no es válida."""
    a = kappa * (mu * delta - eta) * T
    if mu * delta <= eta or a <= 1.0:
        return math.inf
    return eta * a / ((mu + 1.0) * (a - 1.0))


# ----------------------------------------------------------------------------
# Umbrales mu*
# ----------------------------------------------------------------------------

def _first_crossing(pred, grid=MU_GRID, iters: int = 80) -> float:
    """Menor mu en el rango del grid tal que pred(mu) es True, refinado por
    bisección. Supone que, a partir del primer True, pred sigue siendo True."""
    vals = [pred(m) for m in grid]
    if not any(vals):
        return math.inf
    i = vals.index(True)
    if i == 0:
        return float(grid[0])
    lo, hi = float(grid[i - 1]), float(grid[i])
    for _ in range(iters):
        mid = math.sqrt(lo * hi)  # bisección geométrica
        if pred(mid):
            hi = mid
        else:
            lo = mid
    return hi


def mu_star_fr(n: int, T: float = DEFAULT_T, eta: float = DEFAULT_ETA,
               kappa: float = DEFAULT_KAPPA, s: float = DEFAULT_S) -> float:
    """Umbral del Teorema 1: menor mu con mu*delta > eta y la condición (7)."""
    th0 = zipf(n, s)
    return _first_crossing(lambda m: fr_quantities(m, th0, T, eta, kappa).holds)


def mu_star_euc(n: int, T: float = DEFAULT_T, eta: float = DEFAULT_ETA,
                kappa: float = DEFAULT_KAPPA, s: float = DEFAULT_S) -> float:
    """Umbral de validez de la cota euclídea (10): mu > (1/(kappa*T) + eta)/delta."""
    delta = zipf(n, s).min()
    return (1.0 / (kappa * T) + eta) / delta


def mu_star_fr_radius(n: int, r: float, T: float = DEFAULT_T, eta: float = DEFAULT_ETA,
                      kappa: float = DEFAULT_KAPPA, s: float = DEFAULT_S) -> float:
    """Menor mu que garantiza radio Fisher-Rao eps_FR <= r."""
    th0 = zipf(n, s)
    return _first_crossing(lambda m: eps_fr(m, th0, T, eta, kappa) <= r)


def mu_star_euc_radius(n: int, r: float, T: float = DEFAULT_T, eta: float = DEFAULT_ETA,
                       kappa: float = DEFAULT_KAPPA, s: float = DEFAULT_S) -> float:
    """Menor mu que garantiza radio euclídeo eps <= r."""
    delta = zipf(n, s).min()
    return _first_crossing(lambda m: eps_euc(m, delta, T, eta, kappa) <= r)


# ----------------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------------

def compute_table(ns, Ts, s, eta, kappa, radius=None):
    rows = []
    for T in Ts:
        for n in ns:
            th0 = zipf(n, s)
            delta = th0.min()
            m_fr = mu_star_fr(n, T, eta, kappa, s)
            m_euc = mu_star_euc(n, T, eta, kappa, s)
            row = dict(n=n, T=T, s=s, eta=eta, kappa=kappa, delta=delta,
                       mu_star_FR=m_fr, mu_star_Euc=m_euc,
                       ratio_FR_over_Euc=m_fr / m_euc)
            if math.isfinite(m_fr):
                q = fr_quantities(m_fr, th0, T, eta, kappa)
                row.update(theta_e_min_at_mu_star=q.theta_e_min, eta_FR_at_mu_star=q.eta_FR)
            if radius is not None:
                row.update(radius=radius,
                           mu_star_FR_radius=mu_star_fr_radius(n, radius, T, eta, kappa, s),
                           mu_star_Euc_radius=mu_star_euc_radius(n, radius, T, eta, kappa, s))
            rows.append(row)
    return rows


def main():
    p = argparse.ArgumentParser(description="Umbrales mu*_FR(n) y mu*_Euc(n).")
    p.add_argument("--n", type=int, nargs="+", default=list(DEFAULT_N))
    p.add_argument("--T", type=float, nargs="+", default=[DEFAULT_T])
    p.add_argument("--s", type=float, default=DEFAULT_S, help="exponente Zipf de theta_0")
    p.add_argument("--eta", type=float, default=DEFAULT_ETA, help="cota del error de entrenamiento")
    p.add_argument("--kappa", type=float, default=DEFAULT_KAPPA)
    p.add_argument("--radius", type=float, default=None,
                   help="si se da, calcula también el mu que garantiza radio <= r")
    p.add_argument("--out", type=str, default=None, help="ruta del CSV de salida")
    a = p.parse_args()

    rows = compute_table(a.n, a.T, a.s, a.eta, a.kappa, a.radius)

    for r in rows:
        line = (f"T={r['T']:<5} n={r['n']:<6} delta={r['delta']:.3e}  "
                f"mu*_FR={r['mu_star_FR']:.4e}  mu*_Euc={r['mu_star_Euc']:.4e}  "
                f"FR/Euc={r['ratio_FR_over_Euc']:.1f}")
        if a.radius is not None:
            line += (f"  | r={a.radius}: mu_FR={r['mu_star_FR_radius']:.4e} "
                     f"mu_Euc={r['mu_star_Euc_radius']:.4e}")
        print(line)

    if a.out:
        keys = sorted({k for r in rows for k in r}, key=lambda k: list(rows[0]).index(k)
                      if k in rows[0] else 99)
        with open(a.out, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(rows)
        print(f"CSV guardado en {a.out}")


if __name__ == "__main__":
    main()
