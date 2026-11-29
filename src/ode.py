"""
ode.py -- EDO (5) del paper, equilibrio theta_e y cota del Teorema 1 (Miembro B).

    dtheta/dt = tau(theta) - theta + mu (theta_0 - theta) + eps(t)

Perturbaciones eps(t) con sum_i eps_i = 0 (el flujo no sale del símplex) y
||eps||_inf <= eta:
    'none'        eps = 0
    'random'      constante a trozos, dirección aleatoria, ||eps||_inf = eta
    'adversarial' eps = eta (e_1 - e_n): quita masa al token más raro y se la da
                  al más frecuente, es decir, empuja hacia el colapso y hacia el
                  borde (la dirección peligrosa para el Lema 1)

Cota (8):  d_FR(theta(t), theta_e) <= (pi/2) sqrt(exp(-lam (t - t_k)) KL(theta(t_k) || theta_e)) + eps_FR,
con t_k = ln(1/(1-kappa))/(1+mu), lam = (1/2)((1+mu) - eta_FR/c1),
c1 = theta_floor / (2 max theta_e), theta_floor = kappa (mu delta - eta)/(1+mu),
eps_FR de (9) (se reutiliza mu_star.eps_fr de A).
"""

from __future__ import annotations

import math
import os
import sys
from dataclasses import dataclass

import numpy as np
from scipy.integrate import solve_ivp

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import mu_star as A          # noqa: E402
from metrics import tau, kl  # noqa: E402


# ----------------------------------------------------------------------------
# Equilibrio
# ----------------------------------------------------------------------------

_EQ_CACHE: dict = {}


def equilibrium(theta0: np.ndarray, T: float, mu: float, t_max: float = 400.0) -> np.ndarray:
    """Equilibrio estable de (5) con eps = 0 alcanzado desde theta_0.

    Se integra la EDO (no la iteración de punto fijo) porque lo que importa es
    el equilibrio que atrae al flujo; para mu pequeño la iteración discreta de
    mu_star.theta_e puede no converger.
    """
    key = (theta0.size, round(float(theta0[0]), 15), T, mu)
    if key in _EQ_CACHE:
        return _EQ_CACHE[key]
    f = lambda t, th: tau(np.clip(th, 1e-300, None), T) - th + mu * (theta0 - th)
    sol = solve_ivp(f, (0.0, t_max), theta0, method="LSODA", rtol=1e-10, atol=1e-14)
    th = np.clip(sol.y[:, -1], 1e-300, None)
    th /= th.sum()
    res = np.abs(f(0, th)).max()
    if res > 1e-8:
        raise RuntimeError(f"equilibrio no convergido (n={theta0.size}, mu={mu}, residuo={res:.1e})")
    _EQ_CACHE[key] = th
    return th


# ----------------------------------------------------------------------------
# Perturbaciones
# ----------------------------------------------------------------------------

def make_perturbation(kind: str, n: int, eta: float, mu: float, seed: int = 0):
    """Devuelve eps(t) con suma cero y ||eps||_inf <= eta."""
    if kind == "none" or eta == 0:
        z = np.zeros(n)
        return lambda t: z
    if kind == "adversarial":
        v = np.zeros(n)
        v[0], v[-1] = eta, -eta
        return lambda t: v
    if kind == "random":
        rng = np.random.default_rng(seed)
        dt = 0.2 / (1.0 + mu)              # cambia de dirección varias veces por unidad de 1/(1+mu)
        cache: dict = {}

        def eps(t):
            k = int(max(t, 0.0) // dt)
            if k not in cache:
                u = rng.uniform(-1, 1, n)
                u -= u.mean()
                cache[k] = eta * u / np.abs(u).max()
            return cache[k]
        return eps
    raise ValueError(kind)


# ----------------------------------------------------------------------------
# Integración y cota
# ----------------------------------------------------------------------------

def integrate(theta_init: np.ndarray, theta0: np.ndarray, T: float, mu: float,
              eps_fn, t_end: float, n_out: int = 400) -> tuple[np.ndarray, np.ndarray]:
    """Integra (5). Devuelve (t, theta(t)) con theta de forma (n_out, n)."""
    f = lambda t, th: tau(np.clip(th, 1e-300, None), T) - th + mu * (theta0 - th) + eps_fn(t)
    t_eval = np.concatenate([[0.0], np.geomspace(1e-4 * t_end, t_end, n_out - 1)])
    # max_step pequeño para que el integrador vea los cambios de eps(t)
    sol = solve_ivp(f, (0.0, t_end), theta_init, method="LSODA", t_eval=t_eval,
                    rtol=1e-9, atol=1e-13, max_step=0.05 / (1.0 + mu))
    return sol.t, sol.y.T


@dataclass
class BoundParams:
    t_kappa: float
    lam: float
    eps_FR: float
    theta_floor: float
    theta_e: np.ndarray


def bound_params(theta0: np.ndarray, T: float, mu: float, eta: float, kappa: float) -> BoundParams:
    q = A.fr_quantities(mu, theta0, T, eta, kappa)
    if not q.holds:
        raise ValueError(f"mu={mu:g} no cumple las hipótesis del Teorema 1 (mu* de A)")
    th_e, _ = A.theta_e(mu, theta0, T)
    delta = theta0.min()
    floor = kappa * (mu * delta - eta) / (1.0 + mu)
    c1 = floor / (2.0 * th_e.max())
    lam = 0.5 * ((1.0 + mu) - q.eta_FR / c1)
    return BoundParams(
        t_kappa=math.log(1.0 / (1.0 - kappa)) / (1.0 + mu),
        lam=lam,
        eps_FR=A.eps_fr(mu, theta0, T, eta, kappa),
        theta_floor=floor,
        theta_e=th_e,
    )


def theorem1_bound(t: np.ndarray, theta_traj: np.ndarray, bp: BoundParams) -> np.ndarray:
    """Lado derecho de (8) para t >= t_kappa (NaN antes)."""
    i_k = int(np.searchsorted(t, bp.t_kappa))
    V_k = kl(theta_traj[i_k], bp.theta_e)
    out = np.full(t.shape, np.nan)
    m = t >= t[i_k]
    out[m] = (math.pi / 2) * np.sqrt(np.exp(-bp.lam * (t[m] - t[i_k])) * V_k) + bp.eps_FR
    return out
