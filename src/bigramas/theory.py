"""Predicciones teóricas para el modelo de bigramas, fila a fila.

1. Tiempo equivalente de la ecuación diferencial. El bucle con conteos acumulados es un paso
   de Euler de  d(theta)/dt = tau(theta) - theta + mu (theta0 - theta) + eps  con paso
   h_k = alpha / l_{k+1},  l_{k+1} = l_0 + (k+1)(1+mu) alpha  (l_0 = alpha).
   Tras K generaciones el tiempo es t_K = sum_{j=1..K} 1 / (1 + j (1+mu)).

2. Cota inferior del umbral del Teorema 1 (Marchi et al., 2026). La primera rama del máximo es
   (1 + T eta_FR kappa) / (T delta kappa) = 1/(T delta kappa) + eta_FR/delta, con
   eta_FR = 1/(T theta_e^min) >= s/T (theta_e^min <= 1/s si hay s categorías) y kappa < 1. Así:
        mu*  >  (s + 1) / (T delta)
   para cualquier eta >= 0 y cualquier kappa. En una fila de bigramas, s = tamaño del soporte
   humano de la fila y delta = su probabilidad humana mínima no nula.
"""
from __future__ import annotations

import numpy as np

from metrics_filas import entropy, normalize_rows, temperature


def ode_time(K: int, mu: float) -> float:
    j = np.arange(1, K + 1)
    return float(np.sum(1.0 / (1.0 + j * (1.0 + mu))))


def integrate_rows(theta_init: np.ndarray, P0: np.ndarray, mu: float, T: float, t_end: float,
                   h_max: float = 0.02) -> np.ndarray:
    """Euler explícito de la ecuación diferencial sin ruido, para todas las filas a la vez."""
    steps = max(1, int(np.ceil(t_end / h_max)))
    h = t_end / steps
    th = theta_init.copy()
    for _ in range(steps):
        th = th + h * (temperature(th, T) - th + mu * (P0 - th))
        th = np.clip(th, 0.0, None)
        th = normalize_rows(th)
    return th


def theorem1_lower_bound_rows(P0: np.ndarray, T: float) -> np.ndarray:
    """(s_c + 1) / (T delta_c) por fila: cota inferior del mu exigido por el Teorema 1."""
    s = (P0 > 0).sum(axis=1)
    delta = np.where(P0 > 0, P0, np.inf).min(axis=1)
    return (s + 1) / (T * delta)


def weighted_quantile(x: np.ndarray, w: np.ndarray, q: float) -> float:
    o = np.argsort(x)
    cw = np.cumsum(w[o]) / w.sum()
    return float(x[o][np.searchsorted(cw, q)])


def entropy_ratio(P: np.ndarray, P0: np.ndarray, pi0: np.ndarray) -> float:
    return float((pi0 * entropy(P)).sum() / (pi0 * entropy(P0)).sum())
