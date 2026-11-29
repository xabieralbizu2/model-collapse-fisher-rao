"""Métricas fila a fila de los modelos de bigramas (Miembro C).

Versión vectorizada de las de src/metrics.py: cada fila de una matriz es una distribución. La
distancia es la misma, d_FR = arccos(sum sqrt(p q)), sin factor 2 (véase check_metrics_filas.py).
"""
from __future__ import annotations

import numpy as np


def normalize_rows(C: np.ndarray) -> np.ndarray:
    """Conteos -> probabilidades por fila. Filas vacías quedan a cero."""
    s = C.sum(axis=-1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        P = np.where(s > 0, C / np.where(s > 0, s, 1.0), 0.0)
    return P


def temperature(P: np.ndarray, T: float) -> np.ndarray:
    """Mapa de temperatura tau_i(p) = p_i^(1/T) / sum_j p_j^(1/T), fila a fila."""
    if T == 1.0:
        return P.copy()
    Q = np.power(P, 1.0 / T)
    return normalize_rows(Q)


def bhattacharyya(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    return np.sqrt(p * q).sum(axis=-1)


def d_fr(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Distancia de Fisher-Rao (convenio del paper, sin factor 2)."""
    return np.arccos(np.clip(bhattacharyya(p, q), 0.0, 1.0))


def hellinger2(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Hellinger al cuadrado: 1 - <sqrt p, sqrt q>."""
    return 1.0 - bhattacharyya(p, q)


def kl(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    """D_KL(p || q). Infinito si q_i = 0 donde p_i > 0."""
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.where(p > 0, p * (np.log(p) - np.log(q)), 0.0)
    return t.sum(axis=-1)


def entropy(p: np.ndarray) -> np.ndarray:
    """Entropía en nats."""
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.where(p > 0, -p * np.log(p), 0.0)
    return t.sum(axis=-1)


def tail_mass(p: np.ndarray, p0: np.ndarray, q: float = 0.2) -> np.ndarray:
    """Masa que p pone en las categorías del 'q' inferior de p0 (las más raras de los humanos)."""
    order = np.argsort(p0, axis=-1)
    k = max(1, int(q * p0.shape[-1]))
    idx = order[..., :k]
    return np.take_along_axis(p, idx, axis=-1).sum(axis=-1)


def small_categories(p: np.ndarray, n: int | None = None) -> np.ndarray:
    """Número de categorías con probabilidad < 1/(10 n)."""
    n = p.shape[-1] if n is None else n
    return (p < 1.0 / (10 * n)).sum(axis=-1)


# ---------- Versiones agregadas para modelos de bigramas ----------

def weighted_rows(values: np.ndarray, weights: np.ndarray) -> float:
    """Media de una métrica por fila ponderada por la frecuencia humana de cada contexto."""
    w = weights / weights.sum()
    return float((w * values).sum())


def bigram_summary(P: np.ndarray, P0: np.ndarray, pi0: np.ndarray) -> dict:
    """Resumen de un modelo de bigramas P frente al humano P0 (pesos pi0 = unigramas humanos)."""
    H = entropy(P)
    H0 = entropy(P0)
    return {
        "dfr": weighted_rows(d_fr(P, P0), pi0),
        "hellinger2": weighted_rows(hellinger2(P, P0), pi0),
        "entropy_rate": weighted_rows(H, pi0),
        "entropy_ratio": weighted_rows(H, pi0) / weighted_rows(H0, pi0),
        "tail_mass": weighted_rows(tail_mass(P, P0), pi0),
        "tail_mass_ratio": weighted_rows(tail_mass(P, P0), pi0) / weighted_rows(tail_mass(P0, P0), pi0),
    }
