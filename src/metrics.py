"""
metrics.py -- Métricas y formato de resultados comunes del proyecto (Miembro B).

REGLA DEL GRUPO: no cambiar este archivo sin avisar a A y C.

Contenido
---------
Distribuciones (idénticas a las de mu_star.py de A, comprobado en check_metrics.py):
    zipf(n, s)          theta_0,i ∝ i^(-s)
    tau(theta, T)       temperatura (2) del paper = softmax(log theta / T)

Distancias y divergencias entre distribuciones categóricas (vectores que suman 1):
    d_fr(p, q)          Fisher-Rao con la convención del paper: arccos(sum sqrt(p q))
                        (la convención estándar es 2*arccos; ver nota en el informe)
    d_euc(p, q)         ||p - q||_2
    hellinger(p, q)     H = sqrt(1 - sum sqrt(p q))  (H^2 = 1/2 ||sqrt p - sqrt q||^2)
    kl(p, q)            KL(p || q), con 0 log 0 = 0; inf si q_i = 0 < p_i

Indicadores de colapso:
    entropy_ratio(p, q)   H(p) / H(q)            (< 1: el modelo se ha concentrado)
    tail_min_ratio(p, q)  min_i p_i / q_i        (suelo empírico del Lema 1;
                                                  0 si algún token se ha perdido)
    support_frac(p)       fracción de tokens con p_i > 0

Formato CSV común (carpeta results/), una fila por (ejecución, generación):
    CSV_COLUMNS = level, mode, n, mu, T, seed, gen, + METRIC_COLUMNS
    - level: 'ode' (EDO, B), 'sim1' (nivel 1, B), 'bigram' (nivel 2, C), 'lm' (C)
    - mode:  'accumulate' | 'replace' | lo que C necesite (p.ej. 'reg')
    - las métricas se miden SIEMPRE contra theta_0 (la distribución humana);
      d_fr_eq es contra el equilibrio theta_e cuando se conoce (NaN si no).
    metrics_row(...) construye la fila; write_rows(...) la añade al CSV.
"""

from __future__ import annotations

import csv
import math
import os
from typing import Iterable

import numpy as np

__all__ = [
    "zipf", "tau", "d_fr", "d_euc", "hellinger", "kl",
    "entropy", "entropy_ratio", "tail_min_ratio", "support_frac",
    "CSV_COLUMNS", "METRIC_COLUMNS", "metrics_row", "write_rows",
]


# ----------------------------------------------------------------------------
# Distribuciones
# ----------------------------------------------------------------------------

def zipf(n: int, s: float = 1.1) -> np.ndarray:
    """theta_0,i ∝ i^(-s), i = 1..n (igual que mu_star.zipf)."""
    w = np.arange(1, n + 1, dtype=float) ** (-s)
    return w / w.sum()


def tau(theta: np.ndarray, T: float) -> np.ndarray:
    """Temperatura (2): tau_i = theta_i^(1/T) / sum_j theta_j^(1/T).

    Admite entradas nulas (tokens perdidos): tau_i = 0 donde theta_i = 0.
    """
    theta = np.asarray(theta, dtype=float)
    with np.errstate(divide="ignore"):
        z = np.log(theta) / T
    z = z - z[np.isfinite(z)].max()
    e = np.exp(z)          # exp(-inf) = 0
    return e / e.sum()


# ----------------------------------------------------------------------------
# Distancias y divergencias
# ----------------------------------------------------------------------------

def _chord(p: np.ndarray, q: np.ndarray) -> float:
    """Cuerda ||sqrt p - sqrt q||_2 entre los puntos de la esfera."""
    return float(np.linalg.norm(np.sqrt(np.asarray(p, float)) - np.sqrt(np.asarray(q, float))))


def d_fr(p: np.ndarray, q: np.ndarray) -> float:
    """Distancia de Fisher-Rao (1) del paper: arccos(sum sqrt(p q)) ∈ [0, pi/2].

    Se calcula como 2 arcsin(cuerda/2), que es la misma cantidad (arco frente a
    cuerda en la esfera) pero numéricamente exacta también para distancias
    pequeñas; arccos cerca de 1 solo resuelve hasta ~1e-8.
    """
    return 2.0 * math.asin(min(1.0, _chord(p, q) / 2.0))


def d_euc(p: np.ndarray, q: np.ndarray) -> float:
    return float(np.linalg.norm(np.asarray(p) - np.asarray(q)))


def hellinger(p: np.ndarray, q: np.ndarray) -> float:
    """H = ||sqrt p - sqrt q||_2 / sqrt 2  (= sqrt(1 - sum sqrt(p q)))."""
    return _chord(p, q) / math.sqrt(2.0)


def kl(p: np.ndarray, q: np.ndarray) -> float:
    """KL(p || q) con 0 log 0 = 0."""
    p = np.asarray(p, dtype=float)
    q = np.asarray(q, dtype=float)
    m = p > 0
    if np.any(q[m] <= 0):
        return math.inf
    return float(np.sum(p[m] * np.log(p[m] / q[m])))


# ----------------------------------------------------------------------------
# Indicadores de colapso
# ----------------------------------------------------------------------------

def entropy(p: np.ndarray) -> float:
    p = np.asarray(p, dtype=float)
    m = p > 0
    return float(-np.sum(p[m] * np.log(p[m])))


def entropy_ratio(p: np.ndarray, q: np.ndarray) -> float:
    return entropy(p) / entropy(q)


def tail_min_ratio(p: np.ndarray, q: np.ndarray) -> float:
    return float(np.min(np.asarray(p) / np.asarray(q)))


def support_frac(p: np.ndarray) -> float:
    return float(np.mean(np.asarray(p) > 0))


# ----------------------------------------------------------------------------
# Formato CSV común
# ----------------------------------------------------------------------------

METRIC_COLUMNS = [
    "d_fr", "d_euc", "hellinger", "kl",
    "entropy_ratio", "tail_min_ratio", "support_frac", "d_fr_eq",
]
CSV_COLUMNS = ["level", "mode", "n", "mu", "T", "seed", "gen"] + METRIC_COLUMNS


def metrics_row(theta: np.ndarray, theta0: np.ndarray, *, level: str, mode: str,
                mu: float, T: float, seed: int, gen: float,
                theta_eq: np.ndarray | None = None) -> dict:
    """Fila del CSV común. Todas las métricas contra theta0; d_fr_eq contra theta_eq."""
    return {
        "level": level, "mode": mode, "n": int(theta0.size), "mu": mu, "T": T,
        "seed": seed, "gen": gen,
        "d_fr": d_fr(theta, theta0),
        "d_euc": d_euc(theta, theta0),
        "hellinger": hellinger(theta, theta0),
        "kl": kl(theta, theta0),
        "entropy_ratio": entropy_ratio(theta, theta0),
        "tail_min_ratio": tail_min_ratio(theta, theta0),
        "support_frac": support_frac(theta),
        "d_fr_eq": d_fr(theta, theta_eq) if theta_eq is not None else float("nan"),
    }


def write_rows(path: str, rows: Iterable[dict]) -> None:
    """Añade filas al CSV (crea el archivo y la cabecera si no existe)."""
    rows = list(rows)
    new = not os.path.exists(path)
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        if new:
            w.writeheader()
        w.writerows(rows)
