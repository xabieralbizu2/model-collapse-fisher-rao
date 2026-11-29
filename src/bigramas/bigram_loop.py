"""Bucle recursivo de entrenamiento con datos sintéticos para un modelo de bigramas (nivel 2).

Cada generación k:
  1. El modelo actual P_k (bigramas, filas = contextos) genera alpha tokens de texto
     sintético: m cadenas de longitud L, muestreando cada token de tau(P_k(.|contexto)).
  2. Se añaden beta = mu * alpha tokens de texto humano real (trozos contiguos del corpus).
  3. (Opcional) Regularizador: lambda * (tokens sintéticos del contexto) pseudo-conteos
     distribuidos según un modelo de referencia P_ref entrenado solo con texto humano.
  4. Los conteos se acumulan (como en el paper) y P_{k+1} = conteos normalizados por fila,
     que es exactamente el estimador de máxima verosimilitud del modelo de bigramas.

El modelo de la generación 0 se entrena con alpha tokens humanos.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from corpus import bigram_counts
from metrics_filas import bigram_summary, d_fr, normalize_rows, temperature


@dataclass
class Human:
    """Fuente humana: el corpus como secuencia de ids y su modelo de bigramas P0."""
    ids: np.ndarray
    n: int
    P0: np.ndarray = field(init=False)
    pi0: np.ndarray = field(init=False)

    def __post_init__(self):
        C0 = bigram_counts(self.ids, self.n)
        self.P0 = normalize_rows(C0)
        self.pi0 = C0.sum(axis=1) / C0.sum()

    def sample_counts(self, ntok: int, rng: np.random.Generator, L: int) -> np.ndarray:
        """Conteos de bigramas de ~ntok tokens humanos, en trozos contiguos de L+1 tokens."""
        if ntok <= 0:
            return np.zeros((self.n, self.n))
        m = int(np.ceil(ntok / L))
        starts = rng.integers(0, len(self.ids) - L - 1, size=m)
        win = self.ids[starts[:, None] + np.arange(L + 1)[None, :]]
        pair = win[:, :-1].astype(np.int64) * self.n + win[:, 1:]
        return np.bincount(pair.ravel(), minlength=self.n * self.n).reshape(self.n, self.n).astype(float)


def sample_chains(Q: np.ndarray, start: np.ndarray, L: int, rng: np.random.Generator) -> np.ndarray:
    """Genera m cadenas de Markov de longitud L desde los contextos 'start'. Devuelve (m, L+1)."""
    m = len(start)
    cum = np.cumsum(Q, axis=1)
    cum[:, -1] = 1.0
    out = np.empty((m, L + 1), dtype=np.int32)
    out[:, 0] = start
    ctx = start
    for t in range(L):
        u = rng.random(m)
        ctx = (cum[ctx] < u[:, None]).sum(axis=1).astype(np.int32)
        out[:, t + 1] = ctx
    return out


def run(human: Human, mu: float, T: float, K: int = 30, alpha: int = 50_000, L: int = 100,
        seed: int = 0, lam: float = 0.0, P_ref: np.ndarray | None = None,
        accumulate: bool = True) -> list[dict]:
    """Simula K generaciones y devuelve una lista de métricas por generación."""
    rng = np.random.default_rng(seed)
    n = human.n
    m = alpha // L
    C = human.sample_counts(alpha, rng, L)          # generación 0: solo datos humanos
    human_tokens = alpha
    # Diversidad de referencia: bigramas distintos en alpha tokens humanos.
    ref_div = (human.sample_counts(alpha, rng, L) > 0).sum()
    rows = []
    for k in range(K + 1):
        P = normalize_rows(C)
        empty = P.sum(axis=1) == 0
        P[empty] = human.pi0                         # contexto nunca visto: recurre a unigramas
        rec = {"gen": k, "human_tokens": human_tokens, **bigram_summary(P, human.P0, human.pi0)}
        if k == K:
            rows.append(rec)
            break
        Q = temperature(P, T)
        start = rng.choice(n, size=m, p=human.pi0)
        chains = sample_chains(Q, start, L, rng)
        pair = chains[:, :-1].astype(np.int64) * n + chains[:, 1:]
        S = np.bincount(pair.ravel(), minlength=n * n).reshape(n, n).astype(float)
        uni = np.bincount(chains[:, 1:].ravel(), minlength=n) / chains[:, 1:].size
        rec["gen_diversity"] = (S > 0).sum() / ref_div
        rec["gen_unigram_dfr"] = float(d_fr(uni, human.pi0))
        rows.append(rec)
        H = human.sample_counts(int(round(mu * alpha)), rng, L)
        human_tokens += int(round(mu * alpha))
        new = S + H
        if lam > 0 and P_ref is not None:
            new = new + lam * S.sum(axis=1, keepdims=True) * P_ref
        C = C + new if accumulate else new
    return rows
