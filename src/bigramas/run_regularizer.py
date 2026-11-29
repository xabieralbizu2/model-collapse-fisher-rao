"""Experimento del regularizador (parte iii) en el modelo de bigramas. Salida: results/bigramas/regularizer.csv

Entrenar con  entropía cruzada + Lambda * D_KL(P_ref || P)  sobre unos conteos C da, en cada fila,
P = (C + Lambda P_ref) / (N + Lambda): el regularizador equivale a añadir pseudo-conteos de P_ref.
Con Lambda = lambda * (tokens sintéticos del contexto) se obtiene, en la ecuación diferencial, el
término lambda (theta_ref - theta): la tasa efectiva de datos humanos pasa de mu a mu + lambda.
"""
import itertools
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "bigramas"))

from bigram_loop import Human, run  # noqa: E402
from corpus import build_ids, load_tokens  # noqa: E402
from metrics_filas import normalize_rows  # noqa: E402

N, T, K, ALPHA, L = 300, 0.7, 30, 50_000, 100
SEEDS = range(5)
MU_BASE = 0.5
LAMS = [0.5, 1.5, 3.5, 7.5]           # mu + lambda = 1, 2, 4, 8 (coinciden con el barrido)
REFS = {"oraculo": None, "R=500k": 500_000, "R=20k": 20_000}

_H = {}


def human():
    if "h" not in _H:
        ids, _ = build_ids(load_tokens(), N)
        _H["h"] = Human(ids, N)
    return _H["h"]


def ref_model(name, seed):
    h = human()
    R = REFS[name]
    if R is None:
        return h.P0, 0
    rng = np.random.default_rng(99_000 + seed)
    return normalize_rows(h.sample_counts(R, rng, L)), R


def job(args):
    kind, lam, mu, ref, seed = args
    h = human()
    if kind == "reg":
        P_ref, R = ref_model(ref, seed)
        rows = run(h, mu=mu, T=T, K=K, alpha=ALPHA, L=L, seed=1000 * seed + 7, lam=lam, P_ref=P_ref)
    else:
        R = 0
        rows = run(h, mu=mu, T=T, K=K, alpha=ALPHA, L=L, seed=1000 * seed + 7)
    for r in rows:
        r.update(kind=kind, lam=lam, mu=mu, mu_eff=mu + lam, ref=ref, R=R, seed=seed,
                 human_tokens_total=r["human_tokens"] + R)
    return rows


if __name__ == "__main__":
    grid = [("reg", lam, MU_BASE, ref, s) for lam, ref, s in itertools.product(LAMS, REFS, SEEDS)]
    grid += [("reg", 2.0, 0.0, "R=500k", s) for s in SEEDS]          # sin datos humanos frescos
    grid += [("plain", 0.0, MU_BASE, "-", s) for s in SEEDS]          # sin regularizador
    out = []
    with Pool(2) as pool:
        for rows in pool.imap_unordered(job, grid):
            out.extend(rows)
    (ROOT / "results" / "bigramas").mkdir(exist_ok=True)
    pd.DataFrame(out).to_csv(ROOT / "results" / "bigramas" / "regularizer.csv", index=False)
    print("done", len(out))
