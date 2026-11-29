"""Control: si el texto sintético se reparte entre contextos según la frecuencia humana (en lugar de
generarse como texto encadenado), cada fila sigue exactamente la ecuación diferencial del paper.
Salida: results/bigramas/row_sampling_check.csv  (n=300, T=0.7, gen 30, 3 semillas)"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "bigramas"))
from bigram_loop import Human  # noqa: E402
from corpus import build_ids, load_tokens  # noqa: E402
from metrics_filas import bigram_summary, normalize_rows, temperature  # noqa: E402

N, T, K, ALPHA, L = 300, 0.7, 30, 50_000, 100
ids, _ = build_ids(load_tokens(), N)
h = Human(ids, N)


def run_rows(mu, seed):
    rng = np.random.default_rng(1000 * seed + 7)
    C = h.sample_counts(ALPHA, rng, L)
    for _ in range(K):
        P = normalize_rows(C)
        P[P.sum(1) == 0] = h.pi0
        Q = temperature(P, T)
        a = rng.multinomial(ALPHA, h.pi0)
        S = np.zeros((N, N))
        for c in np.nonzero(a)[0]:
            S[c] = rng.multinomial(a[c], Q[c])
        C = C + S + h.sample_counts(int(round(mu * ALPHA)), rng, L)
    P = normalize_rows(C)
    P[P.sum(1) == 0] = h.pi0
    return bigram_summary(P, h.P0, h.pi0)


rows = []
for mu in [0.0, 0.1, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0]:
    for s in range(3):
        rows.append(dict(n=N, T=T, mu=mu, seed=s, gen=K, **run_rows(mu, s)))
df = pd.DataFrame(rows)
df.to_csv(ROOT / "results" / "bigramas" / "row_sampling_check.csv", index=False)
print(df.groupby("mu").entropy_ratio.agg(["mean", "std"]).round(3))
