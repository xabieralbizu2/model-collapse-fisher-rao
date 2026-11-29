"""Barrido mu x n x T x semilla del bucle de bigramas. Salida: results/bigramas/sweep.csv"""
import itertools
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "bigramas"))

from bigram_loop import Human, run  # noqa: E402
from corpus import build_ids, load_tokens  # noqa: E402

NS = [100, 300, 1000]
TS = [0.7, 0.85, 1.0]
MUS = [0.0, 0.1, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0]
SEEDS = range(5)
K, ALPHA = 30, 50_000

_HUMANS = {}


def _human(n):
    if n not in _HUMANS:
        ids, _ = build_ids(load_tokens(), n)
        _HUMANS[n] = Human(ids, n)
    return _HUMANS[n]


def job(args):
    n, T, mu, seed = args
    rows = run(_human(n), mu=mu, T=T, K=K, alpha=ALPHA, seed=1000 * seed + 7)
    for r in rows:
        r.update(n=n, T=T, mu=mu, seed=seed)
    return rows


if __name__ == "__main__":
    grid = list(itertools.product(NS, TS, MUS, SEEDS))
    t0 = time.time()
    out = []
    with Pool(2) as pool:
        for i, rows in enumerate(pool.imap_unordered(job, grid, chunksize=4)):
            out.extend(rows)
            if i % 40 == 0:
                print(f"{i}/{len(grid)}  {time.time() - t0:.0f}s", flush=True)
    df = pd.DataFrame(out)
    cols = ["n", "mu", "T", "seed", "gen"] + [c for c in df.columns if c not in {"n", "mu", "T", "seed", "gen"}]
    (ROOT / "results" / "bigramas").mkdir(exist_ok=True)
    df[cols].sort_values(["n", "T", "mu", "seed", "gen"]).to_csv(ROOT / "results" / "bigramas" / "sweep.csv", index=False)
    print("done", len(df), f"{time.time() - t0:.0f}s")
