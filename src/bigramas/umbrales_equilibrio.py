"""Comprobaciones de coherencia con las partes A y B del informe común.
1. Umbral en el equilibrio de la ecuación (t -> infinito) con dos criterios: rho >= 0,9 (nuestro) y
   distancia media de Fisher-Rao <= 0,1 (el de la sección 6.1), para varias temperaturas.
2. Cotas inferiores del umbral del Teorema 1 por contexto: (s+1)/(T delta) (primera rama),
   2 s/(T delta) (segunda rama) y la aproximación 2/(T delta^2) de la parte A.
Salida: results/bigramas/*.csv."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "bigramas"))
from bigram_loop import Human  # noqa: E402
from corpus import build_ids, load_tokens  # noqa: E402
from metrics_filas import d_fr, normalize_rows, temperature  # noqa: E402
from theory import entropy_ratio, weighted_quantile  # noqa: E402

OUT = ROOT / "results" / "bigramas"
OUT.mkdir(exist_ok=True)


def equilibrium(P0, mu, T, s_end=60.0, h=0.5):
    th = P0.copy()                                  # tiempo s = (1+mu) t
    for _ in range(int(s_end / h)):
        th = th + h * ((temperature(th, T) + mu * P0) / (1 + mu) - th)
    return normalize_rows(th)


toks = load_tokens()
eq, bd = [], []
mus = np.geomspace(0.5, 6, 12)
for n in (100, 300, 1000):
    ids, _ = build_ids(toks, n)
    h = Human(ids, n)
    w = h.pi0 / h.pi0.sum()
    s = (h.P0 > 0).sum(1)
    delta = np.where(h.P0 > 0, h.P0, np.inf).min(1)
    for T in (0.7, 0.8, 0.85):
        q = lambda x: weighted_quantile(x, w, 0.5)
        bd.append(dict(n=n, T=T, rama1=q((s + 1) / (T * delta)), rama2=q(2 * s / (T * delta)),
                       aprox_A=q(2 / (T * delta**2)), delta_med=q(delta), s_med=q(s.astype(float)),
                       frac_rama1_mayor=float(w[(s + 1) / delta > 2 * s / delta].sum())))
        for mu in mus:
            th = equilibrium(h.P0, mu, T)
            eq.append(dict(n=n, T=T, mu=mu, rho=entropy_ratio(th, h.P0, h.pi0), D=float((w * d_fr(th, h.P0)).sum())))
    print(n, flush=True)
eq = pd.DataFrame(eq); bd = pd.DataFrame(bd)
eq.to_csv(OUT / "equilibrio.csv", index=False); bd.to_csv(OUT / "cotas_teorema1.csv", index=False)
res = []
for (n, T), g in eq.groupby(["n", "T"]):
    f = lambda x, y, c: float(np.exp(np.interp(c, x, np.log(y))))
    res.append(dict(n=n, T=T, mu_rho09=f(g.rho.values, g.mu.values, 0.9),
                    mu_D01=f(-g.D.values, g.mu.values, -0.1)))
res = pd.DataFrame(res); res.to_csv(OUT / "umbrales_equilibrio.csv", index=False)
print(res.round(2).to_string()); print(bd.to_string())
