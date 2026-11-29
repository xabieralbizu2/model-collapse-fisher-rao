"""Comprueba que las métricas fila a fila coinciden con las comunes de src/metrics.py."""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import metrics  # noqa: E402
import metrics_filas as mf  # noqa: E402

rng = np.random.default_rng(0)
P, Q = rng.dirichlet(np.ones(50), 20), rng.dirichlet(np.ones(50), 20)
for i in range(20):
    assert abs(mf.d_fr(P, Q)[i] - metrics.d_fr(P[i], Q[i])) < 1e-9
    assert abs(mf.kl(P, Q)[i] - metrics.kl(P[i], Q[i])) < 1e-12
    assert abs(mf.entropy(P)[i] - metrics.entropy(P[i])) < 1e-12
    assert np.abs(mf.temperature(P, 0.7)[i] - metrics.tau(P[i], 0.7)).max() < 1e-12
print("métricas fila a fila: coinciden con src/metrics.py")
