"""Comprobaciones rápidas de metrics.py. Ejecutar: python src/check_metrics.py"""
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import metrics as M
import mu_star as A

rng = np.random.default_rng(0)

# 1. Mismo theta_0 y misma tau que A
for n in (10, 100, 1000):
    assert np.allclose(M.zipf(n, 1.1), A.zipf(n, 1.1), rtol=0, atol=1e-15)
    th = rng.dirichlet(np.ones(n))
    assert np.allclose(M.tau(th, 0.8), A.tau(th, 0.8), rtol=1e-12, atol=1e-15)

# 2. tau con tokens perdidos
th = np.array([0.5, 0.5, 0.0])
assert np.allclose(M.tau(th, 0.8), [0.5, 0.5, 0.0])

# 3. Casos conocidos de d_FR
p = np.r_[np.full(5, 0.2), np.zeros(5)]
q = p[::-1]
assert abs(M.d_fr(p, q) - math.pi / 2) < 1e-12          # disjuntas: pi/2
assert abs(M.d_euc(p, q) - 2 / math.sqrt(10)) < 1e-12   # euclídea: 2/sqrt(n)
assert M.d_fr(p, p) == 0.0
# coincide con la fórmula arccos del paper y es precisa para distancias pequeñas
a = M.zipf(50); b = a + 1e-9 * (np.eye(50)[0] - np.eye(50)[-1])
assert abs(M.d_fr(a, M.zipf(50)[::-1]) - math.acos(np.sqrt(a * M.zipf(50)[::-1]).sum())) < 1e-12
assert 1e-10 < M.d_fr(a, b) < 1e-7

# 4. Desigualdades de los Lemas 3 y 4 en pares aleatorios
for _ in range(2000):
    n = int(rng.integers(2, 200))
    a, b = rng.dirichlet(np.ones(n) * 0.3), rng.dirichlet(np.ones(n) * 0.3)
    a, b = np.clip(a, 1e-300, None), np.clip(b, 1e-300, None)
    a, b = a / a.sum(), b / b.sum()
    d, H, K = M.d_fr(a, b), M.hellinger(a, b), M.kl(a, b)
    assert math.sqrt(2) * H <= d + 1e-12                    # Lema 3, izquierda
    assert d <= math.pi / math.sqrt(2) * H + 1e-12          # Lema 3, derecha
    assert d <= math.pi / 2 * math.sqrt(K) + 1e-12          # Lema 4

# 5. CSV
row = M.metrics_row(M.zipf(10), M.zipf(10), level="sim1", mode="accumulate",
                    mu=1.0, T=0.8, seed=0, gen=0)
assert list(row) == M.CSV_COLUMNS

print("metrics.py: todas las comprobaciones OK")
