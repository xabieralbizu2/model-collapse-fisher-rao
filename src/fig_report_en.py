"""English three-panel figure for the final report: (a) Theorem 1 bound check,
(b) convergence with bias below the theoretical threshold, (c) thresholds."""
import os, sys
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from cycler import cycler
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mu_star as A, ode
from metrics import zipf, d_fr

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
plt.style.use(os.path.join(ROOT, "style.mplstyle"))
INK, ACC, G1, G2, G3 = "#14213D", "#9E2A2B", "#4A5568", "#8D99AE", "#B8C0CC"
T, ETA, KAPPA, S = A.DEFAULT_T, A.DEFAULT_ETA, A.DEFAULT_KAPPA, A.DEFAULT_S

n = 10; th0 = zipf(n, S)
init = np.full(n, 1e-3); init[0] = 1 - 1e-3 * (n - 1)
fig, axs = plt.subplots(1, 3, figsize=(7.4, 2.55))

# (a) bound check
mu = 2 * A.mu_star_fr(n, T, ETA, KAPPA, S)
bp = ode.bound_params(th0, T, mu, ETA, KAPPA)
ax = axs[0]
for kind, c, ls, lab in [("none", G2, ":", r"$\varepsilon=0$"), ("random", INK, "-", r"random $\varepsilon$"),
                         ("adversarial", ACC, "-", r"adversarial $\varepsilon$")]:
    t, Y = ode.integrate(init, th0, T, mu, ode.make_perturbation(kind, n, ETA, mu, seed=1), 120 / (1 + mu))
    d = np.array([d_fr(y / y.sum(), bp.theta_e) for y in Y])
    ax.plot((1 + mu) * t[1:], np.maximum(d[1:], 1e-12), ls, color=c, lw=1.2, label=lab)
    if kind == "adversarial":
        b = ode.theorem1_bound(t, Y, bp); m = ~np.isnan(b)
        ax.plot((1 + mu) * t[m], b[m], "-", color="k", lw=2, label="Theorem 1 bound")
ax.axhline(bp.eps_FR, color="k", ls="--", lw=0.7)
ax.text(1.3e-2, bp.eps_FR * 2.0, r"$\epsilon_{FR}$", fontsize=8)
ax.set(xscale="log", yscale="log", ylim=(1e-9, 2), xlabel=r"$(1+\mu)\,t$", ylabel=r"$d_{FR}(\theta(t),\theta_e)$")
ax.set_title(r"(a) $n=10$, $\mu=2\mu^*_{FR}$", fontsize=9)
ax.legend(loc="lower left", fontsize=6.5)

# (b) convergence with bias, mu far below mu*
ax = axs[1]
for mu2, c in [(0.3, G3), (1.0, G2), (3.0, G1), (30.0, INK)]:
    te = ode.equilibrium(th0, T, mu2)
    t, Y = ode.integrate(init, th0, T, mu2, ode.make_perturbation("adversarial", n, ETA, mu2), 40 / (1 + mu2))
    ax.plot((1 + mu2) * t[1:], [d_fr(y / y.sum(), te) for y in Y[1:]], "-", color=c, lw=1.2, label=rf"$\mu={mu2:g}$")
    ax.plot((1 + mu2) * t[1:], [d_fr(y / y.sum(), th0) for y in Y[1:]], ":", color=c, lw=1.4)
ax.set(xscale="log", yscale="log", ylim=(1e-5, 2), xlabel=r"$(1+\mu)\,t$",
       ylabel=r"to $\theta_e$ (solid), to $\theta_0$ (dotted)")
ax.set_title(r"(b) $\mu\ll\mu^*_{FR}$: converges, biased", fontsize=9)
ax.legend(loc="lower left", fontsize=6.5, ncol=2)

# (c) thresholds
tab = pd.read_csv(os.path.join(ROOT, "results", "thresholds_F4.csv"))
ax = axs[2]; nn = tab.n.to_numpy()
ax.plot(nn, tab.mu_star_FR, "o-", color=INK, label=r"$\mu^*_{FR}$ (Fisher-Rao)")
ax.plot(nn, tab.mu_star_Euc, "s--", color=G2, label=r"$\mu^*_{Euc}$ (Euclidean)")
ax.errorbar(nn, tab.mu_emp, yerr=[tab.mu_emp - tab.mu_emp_lo, tab.mu_emp_hi - tab.mu_emp],
            fmt="D-", color=ACC, capsize=3, label=r"$\mu_{emp}$ (simulation)")
ax.set(xscale="log", yscale="log", xlabel=r"number of outcomes $n$", ylabel=r"human/synthetic ratio $\mu$")
ax.set_xticks([10, 100, 1000]); ax.set_xticklabels(["10", "100", "1000"])
ax.set_title("(c) no-collapse thresholds", fontsize=9)
ax.legend(loc="upper left", fontsize=6.5)

fig.tight_layout(w_pad=0.6)
out = os.path.join(ROOT, "figures", "FB_report_en")
fig.savefig(out + ".pdf"); fig.savefig(out + ".png", dpi=170)
print("ok", out)
