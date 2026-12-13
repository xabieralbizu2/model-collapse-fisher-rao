# Model collapse under synthetic data: Fisher–Rao geometry, simulation and control

How much fresh human data must be mixed into recursive training to stop a generative model from collapsing? This project reproduces, stress-tests and extends the theory of [Marchi et al. (2026)](https://arxiv.org/abs/2609.18878), which answers that question with contraction bounds in the Fisher–Rao geometry of the probability simplex, and compares its predictions with experiments ranging from an exact simulation of the paper's process to a small language model.

**Report:** [`report/report_MDIA.pdf`](report/report_MDIA.pdf) (5 pages, English) · Final project for the MDIA course, MSc in Advanced Artificial Intelligence, ICAI (Universidad Pontificia Comillas), December 2026.

![Main results](figures/FB_report_en.png)

*(a) The Fisher–Rao bound of Theorem 1 always holds, but sits 60–140× above the true distance. (b) Far below the theoretical threshold the model still converges, but to an equilibrium biased away from the human distribution. (c) The human-data ratio needed in practice is of order one, while the theoretical thresholds grow by orders of magnitude with the vocabulary size n.*

## Key findings

| n (outcomes) | Empirical threshold μ_emp | Euclidean bound μ\*_Euc | Fisher–Rao bound μ\*_FR | μ\*_FR / μ_emp |
|---:|:---:|:---:|:---:|:---:|
| 10   | 1.2 | 43                | 2.9 × 10³ | 2.5 × 10³ |
| 100  | 2.0 | 8.6 × 10²         | 1.2 × 10⁶ | 5.9 × 10⁵ |
| 1000 | 2.7 | 1.4 × 10⁴         | 3.1 × 10⁸ | 1.2 × 10⁸ |

*μ = human samples per synthetic sample. Level-1 simulation, Zipf human distribution, temperature T = 0.8.*

1. **The theory is correct but very conservative.** The Fisher–Rao contraction bound is never violated, even under adversarial training error. But in simulation, in a bigram model trained on real text and in TinyStories-33M, a human-data ratio of order one prevents collapse, three to eight orders of magnitude below the theoretical requirement.
2. **Stability is not fidelity.** The theorem certifies convergence to the model's *own* equilibrium. What actually defines collapse is how far that equilibrium is from the human distribution: a bias that decays like 1/(1+μ) and that the theorem does not measure. The paper's headline claim (Fisher–Rao requires more human data than Euclidean analyses suggest) is true of the bounds, not of the process.
3. **Temperature, not dimension, drives the threshold.** The empirical threshold barely grows with n (≈ n^0.18), whereas the theoretical one grows like 1/δ² (≈ n^2.5), where δ is the probability of the rarest outcome. With T = 1 the equilibrium is exactly the human distribution and no extra human data is needed.
4. **Accumulate, don't replace.** If each generation replaces the training data instead of accumulating it, sampling noise is never averaged out and rare outcomes vanish (only ~30 % of the vocabulary survives at μ = 0.01).
5. **A Fisher–Rao regularizer is free human data.** A KL penalty towards a human reference, applied with the natural gradient, is exactly equivalent to raising μ to μ + λ. In practice it saved 2.3× human tokens in the bigram model and 3.4× human stories in TinyStories-33M.

## Approach

| Level | Model | What it tests |
|---|---|---|
| Theory | ODE on the probability simplex | Reproduces the Fisher–Rao contraction bound as an input-to-state stability estimate, with critical remarks on the original proof |
| 0 | Numerical integration of the ODE | Checks the bound under zero, random and adversarial training error |
| 1 | Categorical distribution (exact simulation of the paper's process) | Empirical collapse threshold versus the theoretical ones, n ∈ {10, 100, 1000} |
| 2 | Bigram language model on 11 Project Gutenberg books | Same question on real, chained text; temperature dependence |
| 3 | TinyStories-33M, retrained for four generations | Collapse in a neural language model, with a human-only control |
| Control | KL regularizer with natural gradient | Equivalence μ_eff = μ + λ and its practical savings |

## Repository structure

```
mu_star.py              Theoretical thresholds μ*_FR(n), μ*_Euc(n) and guaranteed radii
style.mplstyle          Shared figure style
src/
  figures_A.py          Theory figures (F1, F3)
  metrics.py            Distributions, temperature, Fisher–Rao and other distances, collapse metrics
  check_metrics.py      Unit checks (incl. the paper's Lemmas 3 and 4 on random pairs)
  ode.py                ODE, equilibrium, perturbations and the Theorem 1 bound
  sim_level1.py         Level-1 simulator and parameter sweep
  figures_B.py          Simulation figures (F2, F4, F5) and threshold table
  fig_report_en.py      Three-panel figure used in the report
  bigramas/             Level 2 (bigrams) and regularizer experiments (F6–F8, F10)
  lm/                   Level 3 (TinyStories-33M) (F9)
data/gutenberg/         Level-2 corpus
results/                CSV outputs (thresholds, sweeps)
figures/                All figures (PDF and PNG)
report/                 English report (LaTeX source and PDF)
informe/                Full Spanish working report (LaTeX)
```

## Reproducing the results

Requirements: Python 3.10+ with `numpy`, `scipy`, `pandas` and `matplotlib` (`pip install -r requirements.txt`). Level 3 additionally needs a GPU and `src/lm/requirements.txt`.

```bash
# Theory: thresholds and radii
python mu_star.py --T 0.7 0.8 1.0 1.2 --out results/mu_star.csv
python src/figures_A.py

# Levels 0-1: bound verification and simulation (~2 min)
python src/check_metrics.py
python src/sim_level1.py
python src/figures_B.py
python src/fig_report_en.py

# Level 2: bigrams and regularizer (~8 min)
python src/bigramas/run_sweep.py
python src/bigramas/check_row_sampling.py
python src/bigramas/analyze_theory.py
python src/bigramas/umbrales_equilibrio.py
python src/bigramas/run_regularizer.py
python src/bigramas/figures_C.py

# Level 3: TinyStories-33M (GPU)
bash src/lm/run_all.sh
python src/lm/resumen.py
python src/lm/plot_lm.py

# Report
cd report && latexmk -pdf report_MDIA
```

Default parameters (shared by all levels): Zipf human distribution with exponent s = 1.1, temperature T = 0.8, training-error bound η = 10⁻³, κ = 0.99, n ∈ {10, 100, 1000}.

**Regularizer weight.** In the per-round implementation (cross-entropy plus λ′·KL(θ₀‖θ)), the effective ratio is μ_eff = μ + λ′(1 + μ). To obtain μ + λ, set λ′ = λ/(1 + μ).

## Authors

Jacobo Banús Bertram · Xabier Albizu Arias · Matteo Ferrari Marín

## References

- M. Marchi, J. P. Silvestre, B. Gharesifard and P. Tabuada. *Preventing model collapse: a Fisher–Rao perspective on the dynamics of training with synthetic data.* arXiv:2609.18878, 2026.
- B. Gharesifard and P. Tabuada. *Preventing model collapse when training LLMs with synthetic data.* IEEE CDC, 2025.
- I. Shumailov et al. *AI models collapse when trained on recursively generated data.* Nature 631, 2024.
- R. Eldan and Y. Li. *TinyStories: how small can language models be and still speak coherent English?* arXiv:2305.07759, 2023.
