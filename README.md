# Colapso de modelos por datos sintéticos: geometría de Fisher-Rao, simulación y control

Proyecto final MDIA. Estudia cuánto dato humano hace falta para evitar el colapso
al entrenar recursivamente con datos sintéticos, a partir de
Marchi, Silvestre, Gharesifard y Tabuada, *Preventing Model Collapse: A Fisher-Rao
Perspective on the Dynamics of Training with Synthetic Data* (arXiv:2609.18878).

## Estructura

```
.
├── mu_star.py              (A) umbrales teóricos mu*_FR(n), mu*_Euc(n) y radios
├── style.mplstyle          estilo común de las figuras
├── src/
│   ├── figures_A.py        (A) figuras F1 y F3
│   ├── metrics.py          (B) theta_0, tau, distancias, métricas y formato CSV
│   ├── check_metrics.py    (B) comprobaciones (incl. desigualdades Hellinger/FR/KL)
│   ├── ode.py              (B) EDO, equilibrio, perturbaciones y cota del Teorema 1
│   ├── sim_level1.py       (B) simulador de nivel 1 y barrido
│   └── figures_B.py        (B) figuras F2, F4, F5 y tabla de umbrales
│   ├── bigramas/           (C) nivel 2, regularizador y figuras F6, F7, F8, F10
│   └── lm/                 (C) nivel 3: TinyStories-33M y figura F9
├── data/gutenberg/         (C) corpus del nivel 2
├── results/
│   ├── mu_star.csv         (A) umbrales teóricos
│   ├── level1.csv          (B) barrido de la simulación
│   └── thresholds_F4.csv   (B) umbrales empíricos y teóricos
├── figures/                F1–F10 en PDF (vectorial) y PNG
└── informe/
    ├── informe.tex         documento principal (compilar aquí)
    ├── macros.tex          notación común (avisar antes de cambiarla)
    ├── macros_c.tex        dos macros más de la parte C
    └── secciones/          una sección por archivo
```

## Informe

| Sección | Archivo | Autor |
|---|---|---|
| 1 Introducción | `sec1_introduccion.tex` | Todos |
| 2 Geometría del símplex | `sec2_geometria.tex` | A |
| 3 El modelo: del bucle a la EDO | `sec3_modelo.tex` | A |
| 4 Resultados teóricos (Lema 1, Teorema 1 ISS, Prop. 1, críticas) | `sec4_resultados.tex` | A |
| 5 Verificación numérica de la cota | `sec5_verificacion.tex` | B |
| 6.1 Nivel 1: categórica con datos acumulados | `sec6_1_nivel1.tex` | B |
| 6.2 Nivel 2: bigramas con texto real | `sec6_2_bigramas.tex` | C |
| 6.3 Nivel 3: TinyStories-33M | `sec6_3_lm.tex` | C |
| 7.1 Regularizador: mu_eff = mu + lambda_reg | `sec7_1_mueff.tex` | A |
| 7.2 Regularizador hacia una referencia | `sec7_2_regularizador.tex` | C |
| 8 Discusión y conclusiones | `sec8_parrafo_A.tex`, `sec8_parrafo_B.tex`, `sec8_parrafo_C.tex` | Todos |
| A Código y reproducibilidad | `apendice_codigo.tex` | A, B y C |

Para añadir una sección: crear el archivo en `informe/secciones/` y descomentar su
`\input` en `informe.tex`.

Compilar:

```
cd informe
latexmk -pdf informe
```

## Reproducir los resultados

Requisitos: Python 3 con `numpy`, `scipy`, `pandas` y `matplotlib`.

```
python mu_star.py --T 0.7 0.8 1.0 1.2 --out results/mu_star.csv
python src/figures_A.py        # F1, F3
python src/check_metrics.py    # comprobaciones (segundos)
python src/sim_level1.py       # barrido -> results/level1.csv (~2 min)
python src/figures_B.py        # F2, F4, F5 y results/thresholds_F4.csv
python src/bigramas/run_sweep.py            # nivel 2 (~8 min)
python src/bigramas/check_row_sampling.py
python src/bigramas/analyze_theory.py
python src/bigramas/umbrales_equilibrio.py
python src/bigramas/run_regularizer.py
python src/bigramas/figures_C.py            # F6, F7, F8, F10
bash src/lm/run_all.sh                      # nivel 3 (tarjeta gráfica; src/lm/requirements.txt)
python src/lm/resumen.py
python src/lm/plot_lm.py                    # F9
```

## Parámetros comunes

theta_0 Zipf con s = 1.1, T = 0.8, eta = 1e-3, kappa = 0.99, n en {10, 100, 1000}.

## Peso del regularizador

En la versión por rondas del regularizador (entropía cruzada + lambda'·KL(theta_0 || theta)),
el mu efectivo es mu + lambda'(1 + mu). Para obtener mu + lambda_reg hay que tomar
lambda' = lambda_reg / (1 + mu). Ver la sección 7.1 del informe.
