# Finite-Distortion Translation-Invariant Metrics for Three-Dimensional $\Phi^4_3$ Calibration: Constrained Obstructions and Gaussian Action Recovery

**Paper:** [PDF](onsager-machlup-phi43-finite-distortion-metric.pdf) · [Zenodo record](https://doi.org/10.5281/zenodo.25767247)

**Author:** Yitzchak Shmalo (The Hebrew University of Jerusalem; Axia BRAG Research Partnership)

## Overview

This repository accompanies the paper *"Finite-Distortion Translation-Invariant Metrics for Three-Dimensional $\Phi^4_3$ Calibration: Constrained Obstructions and Gaussian Action Recovery"*, establishing four unconditional theorems motivated by the alternative-metric question of Gasteratos and Selk (*J. Stat. Phys.* 193, 45, 2026, Section 7):

1. **Constrained Gaussian Small-Ball Exponents and Nonconvex Distortion Obstructions (Theorem 2.1):** Exact evaluation of the constrained small-ball multiplier $L_2 = 4$ ($H^{-1}$) and exact sextic contour proof of $L_4 = 9/4$ ($H^{-2}$) for the centered three-dimensional Gaussian free field $\gamma$; for any translation-invariant metric whose balls satisfy a zero-deficit small-ball condition, nonconvex distortion obstructions $D \ge D_a$, sharpened via Gaussian concentration and ball enlargement to $D > 1.2606$ in $H^{-1}$ and $D > 3/2$ in $H^{-2}$.
2. **Calibrated Signed Quadratic Form and Dyadic Mass Shift (Theorem 3.1):** Smooth plateau-transition-reward Fourier multiplier $P(K, b)$ uniquely solving the $\Phi^4_3$ trace-and-sunset counterterm calibration $3\lambda\operatorname{tr}(C - G) - 6\lambda^2(T(C) - T(G)) = \ell_0$, linear log-determinant growth $D_L \ge cL/3$, continuum and dyadic determinant limits, and coarse-grid effective mass convergence $\beta = \ell_0 - m + o(1)$.
3. **Complete Translation-Invariant Finite-Distortion Metric and Transition Necessity (Theorem 4.1 & Proposition 4.2):** Explicit complete bi-Lipschitz invariant metric $D$ on $H^{-\sigma}(\mathbb{T}^3)$ (existence scale $L = 10^{37}$ in $H^{-1}$, $L = 10^{45}$ in $H^{-2}$) obeying a deterministic two-alternative ball inclusion, plus an explicit discrete-lattice counterexample on $2\pi\mathbb{Z}^3$ proving the moving transition test cannot be dropped.
4. **Free Gaussian Action Recovery and Residual Rough-Center Oscillation (Theorem 5.1):** Unconditional recovery of the free Gaussian Onsager--Machlup action $\frac{1}{2}\langle h, Ah\rangle$ on $H^1(\mathbb{T}^3)$ (including exponential negligibility of the second alternative), and dense $G_\delta$ rough-center oscillation ($\liminf = 0$, $\limsup = +\infty$) outside $H^1(\mathbb{T}^3)$ via two-sign union covering and Baire category.

## Reproducibility

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python3 code/verify_and_plot.py
```

Requires Python 3.10+, `python-flint`, `numpy`, `scipy`, and `matplotlib` (runs in ~2.8 s single-threaded).
