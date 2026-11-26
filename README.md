# OpenSeesPy + LHS + Lasso Surrogate & Sensitivity Analysis

A compact, reproducible Python workflow demonstrating **automated nonlinear finite-element modeling in OpenSeesPy**, **Latin Hypercube Sampling (LHS)**, **component-level hysteretic energy & residual-drift extraction**, and **5-fold cross-validated Lasso surrogate / sensitivity modeling**.

This standalone benchmark mirrors the computational pipeline used in large-scale parametric seismic demand and vulnerability studies—without exposing proprietary structural models.

## Workflow Overview

1. **Nonlinear FEM (`model_opensees.py`):** Builds a 2D fiber-section reinforced-concrete cantilever bridge column (`forceBeamColumn`, `Concrete02`, `Steel02`, P-Delta geometry, 3% Rayleigh damping) and runs nonlinear time-history analysis under synthetic near-field pulse excitations with an adaptive convergence fallback loop (`Newton` → `KrylovNewton` → `ModifiedNewton` → sub-stepping).
2. **Design of Experiments (`run_lhs_surrogate.py`):** Samples 50 structural/hazard configurations via `scipy.stats.qmc.LatinHypercube` across 7 parameters ($H$, $D$, $f'_c$, $f_y$, $\rho_l$, $PGV$, $T_p$) and logs peak drift, cumulative hysteretic energy, and residual drift to `results/lhs_dataset.csv`.
3. **Surrogate & Sensitivity Modeling:** Fits standardized 5-fold cross-validated `LassoCV` log-linear surrogates to quantify out-of-sample accuracy ($R^2$) and parameter sensitivities.

## Results

### Nonlinear Hysteresis & Cumulative Hysteretic Energy
![Hysteresis and Energy](results/hysteresis_and_energy.png)

### 5-Fold CV Lasso Surrogate & Standardized Parameter Sensitivities
![Surrogate and Sensitivity](results/surrogate_and_sensitivity.png)

## Quick Start

```bash
pip install -r requirements.txt
python model_opensees.py
python run_lhs_surrogate.py
```

Run automated verification tests:
```bash
pytest -v
```

## Related Publications

* **Malekzadeh, H.**, Eslamnia, H., & Moghadam, A. S. (2025). Probabilistic seismic demand modeling of continuous concrete box-girder bridges: emphasizing hysteretic energy and residual demands. *Advances in Bridge Engineering*, 6, Article 17. [DOI](https://doi.org/10.1186/s43251-025-00164-6)
* Eslamnia, H., **Malekzadeh, H.**, Jalali, S. A., & Moghadam, A. S. (2023). Seismic energy demands and optimal intensity measures for continuous concrete box-girder bridges. *Soil Dynamics and Earthquake Engineering*, 165, 107657. [DOI](https://doi.org/10.1016/j.soildyn.2022.107657)
