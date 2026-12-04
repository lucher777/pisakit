---
title: 'pisakit: Vectorized Plausible-Value, Replicate-Weight, Multilevel, and Sensitivity Inference for Large-Scale Educational Assessments'
tags:
  - Python
  - large-scale assessment
  - PISA
  - plausible values
  - balanced repeated replication
  - Rubin rules
  - sensitivity analysis
authors:
  - name: Kang Liu
    orcid: 0009-0004-3214-505X
    corresponding: true
    affiliation: 1
affiliations:
  - name: Faculty of Education, Shandong Normal University, Jinan, China
    index: 1
    ror: 01wy3h363
date: 16 November 2026
bibliography: paper.bib
---

# Summary

International large-scale assessments (ILSA) such as the Programme for International Student Assessment (PISA) [@oecd2023pisa2022], Trends in International Mathematics and Science Study (TIMSS), and Progress in International Reading Literacy Study (PIRLS) underpin comparative education policy and equity research. Valid inference on ILSA microdata must jointly account for two design features: latent student proficiency released as $M$ plausible values (PVs, typically $5$ or $10$), requiring multiple-imputation pooling [@rubin1987multiple; @barnard1999small], and two-stage stratified school-then-student sampling encoded via $R$ replicate weights (e.g., $R=80$ Fay balanced repeated replication weights in PISA or paired jackknife zones in TIMSS/PIRLS) [@wolter2007introduction].

`pisakit` is a pure-Python library built on NumPy [@harris2020array], SciPy [@virtanen2020scipy], and pandas [@mckinney2010data] that unifies end-to-end ILSA inference under a strongly typed API. Rather than iterating over $M \times (1 + R)$ dataset copies in Python loops, `pisakit` contracts weighted regressions across all PVs and replicate weights via rank-2 BLAS operations and propagates survey uncertainty—including finite Barnard–Rubin degrees of freedom—into Mundlak within–between decompositions [@mundlak1978pooling], weighted quantile regressions [@koenker1978regression], two-level random-intercept REML, cross-system random-effects meta-analysis [@dersimonian1986meta], and omitted-variable bias (OVB) sensitivity analysis [@cinelli2020making].

# Statement of need

Quantitative education researchers, applied econometricians, and policy analysts in Python lack a unified, design-consistent inference stack for PISA, TIMSS, and PIRLS microdata. Without native integration of plausible values, replicate weights, hierarchical clustering, and causal robustness diagnostics, practitioners often write fragile ad-hoc loops, regress solely on `PV1MATH` as an observed score, ignore school-level BRR variance, or evaluate OVB bounds with classical unweighted standard errors and infinite degrees of freedom.

`pisakit` addresses this gap in a dependency-minimal Python package featuring built-in survey presets (`pisa`, `timss`, `pirls`), Senate weight rescaling, zero-weight domain masking, bundled real OECD PISA 2022 benchmark data, a numerical parity verifier (`verify_numerical_equivalence`), a command-line interface (`pisakit`), and MkDocs documentation (`docs/`).

# State of the field

Existing Python and R tools address parts of survey or multiple-imputation modeling, but none combine vectorized PV–BRR estimation, multilevel REML, cross-system pooling, and survey-coupled sensitivity diagnostics. In Python, `statsmodels` [@seabold2010statsmodels] targets single-outcome weighted and mixed models, and `samplics` [@diallo2021samplics] provides replicate-weight variance for means, ratios, and single-outcome calibration, requiring manual outer loops for PVs, Barnard–Rubin degrees of freedom, and cross-system pooling. In R, `survey` [@lumley2004analysis] (with `mitools`), `intsvy` [@caro2017intsvy], and `RALSA` [@mirazchiyski2021ralsa] provide authoritative ILSA routines, whereas `sensemakr` implements Cinelli–Hazlett OVB bounds only for single-outcome, non-replicated OLS.

| Package (Lang.) | Rubin PVs + BR df | Fay BRR & JK2 | Multilevel REML | Survey OVB Bounds | Batched BLAS |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `statsmodels` (Py) | No | No | Unweighted / 1-lvl | No | No |
| `samplics` (Py) | No | Partial | No | No | No |
| `survey` (R) | Via `mitools` | Yes | Custom ext. | No | No |
| `intsvy` / `RALSA` (R) | Yes | Yes | External (`lme4`) | No | No |
| `sensemakr` (R) | No | No | No | Unweighted OLS | N/A |
| **`pisakit` (Py)** | **Yes** | **Yes** | **Yes (Woodbury)** | **Yes ($RV_q, RV_{q,\alpha}$)** | **Yes** |

# Software design

`pisakit` makes four deliberate architectural trade-offs for design consistency, computational efficiency, and maintainability:

1. **Standalone architecture over upstream patching.** Extending `statsmodels` or `samplics` via small patches was architecturally infeasible because both encapsulate single-response, single-weight model objects. Vectorizing $M \times (1+R)$ regressions (typically $810$ fits per PISA model) requires jointly contracting $(X_i \otimes X_i)^T W_{\text{rep}}$ and $(X_i \otimes Y_i)^T W_{\text{rep}}$ across all replicate weights and PVs before pooling. Keeping core dependencies limited to NumPy, SciPy, and pandas avoids fragile binary stacks while preserving full transparency.
2. **Exact Rubin–BRR variance propagation.** For estimand $\theta$ on PV $m \in \{1,\dots,M\}$, `pisakit` computes full-sample $\hat{Q}_m = \hat{\theta}(y^{(m)}, w_0)$ and replicate estimates $\hat{Q}_{m,r} = \hat{\theta}(y^{(m)}, w_r)$ ($r=1,\dots,R$). Within-imputation variance follows Fay's BRR operator $\hat{U}_m = \frac{1}{R(1-k)^2}\sum_{r=1}^R(\hat{Q}_{m,r}-\hat{Q}_m)^2$ (default $k=0.5$ for PISA; paired jackknife $c=1$ for `jk2` in TIMSS/PIRLS) [@wolter2007introduction]. Point estimates average as $\overline{Q}$, total variance equals $T = \overline{U} + (1+M^{-1})B$ [@rubin1987multiple], and inference uses Student-$t$ quantiles with Barnard–Rubin finite degrees of freedom $\nu^* = (\nu_{\text{old}}^{-1}+\nu_{\text{obs}}^{-1})^{-1}$ [@barnard1999small] alongside multivariate $D_1$ joint Wald tests (`joint_wald_test`) [@li1991large].
3. **Batched BLAS and rank-1 Woodbury kernels.** Instead of rebuilding design matrices inside nested loops, `_solve_batched_wls` accumulates rank-2 student outer products in cache-friendly chunks and dispatches one batched linear solve of shape $(1+R, p, p)$. `fit_pv_quantile` warm-starts asymmetric Laplace IRLS from this vectorized OLS solution, while `fit_pv_multilevel` reduces weighted two-level random-intercept REML to scalar profile optimization over $\lambda = \tau_0^2/\sigma^2$ via rank-1 cluster Woodbury updates, avoiding dense block-diagonal matrix inversions.
4. **Validated design presets and ten cohesive modules.** As shown in Figure 1, responsibilities are cleanly separated across ten modules: `types.py` (immutable `DesignSpec` presets and result containers), `weights.py` (Senate normalization, Asparouhov [-@asparouhov2006general] level-1 cluster weight scaling, Kish effective sample sizes, and unbiased zero-weight domain masking instead of naive row filtering), `datasets.py` and `synthetic.py` (bundled real PISA 2022 data and Hadamard $H_{80}=H_4\otimes H_{20}$ synthetic DGPs), `models.py` (vectorized estimators), `rubin.py` (scalar and $D_1$ combining rules), `sensitivity.py` (survey-coupled OVB bounds), `meta.py` (cross-system meta-pooling), and `equiv.py` and `cli.py` (parity verification and CLI automation).

![Ten-module software architecture of pisakit.](fig1_architecture.png)

In runtime benchmarks with $M=10$ PVs, $R=80$ replicates ($810$ weighted regressions, $p=8$), and $N=30{,}000$ students (Figure 2a; reproducible via `examples/benchmark_runtime.py`), `_solve_batched_wls` executes $6.2\times$ faster ($19.1\text{ ms}$ vs. $117.9\text{ ms}$) than a pure-NumPy loop. Figure 2b illustrates Mundlak within–between decompositions across $15$ full-sample PISA 2022 systems, showing between-school ESCS slopes ($42.2\text{--}134.5$ points per SD) substantially exceeding within-school slopes ($6.5\text{--}34.2$).

![Vectorized BLAS runtime scaling (a) and real PISA 2022 15-system ESCS gradient decomposition (b).](fig2_benchmark.png)

# Empirical benchmark and cross-package validation

The bundled real OECD PISA 2022 micro-slice (`FIN`, `JPN`, `KOR`, `EST`; $N=960$ students, $60$ schools, $M=5$ PVs, $R=80$ Fay BRR weights) supports end-to-end analysis and parity checks in a few calls:

```python
from pisakit import (
    DesignSpec, fit_pv_ols, fit_pv_within_between,
    load_pisa2022_micro_slice, pool_cross_system,
    sensitivity_analysis, verify_numerical_equivalence,
)
df = load_pisa2022_micro_slice()
spec = DesignSpec.from_preset("pisa", n_reps=80, n_pvs=5)
kw = dict(
    design=spec, system_col="CNT",
    add_system_fe=True, senate_weights=True,
)
ols = fit_pv_ols(df, "PV{k}MATH", ["escs", "female"], **kw)
wb = fit_pv_within_between(
    df, "PV{k}MATH", ["escs"], controls=["female"], **kw
)
meta = pool_cross_system(
    df, "PV{k}MATH", ["escs", "female"], term="escs", design=spec
)
ovb = sensitivity_analysis(
    df, "PV{k}MATH", treatment="escs", controls=["female"],
    benchmarks=["female"], **kw
)
parity = verify_numerical_equivalence(df)
```

On this four-country slice (Senate-weighted with system fixed effects), `fit_pv_ols` recovers a pooled ESCS math gradient of $38.97$ points per SD ($\text{SE}=5.10$, Barnard–Rubin $\text{df}=71.5$, $t=7.64$, $p=7.41\times 10^{-11}$, $\text{FMI}=0.068$). `fit_pv_within_between` separates within-school ($29.78$, $\text{SE}=4.46$) and between-school ($73.14$, $\text{SE}=16.36$) slopes (contextual difference $43.36$, $\text{SE}=16.50$, $p=0.0106$), while `pool_cross_system` estimates a random-effects slope of $37.72$ ($\text{SE}=8.26$, $I^2=74.2\%$).

Finite-sample calibration (`run_coverage_benchmark`, $80$ Monte Carlo two-stage cluster samples, $n_{\text{strata}}=20$, $40$ schools, $16$ students/school, $\text{ICC}=0.35$, $M=5$, $R=40$, true $\beta_{\text{escs}}=24.0$; Figure 3a) confirms that naive weighted OLS on `PV1MATH` alone collapses $95\%$ CI coverage to **22.5%** ($\text{SE}/\text{SD}=0.18$) and naive unweighted OLS yields **81.2%** ($\text{SE}/\text{SD}=0.69$), whereas `pisakit` achieves nominal **95.0%** coverage ($\text{SE}/\text{SD}=1.02$).

![Monte Carlo 95% confidence interval coverage (a), real PISA 2022 four-country OVB contour (b), and 15-system robustness bounds (c).](fig3_validation.png)

On the four-country slice (Figure 3b), `pisakit` yields $RV_1=58.3\%$ and $RV_{1,0.05}=48.1\%$ ($t_{\text{crit}}=1.994$, $\text{df}=71.5$); an unobserved confounder $3\times$ as strong as `female` barely shifts the slope ($38.79$, $t=7.35$). Across $15$ full-sample PISA 2022 systems (Figure 3c), $RV_1$ spans $77.9\%\text{--}95.5\%$ and $RV_{1,0.05}$ spans $73.4\%\text{--}95.0\%$. Finally, `verify_numerical_equivalence()` confirms across all $405$ slice regressions that `_solve_batched_wls` matches `scipy.linalg.lstsq` within $1.11\times 10^{-11}$, `fit_pv_ols` matches a from-scratch OECD Fay BRR + Barnard–Rubin loop within $1.41\times 10^{-12}$, and Woodbury REML matches explicit dense covariance inversion within $4.27\times 10^{-11}$, backed by Linux/Windows CI across Python `3.10`--`3.12`, $100\%$ public docstring coverage, and $47$ passing `pytest` tests (`0` skipped).

# Research impact statement

`pisakit` provides a transparent, reproducible Python foundation for comparative education, psychometrics, and policy-evaluation workflows working with OECD PISA, IEA TIMSS, and PIRLS microdata. By coupling exact Rubin–BRR variance propagation, Woodbury multilevel REML, cross-system meta-pooling, and finite-df sensitivity contours behind a single validated API, the library eliminates error-prone ad-hoc scripting and removes the need for proprietary tools or custom R-to-Python bridges. Community readiness is supported by bundled de-identified OECD PISA 2022 benchmark data and a 15-system reference summary, machine-precision cross-package equivalence checks, reproducible CLI and runtime benchmark scripts (`pisakit equiv`, `pisakit demo-real`, `examples/benchmark_runtime.py`), online MkDocs documentation, contributor guidelines (`CONTRIBUTING.md`), and cross-platform CI.

# AI usage disclosure

The author conceived the software, specified all statistical estimators and survey-design rules (Fay BRR/JK2 variance, Barnard–Rubin degrees of freedom, rank-2 BLAS contraction, Woodbury REML, and survey-coupled sensitivity bounds), and designed the numerical validation strategy. During engineering refinement and manuscript preparation, generative AI tools (Claude, Anthropic; Gemini, Google) were used to assist with code refactoring, type annotations, docstring and unit-test scaffolding, reference metadata checks, and prose editing. All code, tests, documentation, and text were line-by-line reviewed by the author and independently verified against reference implementations ($< 10^{-10}$ error) and cross-platform CI. The author assumes full responsibility for all content.

# Acknowledgements

The author thanks open-source maintainers across the NumPy, SciPy, and pandas communities and the OECD PISA data team [@oecd2023pisa2022] for making comparative large-scale microdata publicly accessible. The author declares no competing financial interests.

# References
