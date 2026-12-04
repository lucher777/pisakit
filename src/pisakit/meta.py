"""
Cross-system fixed- and random-effects meta-analysis for plausible-value surveys.
"""

from __future__ import annotations

from typing import Any, Callable, Sequence

import numpy as np
import pandas as pd
from scipy import stats

from .models import fit_pv_ols
from .types import DesignSpec, EstimationResult, MetaPoolingResult


def pool_cross_system(
    data: pd.DataFrame,
    outcome_pattern: str,
    predictors: Sequence[str],
    term: str,
    system_col: str = "CNT",
    design: DesignSpec | None = None,
    estimator: Callable[..., EstimationResult] | None = None,
    estimator_kwargs: dict[str, Any] | None = None,
    alpha: float = 0.05,
) -> MetaPoolingResult:
    """Estimate a focal coefficient per education system and pool across systems.

    Performs inverse-variance fixed-effect and DerSimonian-Laird (1986)
    random-effects meta-analysis, reporting Cochran's Q, ``tau^2``, and ``I^2``.
    """
    if design is None:
        design = DesignSpec.from_preset("pisa")
    if system_col not in data.columns:
        raise KeyError(f"System column '{system_col}' not found in DataFrame.")

    fit_fn = fit_pv_ols if estimator is None else estimator
    extra_kw = dict(estimator_kwargs or {})

    systems = list(dict.fromkeys(data[system_col].tolist()))
    if len(systems) < 2:
        raise ValueError(f"At least 2 distinct systems required for meta pooling, got {len(systems)}.")

    sys_records: list[dict[str, Any]] = []
    for sys_code in systems:
        sub = data[data[system_col] == sys_code]
        res = fit_fn(
            data=sub,
            outcome_pattern=outcome_pattern,
            predictors=predictors,
            design=design,
            alpha=alpha,
            **extra_kw,
        )
        row = res.get_term(term)
        sys_records.append(
            {
                "system": str(sys_code),
                "n_obs": res.n_obs,
                "estimate": row.estimate,
                "se": row.se_total,
                "df": row.df,
                "p_value": row.p_value,
                "ci_low": row.ci_low,
                "ci_high": row.ci_high,
                "fmi": row.fmi,
            }
        )

    sys_df = pd.DataFrame(sys_records)
    est = sys_df["estimate"].to_numpy(dtype=np.float64)
    vi = np.maximum(sys_df["se"].to_numpy(dtype=np.float64) ** 2, 1e-18)
    w_fe = 1.0 / vi
    sum_w = float(np.sum(w_fe))

    pooled_fe = float(np.sum(w_fe * est) / sum_w)
    se_fe = float(np.sqrt(1.0 / sum_w))
    z_crit = float(stats.norm.ppf(1.0 - alpha / 2.0))
    ci_fe = (pooled_fe - z_crit * se_fe, pooled_fe + z_crit * se_fe)
    p_fe = float(2.0 * stats.norm.sf(abs(pooled_fe / se_fe)))

    q_stat = float(np.sum(w_fe * ((est - pooled_fe) ** 2)))
    q_df = len(systems) - 1
    q_pvalue = float(stats.chi2.sf(q_stat, df=q_df))

    c_denom = sum_w - float(np.sum(w_fe * w_fe)) / sum_w
    tau2 = max((q_stat - q_df) / c_denom, 0.0) if c_denom > 0.0 else 0.0
    i2 = max((q_stat - q_df) / q_stat, 0.0) if q_stat > 0.0 else 0.0

    w_re = 1.0 / (vi + tau2)
    sum_w_re = float(np.sum(w_re))
    pooled_re = float(np.sum(w_re * est) / sum_w_re)
    se_re = float(np.sqrt(1.0 / sum_w_re))
    ci_re = (pooled_re - z_crit * se_re, pooled_re + z_crit * se_re)
    p_re = float(2.0 * stats.norm.sf(abs(pooled_re / se_re)))

    sys_df["weight_fe_pct"] = 100.0 * w_fe / sum_w
    sys_df["weight_re_pct"] = 100.0 * w_re / sum_w_re

    return MetaPoolingResult(
        term=term,
        systems=[str(s) for s in systems],
        pooled_fe=pooled_fe,
        se_fe=se_fe,
        ci_fe=ci_fe,
        p_fe=p_fe,
        pooled_re=pooled_re,
        se_re=se_re,
        ci_re=ci_re,
        p_re=p_re,
        tau2=tau2,
        i2=i2,
        q_stat=q_stat,
        q_df=q_df,
        q_pvalue=q_pvalue,
        system_table=sys_df,
    )
