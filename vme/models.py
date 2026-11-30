"""Two-pass estimation and time-series inference."""

import numpy as np
import pandas as pd
from scipy import linalg, stats
import statsmodels.api as sm
from statsmodels.stats.multitest import multipletests

from .data import MARKETS, PORTFOLIO_NAMES, STYLES

SPECS = {
    "MKT": ("MKT",),
    "VAL": ("VAL",),
    "MOM": ("MOM",),
    "MKT + VAL": ("MKT", "VAL"),
    "MKT + MOM": ("MKT", "MOM"),
    "MKT + VAL + MOM": ("MKT", "VAL", "MOM"),
}
FULL_MODEL = "MKT + VAL + MOM"
HAC_LAGS = 6


def design(values):
    return np.column_stack([np.ones(len(values)), values])


def ols(x, y):
    coefficients, _, rank, _ = np.linalg.lstsq(x, y, rcond=None)
    if rank != x.shape[1]:
        raise ValueError(f"Rank-deficient OLS design ({rank}/{x.shape[1]})")
    return coefficients


def two_pass(factors, returns):
    first = ols(design(factors), returns)
    exposures = design(first[1:].T)
    second = ols(exposures, returns.T).T
    return first, exposures, second


def mean_inference(values, lags=HAC_LAGS):
    """Column-wise IID Fama–MacBeth and Bartlett Newey–West inference."""
    n = len(values)
    mean = values.mean(axis=0)
    residuals = values - mean
    iid = values.std(axis=0, ddof=1) / np.sqrt(n)
    long_run = np.mean(residuals**2, axis=0)
    lags = min(lags, n - 1)
    for lag in range(1, lags + 1):
        weight = 1 - lag / (lags + 1)
        long_run += 2 * weight * (residuals[lag:] * residuals[:-lag]).sum(axis=0) / n
    se = np.sqrt(np.maximum(long_run, 0) / (n - 1))
    with np.errstate(divide="ignore", invalid="ignore"):
        t_hac = mean / se
        t_iid = mean / iid
    critical = stats.t.ppf(0.975, n - 1)
    return {
        "estimate": mean, "iid_se": iid, "iid_t": t_iid,
        "iid_p": 2 * stats.t.sf(np.abs(t_iid), n - 1),
        "hac_se": se, "hac_t": t_hac, "hac_p": 2 * stats.t.sf(np.abs(t_hac), n - 1),
        "hac_ci_low": mean - critical * se, "hac_ci_high": mean + critical * se,
    }


def circular_blocks(length, repetitions, block, seed):
    """Resample each month as a vector, using common blocks across all series."""
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, length, size=(repetitions, (length + block - 1) // block))
    return ((starts[:, :, None] + np.arange(block)) % length).reshape(repetitions, -1)[:, :length]


def grs(factors, errors, alphas):
    """Classical Gibbons–Ross–Shanken F test under the IID normal model."""
    t, n = errors.shape
    k = factors.shape[1]
    covariance = errors.T @ errors / t
    if t <= n + k or np.linalg.matrix_rank(covariance) < n:
        return np.nan, np.nan
    centered = factors - factors.mean(axis=0)
    factor_covariance = centered.T @ centered / t
    factor_means = factors.mean(axis=0)
    factor_sr_sq = factor_means @ np.linalg.solve(factor_covariance, factor_means)
    statistic = (t - n - k) / n * (
        alphas @ np.linalg.solve(covariance, alphas)
    ) / (1 + factor_sr_sq)
    return statistic, stats.f.sf(statistic, n, t - n - k)


def spanning_portfolios(returns):
    """Select actual columns that span the test assets for the GRS test."""
    rank = np.linalg.matrix_rank(returns)
    _, _, pivots = linalg.qr(returns, mode="economic", pivoting=True)
    return np.sort(pivots[:rank])


def regression(x, y):
    return sm.OLS(y, x).fit(
        cov_type="HAC", cov_kwds={"maxlags": HAC_LAGS, "use_correction": True}, use_t=True,
    )


def baseline(panel, samples, repetitions, seed):
    comparisons, premia, monthly, coefficients, fitted, monotonic = [], [], [], [], [], []
    names = list(PORTFOLIO_NAMES)
    for sample_name, sample in samples.items():
        returns = sample[names].to_numpy()
        t, n = returns.shape
        means = returns.mean(axis=0)
        basis = spanning_portfolios(returns)
        redundant = [name for i, name in enumerate(names) if i not in basis]
        boot = circular_blocks(t, repetitions, block=12, seed=seed)
        for model, factors in SPECS.items():
            x = sample[list(factors)].to_numpy()
            first, exposures, second = two_pass(x, returns)
            errors = returns - design(x) @ first
            actual_variation = ((returns - means)**2).sum(axis=0)
            r2 = 1 - (errors**2).sum(axis=0) / actual_variation
            adj_r2 = 1 - (1 - r2) * (t - 1) / (t - len(factors) - 1)
            predicted = exposures @ second.mean(axis=0)
            pricing_error = means - predicted
            grs_stat, grs_p = grs(x, errors[:, basis], first[0, basis])
            second_stats = mean_inference(second)
            bootstrap_premia = np.array([
                two_pass(x[idx], returns[idx])[2].mean(axis=0) for idx in boot
            ])
            boot_ci = np.quantile(bootstrap_premia, [0.025, 0.975], axis=0)
            common = {"sample": sample_name, "model": model}
            terms = ("constant", *factors)
            comparisons.append(common | {
                "months": t, "portfolios": n, "first_month": str(sample.index[0]),
                "last_month": str(sample.index[-1]), "mean_ts_r2": r2.mean(),
                "mean_ts_adj_r2": adj_r2.mean(), "rms_alpha_bp": np.sqrt(np.mean(first[0]**2)) * 10000,
                "grs_f": grs_stat, "grs_p_iid": grs_p, "grs_n": len(basis),
                "grs_df_denominator": t - len(basis) - len(factors),
                "grs_basis_excluded": " ".join(redundant),
                "cs_r2": 1 - (pricing_error**2).sum() / ((means - means.mean())**2).sum(),
                "cs_rmse_bp": np.sqrt(np.mean(pricing_error**2)) * 10000,
                "cs_mae_bp": np.abs(pricing_error).mean() * 10000,
            })
            for i, term in enumerate(terms):
                premia.append(common | {"term": term} | {
                    key: value[i] for key, value in second_stats.items()
                } | {
                    "bootstrap_ci_low": boot_ci[0, i], "bootstrap_ci_high": boot_ci[1, i],
                    "factor_mean": x[:, i - 1].mean() if i else np.nan,
                })
            monthly.append(pd.DataFrame(second, index=sample.index, columns=terms).assign(**common))
            for j, name in enumerate(names):
                result = regression(design(x), returns[:, j])
                for i, term in enumerate(("alpha", *factors)):
                    coefficients.append(common | {
                        "portfolio": name, "term": term, "estimate": first[i, j],
                        "hac_se": result.bse[i], "hac_t": result.tvalues[i], "hac_p": result.pvalues[i],
                        "ts_r2": r2[j], "ts_adj_r2": adj_r2[j],
                    })
                fitted.append(common | {
                    "portfolio": name, "mean_return": means[j], "fitted_mean_return": predicted[j],
                    "pricing_error": pricing_error[j],
                })
            if model == FULL_MODEL:
                for market in MARKETS:
                    for style in STYLES:
                        portfolios = [names.index(f"{style}{rank}_{market}") for rank in (1, 2, 3)]
                        spread = returns[:, portfolios[2]] - returns[:, portfolios[0]]
                        term_index = terms.index(style)
                        betas = first[term_index, portfolios]
                        spread_fit = regression(design(x), spread)
                        monotonic.append(common | {
                            "market": market, "sort": style, "beta_low": betas[0], "beta_mid": betas[1],
                            "beta_high": betas[2], "increasing": bool(np.all(np.diff(betas) > 0)),
                            "beta_high_minus_low": spread_fit.params[term_index],
                            "hac_p_spread_beta": spread_fit.pvalues[term_index],
                        })
    monotonic = pd.DataFrame(monotonic)
    monotonic["holm_p_spread_beta"] = monotonic.groupby("sample")["hac_p_spread_beta"].transform(
        lambda p: multipletests(p, method="holm")[1],
    )
    coefficients = pd.DataFrame(coefficients)
    coefficients["holm_p"] = coefficients.groupby(["sample", "model", "term"])["hac_p"].transform(
        lambda p: multipletests(p, method="holm")[1],
    )
    return {
        "model_comparison": pd.DataFrame(comparisons),
        "fmb_premia": pd.DataFrame(premia),
        "fmb_monthly": pd.concat(monthly).reset_index(),
        "time_series_estimates": coefficients,
        "cross_section_fitted": pd.DataFrame(fitted),
        "beta_monotonicity": monotonic,
        "return_factor_correlations": panel[names].join(panel[["MKT", "VAL", "MOM"]])
        .corr().loc[names, ["MKT", "VAL", "MOM"]].reset_index(names="portfolio"),
    }
