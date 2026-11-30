"""Walk-forward pricing of markets excluded from the risk-premium fit."""

import numpy as np
import pandas as pd

from .data import EQUITY, MARKETS, NON_EQUITY, PUBLICATION_SPLIT, STYLES, portfolio_columns
from .models import circular_blocks, design, ols

MARKET_ONLY = "MKT"
HISTORICAL = "Historical mean"
GLOBAL = "MKT + global VAL + MOM"
FOREIGN_VAL = "MKT + foreign VAL"
FOREIGN_MOM = "MKT + foreign MOM"
FOREIGN = "MKT + foreign VAL + MOM"
MIN_PREMIUM_MONTHS = 36
PRIMARY = "120m expanding"


def market_roles(target):
    own = EQUITY if target in EQUITY else NON_EQUITY
    foreign = NON_EQUITY if target in EQUITY else EQUITY
    return tuple(m for m in own if m != target), foreign


def baskets(panel, markets):
    return {
        style: panel[[f"{style}_{m}" for m in markets]].mean(axis=1).to_numpy()
        for style in STYLES
    }


def lagged_estimation(factors, returns, train_columns, window):
    """At row t, betas end at t−1 and the source CSR uses the return at t."""
    n, k = factors.shape
    x = design(factors)
    betas = np.full((n, returns.shape[1], k), np.nan)
    prices = np.full((n, k + 1), np.nan)
    conditions = np.full(n, np.nan)
    for end in range(window, n):
        first = ols(x[end-window:end], returns[end-window:end])
        betas[end] = first[1:].T
        exposures = betas[end, train_columns]
        prices[end] = ols(design(exposures), returns[end, train_columns])
        scaled = (exposures - exposures.mean(axis=0)) / exposures.std(axis=0, ddof=0)
        conditions[end] = np.linalg.cond(design(scaled))
    return betas, prices, conditions


def lagged_prices(prices, split_position, frozen):
    observed = pd.DataFrame(prices).expanding(min_periods=MIN_PREMIUM_MONTHS).mean().shift(1)
    if frozen:
        observed.iloc[split_position:] = observed.iloc[split_position].to_numpy()
    return observed.to_numpy()


def walk_forward(panel, split=PUBLICATION_SPLIT):
    variants = [(PRIMARY, 120, False), ("60m expanding", 60, False), ("120m frozen premia", 120, True)]
    split_position = panel.index.get_loc(split)
    if split_position < 120 + MIN_PREMIUM_MONTHS:
        raise ValueError(f"Need 120 beta months and {MIN_PREMIUM_MONTHS} source pricing months before {split}.")
    projection_rows, risk_prices, folds = [], [], []
    all_baskets = baskets(panel, tuple(MARKETS))
    month = panel.index[split_position:]
    for target in MARKETS:
        source, foreign = market_roles(target)
        target_names = portfolio_columns((target,))
        source_names = portfolio_columns(source)
        folds.append({
            "target_market": target, "family": "Equity" if target in EQUITY else "Non-equity",
            "source_markets": " ".join(source), "foreign_factor_markets": " ".join(foreign),
            "target_portfolios": len(target_names), "source_portfolios": len(source_names),
        })
        names = target_names + source_names
        returns = panel[names].to_numpy()
        realized = panel.loc[month, target_names].to_numpy()
        source_columns = np.arange(len(target_names), len(names))
        other_baskets = baskets(panel, foreign)
        mkt = panel["MKT"].to_numpy()
        specifications = {
            MARKET_ONLY: {"MKT": mkt},
            GLOBAL: {"MKT": mkt} | all_baskets,
            FOREIGN_VAL: {"MKT": mkt, "VAL": other_baskets["VAL"]},
            FOREIGN_MOM: {"MKT": mkt, "MOM": other_baskets["MOM"]},
            FOREIGN: {"MKT": mkt} | other_baskets,
        }
        for variant, window, frozen in variants:
            historical = panel[target_names].expanding().mean().shift(1).loc[month].to_numpy()
            forecasts = {HISTORICAL: historical}
            for model, factors in specifications.items():
                x = np.column_stack(list(factors.values()))
                betas, source_csr, condition = lagged_estimation(x, returns, source_columns, window)
                prices = lagged_prices(source_csr, split_position, frozen)[split_position:]
                target_betas = betas[split_position:, :len(target_names)]
                forecasts[model] = prices[:, :1] + np.einsum("tnk,tk->tn", target_betas, prices[:, 1:])
                information = pd.DataFrame(prices, index=month, columns=[f"lagged_{k}" for k in ("constant", *factors)])
                information["source_cs_condition"] = condition[split_position:]
                risk_prices.append(information.assign(variant=variant, market=target, model=model))
            for model, predicted in forecasts.items():
                if not np.isfinite(predicted).all():
                    raise ValueError(f"Missing forecast: {target}, {variant}, {model}")
                projection_rows.append(pd.DataFrame({
                    "month": month.repeat(len(target_names)), "portfolio": np.tile(target_names, len(month)),
                    "variant": variant, "market": target, "model": model,
                    "realized": realized.ravel(), "forecast": predicted.ravel(),
                }))
    return pd.concat(projection_rows, ignore_index=True), pd.concat(risk_prices).reset_index(), pd.DataFrame(folds)


def forecast_metrics(forecasts, repetitions, seed):
    levels = forecasts.copy()
    levels["asset"] = levels["portfolio"]
    pairs = levels.loc[levels["portfolio"].str[3].isin(["1", "3"])].copy()
    pairs["asset"] = pairs["portfolio"].str[:3] + "_" + pairs["market"]
    sign = np.where(pairs["portfolio"].str[3].eq("3"), 1, -1)
    pairs[["realized", "forecast"]] = pairs[["realized", "forecast"]].mul(sign, axis=0)
    pairs = pairs.groupby(["month", "variant", "market", "model", "asset"], as_index=False)[
        ["realized", "forecast"]
    ].sum()
    outputs = []
    for endpoint, frame in (("Levels", levels), ("High minus low", pairs)):
        for variant, group in frame.groupby("variant", sort=False):
            scopes = {"All": tuple(MARKETS), "Equity": EQUITY, "Non-equity": NON_EQUITY} | {
                m: (m,) for m in MARKETS
            }
            for scope, markets in scopes.items():
                selected = group.loc[group["market"].isin(markets)]
                errors = selected.assign(error=selected["realized"] - selected["forecast"]).pivot(
                    index=["month", "asset"], columns="model", values="error",
                )
                if errors.isna().any().any():
                    raise ValueError("Expected matching dates and assets for all forecasting models.")
                monthly_mse = errors.pow(2).groupby("month").mean()
                months = len(monthly_mse)
                block = circular_blocks(months, repetitions, block=12, seed=seed)
                benchmark = monthly_mse[MARKET_ONLY].to_numpy()
                for model in monthly_mse:
                    loss = monthly_mse[model].to_numpy()
                    rmse = np.sqrt(loss.mean())
                    bias_rmse = np.sqrt(np.mean(errors[model].groupby("asset").mean()**2))
                    draws = np.sqrt(loss[block].mean(axis=1)) - np.sqrt(benchmark[block].mean(axis=1))
                    lo, hi = np.quantile(draws, [0.025, 0.975])
                    outputs.append({
                        "endpoint": endpoint, "variant": variant, "scope": scope, "model": model,
                        "months": months, "assets": selected["asset"].nunique(),
                        "rmse_bp": rmse * 10000, "rms_mean_error_bp": bias_rmse * 10000,
                        "oos_r2_vs_mkt": 1 - loss.mean() / benchmark.mean(),
                        "rmse_minus_mkt_bp": (rmse - np.sqrt(benchmark.mean())) * 10000,
                        "delta_ci_low_bp": lo * 10000, "delta_ci_high_bp": hi * 10000,
                    })
    return pd.DataFrame(outputs), pairs
