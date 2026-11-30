# Value and Momentum Everywhere

48 AQR test portfolios, 1990-07–2025-01. Walk-forward evaluation starts in 2013-07.

Adding AQR VAL and MOM moves the full-sample cross-sectional R² from 26.8% to 40.0%. For held-out high-minus-low spreads, adding foreign VAL and MOM changes monthly RMSE by +5.5 bp (95% paired CI [2.6, 9.2]).

## Two-pass asset pricing tests

The first pass uses OLS with an intercept. The second pass uses the betas from the same specification in each monthly cross-section. Full and post-publication samples each have their own beta estimates.

| Specification | Mean time-series adj. R² | RMS alpha, bp | Cross-sectional R² | Cross-sectional RMSE, bp | Post-publication CS RMSE, bp | Classical GRS p |
|---|---:|---:|---:|---:|---:|---:|
| MKT | 45.6% | 24.2 | 26.8% | 23.4 | 24.3 | 8.95e-09 |
| VAL | 2.6% | 46.3 | 0.8% | 27.3 | 42.1 | 1.27e-09 |
| MOM | 5.2% | 56.4 | 0.1% | 27.4 | 40.0 | 5.03e-09 |
| MKT + VAL | 48.2% | 26.9 | 30.3% | 22.9 | 20.4 | 6.96e-09 |
| MKT + MOM | 48.3% | 23.0 | 35.9% | 21.9 | 21.0 | 1e-07 |
| MKT + VAL + MOM | 49.6% | 22.6 | 40.0% | 21.2 | 20.2 | 2.12e-05 |

The classical GRS test uses a linearly independent basis of 47 portfolios in the full sample and 45 after publication. It assumes IID normal residuals. The OLS and Fama–MacBeth estimates use all 48 portfolios.

| Sample, three-factor model | Term | Premium, bp/month | Newey–West p | 95% two-pass block bootstrap CI, bp |
|---|---|---:|---:|---:|
| Full | constant | 7.3 | 0.292 | [-8.2, 24.1] |
| Full | MKT | 44.0 | 0.0839 | [-12.1, 93.7] |
| Full | VAL | 0.7 | 0.96 | [-22.0, 26.3] |
| Full | MOM | 21.5 | 0.0644 | [0.4, 44.9] |
| Post-publication | constant | -18.3 | 0.0165 | [-36.3, 3.3] |
| Post-publication | MKT | 103.9 | 0.000369 | [46.2, 156.4] |
| Post-publication | VAL | -13.0 | 0.479 | [-46.3, 20.1] |
| Post-publication | MOM | 4.8 | 0.751 | [-22.5, 35.0] |

Three-factor first-pass results on the full sample.

- **alpha** has 16/48 individual p-values below 0.05 and 5/48 after Holm correction.
- **MKT** has 42/48 individual p-values below 0.05 and 42/48 after Holm correction.
- **VAL** has 21/48 individual p-values below 0.05 and 15/48 after Holm correction.
- **MOM** has 18/48 individual p-values below 0.05 and 13/48 after Holm correction.
- Own-style beta rises at both tercile steps in 16/16 market–style sorts. The high-minus-low beta is positive and significant after Holm correction in 15/16.

![Pricing fits](baseline_pricing.png)

![Beta monotonicity](beta_monotonicity.png)

## Forecasts for held-out markets

The foreign-factor models use VAL and MOM from the opposite asset family and estimate risk premia on the remaining markets of the target family. Each target beta uses past returns from its own market. Both betas and forecast premia use information dated before the forecast month.

| Model, 120-month betas | Levels RMSE, bp | High-minus-low RMSE, bp | High-minus-low Δ vs. MKT, bp | 95% paired block CI, bp |
|---|---:|---:|---:|---:|
| MKT | 397.9 | 336.3 | +0.0 | — |
| Historical mean | 396.5 | 338.1 | +1.8 | [-0.01, 3.71] |
| MKT + global VAL + MOM | 402.8 | 345.7 | +9.4 | [4.83, 14.71] |
| MKT + foreign VAL | 403.5 | 342.2 | +5.9 | [2.77, 9.82] |
| MKT + foreign MOM | 400.0 | 338.0 | +1.7 | [0.44, 3.35] |
| MKT + foreign VAL + MOM | 403.3 | 341.8 | +5.5 | [2.60, 9.15] |

![Forecast error differences](forecast_transfer.png)

| Foreign VAL + MOM | Scope | High-minus-low Δ vs. MKT, bp | 95% paired block CI, bp |
|---|---|---:|---:|
| 120m expanding | All | +5.5 | [2.6, 9.2] |
| 120m expanding | Equity | +0.4 | [-0.7, 1.4] |
| 120m expanding | Non-equity | +14.4 | [7.0, 23.8] |
| 120m frozen premia | All | +7.2 | [3.5, 11.9] |
| 120m frozen premia | Equity | +0.5 | [-0.2, 1.3] |
| 120m frozen premia | Non-equity | +18.9 | [9.0, 30.9] |
| 60m expanding | All | +1.5 | [-0.7, 3.8] |
| 60m expanding | Equity | +0.4 | [-2.0, 3.0] |
| 60m expanding | Non-equity | +3.4 | [-0.1, 7.6] |

All bootstrap intervals use 1,999 replications and 12-month circular blocks. The static estimates re-fit both passes in each draw. Forecast intervals resample paired monthly losses with the fitted forecasting rules taken as given. A negative RMSE difference favors the named model.

The forecast exercise is pseudo-out-of-sample because the input files contain revised historical series. The global factor comparator can contain securities from the target market. The MKT benchmark remains the same across models and can contain securities from the equity target markets.
