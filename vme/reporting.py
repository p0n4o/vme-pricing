"""Generate the research figures and a short, numerical results summary."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np

from .data import MARKETS, STYLES
from .models import FULL_MODEL
from .transfer import FOREIGN, FOREIGN_MOM, FOREIGN_VAL, GLOBAL, HISTORICAL, PRIMARY

INK = "#142b3e"
MUTED = "#536676"
TEAL = "#086c64"
BLUE = "#315a92"
ORANGE = "#a64e20"
GREY = "#71808b"
PAPER = "#f8faf9"


def style_axes(ax):
    ax.set_facecolor(PAPER)
    ax.set_axisbelow(True)
    ax.grid(color="#dce5e8", linewidth=0.8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#bdc9ce")
    ax.tick_params(length=0, pad=7, labelcolor=MUTED)


def pricing_plot(results, output):
    fitted = results["cross_section_fitted"].query("sample == 'Full'")
    comparison = results["model_comparison"].query("sample == 'Full'").set_index("model")
    figure, axes = plt.subplots(1, 2, figsize=(11, 5), layout="constrained", sharex=True, sharey=True)
    all_returns = fitted[["mean_return", "fitted_mean_return"]].to_numpy()
    margin = np.ptp(all_returns) * 0.09
    limit = (all_returns.min() - margin, all_returns.max() + margin)
    for ax, model in zip(axes, ("MKT", FULL_MODEL)):
        style_axes(ax)
        values = fitted.loc[fitted["model"].eq(model)]
        ax.plot(limit, limit, color=GREY, linestyle="--", linewidth=1, label="45° line")
        for market, color in zip(MARKETS, (TEAL, BLUE, "#775687", "#286d91", "#5a6e1c", ORANGE, "#8a6272", "#927124")):
            subset = values.loc[values["portfolio"].str.endswith("_" + market)]
            ax.scatter(subset["mean_return"], subset["fitted_mean_return"], label=market,
                       color=color, s=33, alpha=0.9, edgecolor="white", linewidth=0.5, zorder=3)
        summary = comparison.loc[model]
        ax.set(title=f"{model}   ·   CS R² {summary.cs_r2:.0%}   ·   RMSE {summary.cs_rmse_bp:.1f} bp",
               xlabel="Realized mean excess return per month", xlim=limit, ylim=limit)
        ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=1))
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=1))
    axes[0].set_ylabel("Fama–MacBeth fitted mean per month")
    handles, labels = axes[1].get_legend_handles_labels()
    figure.legend(handles[1:], labels[1:], loc="outside lower center", ncols=8, frameon=False)
    figure.suptitle("Pricing the 48 AQR portfolios", x=0.02, ha="left", size=17, weight="bold", color=INK)
    figure.savefig(output / "baseline_pricing.png", dpi=180, facecolor="white")
    plt.close(figure)


def beta_plot(results, output):
    data = results["beta_monotonicity"].query("sample == 'Full'")
    figure, axes = plt.subplots(1, 2, figsize=(10.5, 4.8), layout="constrained", sharey=True)
    for ax, factor, hue in zip(axes, STYLES, (BLUE, TEAL)):
        style_axes(ax)
        block = data.loc[data["sort"].eq(factor)].set_index("market").loc[list(MARKETS)]
        coords = np.arange(len(block))
        ax.axvline(0, color=GREY, linewidth=1)
        ax.hlines(coords, block["beta_low"], block["beta_high"], color=hue, alpha=0.55, linewidth=1.6)
        for suffix, label, marker, color in (
            ("low", "Low", "o", "white"), ("mid", "Middle", "D", hue), ("high", "High", "o", hue),
        ):
            ax.scatter(block[f"beta_{suffix}"], coords, marker=marker, color=color,
                       edgecolor=hue, zorder=3, label=label, s=32)
        ax.set(yticks=coords, yticklabels=block.index, xlabel=f"{factor} beta", title=f"{factor}-sorted portfolios")
    axes[0].invert_yaxis()
    handles, labels = axes[1].get_legend_handles_labels()
    figure.legend(handles, labels, loc="outside lower center", ncols=3, frameon=False)
    figure.suptitle("Do factor betas rise across the sorts?", x=0.02, ha="left", size=17, weight="bold", color=INK)
    figure.savefig(output / "beta_monotonicity.png", dpi=180, facecolor="white")
    plt.close(figure)


def forecast_plot(results, output):
    data = results["transfer_metrics"].query("variant == @PRIMARY")
    figure, axes = plt.subplots(1, 2, figsize=(12, 5.3), layout="constrained", sharex=True)
    methods = (HISTORICAL, GLOBAL, FOREIGN_VAL, FOREIGN_MOM, FOREIGN)
    labels = ("Historical mean", "Global VAL + MOM", "Foreign VAL", "Foreign MOM", "Foreign VAL + MOM")
    for ax, endpoint in zip(axes, ("Levels", "High minus low")):
        style_axes(ax)
        ax.axvline(0, color=INK, linestyle="--", linewidth=1.2)
        selected = data.loc[data["scope"].eq("All") & data["endpoint"].eq(endpoint)].set_index("model").loc[list(methods)]
        coords = np.arange(len(selected))
        for y, (_, row), color in zip(coords, selected.iterrows(), (GREY, ORANGE, BLUE, BLUE, TEAL)):
            ax.hlines(y, row.delta_ci_low_bp, row.delta_ci_high_bp, color=color, linewidth=2)
            ax.scatter(row.rmse_minus_mkt_bp, y, color=color, s=45, zorder=3)
        ax.set(yticks=coords, yticklabels=labels, title=endpoint, xlabel="RMSE difference vs. MKT, bp/month")
        ax.invert_yaxis()
    figure.suptitle("Forecasting markets held out of the risk-premium fit",
                    x=0.02, ha="left", size=17, weight="bold", color=INK)
    figure.savefig(output / "forecast_transfer.png", dpi=180, facecolor="white")
    plt.close(figure)


def write_figures(results, output: Path):
    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.titlecolor": INK,
                         "axes.labelcolor": INK, "text.color": INK})
    pricing_plot(results, output)
    beta_plot(results, output)
    forecast_plot(results, output)


def write_summary(results, metadata, output):
    full = results["model_comparison"].query("sample == 'Full'").set_index("model")
    periods = results["model_comparison"].query("sample == 'Post-publication'").set_index("model")
    premia = results["fmb_premia"]
    coefficients = results["time_series_estimates"].query("sample == 'Full' and model == @FULL_MODEL")
    monotonic = results["beta_monotonicity"].query("sample == 'Full'")
    metrics = results["transfer_metrics"].query("scope == 'All'")
    primary = metrics.query("variant == @PRIMARY")
    pivot = primary.set_index(["model", "endpoint"])
    foreign_spread = pivot.loc[(FOREIGN, "High minus low")]
    n = full.loc["MKT", "portfolios"]
    start, end = metadata["common_first_month"], metadata["common_last_month"]
    split = metadata["forecast_first_month"]
    reps = metadata["bootstrap_replications"]
    lines = [
        "# Value and Momentum Everywhere",
        "",
        f"{n:.0f} AQR test portfolios, {start}–{end}. Walk-forward evaluation starts in {split}.",
        "",
        f"Adding AQR VAL and MOM moves the full-sample cross-sectional R² from {full.loc['MKT', 'cs_r2']:.1%} "
        f"to {full.loc[FULL_MODEL, 'cs_r2']:.1%}. For held-out high-minus-low spreads, adding foreign VAL and MOM "
        f"changes monthly RMSE by {foreign_spread.rmse_minus_mkt_bp:+.1f} bp "
        f"(95% paired CI [{foreign_spread.delta_ci_low_bp:.1f}, {foreign_spread.delta_ci_high_bp:.1f}]).",
        "",
        "## Two-pass asset pricing tests",
        "",
        "The first pass uses OLS with an intercept. The second pass uses the betas from the same specification "
        "in each monthly cross-section. Full and post-publication samples each have their own beta estimates.",
        "",
        "| Specification | Mean time-series adj. R² | RMS alpha, bp | Cross-sectional R² | Cross-sectional RMSE, bp | Post-publication CS RMSE, bp | Classical GRS p |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for model, row in full.iterrows():
        lines.append(f"| {model} | {row.mean_ts_adj_r2:.1%} | {row.rms_alpha_bp:.1f} | "
                     f"{row.cs_r2:.1%} | {row.cs_rmse_bp:.1f} | {periods.loc[model, 'cs_rmse_bp']:.1f} | {row.grs_p_iid:.3g} |")
    lines += [
        "",
        f"The classical GRS test uses a linearly independent basis of {full.loc['MKT', 'grs_n']:.0f} portfolios "
        f"in the full sample and {periods.loc['MKT', 'grs_n']:.0f} after publication. It assumes "
        "IID normal residuals. The OLS and Fama–MacBeth estimates use all 48 portfolios.",
        "",
        "| Sample, three-factor model | Term | Premium, bp/month | Newey–West p | 95% two-pass block bootstrap CI, bp |",
        "|---|---|---:|---:|---:|",
    ]
    for row in premia.loc[premia["model"].eq(FULL_MODEL)].itertuples():
        lines.append(f"| {row.sample} | {row.term} | {row.estimate * 10000:.1f} | {row.hac_p:.3g} | "
                     f"[{row.bootstrap_ci_low * 10000:.1f}, {row.bootstrap_ci_high * 10000:.1f}] |")
    lines += ["", "Three-factor first-pass results on the full sample.", ""]
    for term, group in coefficients.groupby("term", sort=False):
        lines.append(f"- **{term}** has {(group.hac_p < 0.05).sum()}/{len(group)} individual "
                     f"p-values below 0.05 and {(group.holm_p < 0.05).sum()}/{len(group)} after Holm correction.")
    lines += [
        f"- Own-style beta rises at both tercile steps in {monotonic['increasing'].sum()}/{len(monotonic)} "
        f"market–style sorts. The high-minus-low beta is positive and significant after Holm correction in "
        f"{((monotonic['holm_p_spread_beta'] < 0.05) & (monotonic['beta_high_minus_low'] > 0)).sum()}/{len(monotonic)}.",
        "",
        "![Pricing fits](baseline_pricing.png)",
        "",
        "![Beta monotonicity](beta_monotonicity.png)",
        "",
        "## Forecasts for held-out markets",
        "",
        "The foreign-factor models use VAL and MOM from the opposite asset family and estimate risk premia "
        "on the remaining markets of the target family. Each target beta uses past returns from its own market. "
        "Both betas and forecast premia use information dated before the forecast month.",
        "",
        "| Model, 120-month betas | Levels RMSE, bp | High-minus-low RMSE, bp | High-minus-low Δ vs. MKT, bp | 95% paired block CI, bp |",
        "|---|---:|---:|---:|---:|",
    ]
    for model in ("MKT", HISTORICAL, GLOBAL, FOREIGN_VAL, FOREIGN_MOM, FOREIGN):
        level = pivot.loc[(model, "Levels")]
        spread = pivot.loc[(model, "High minus low")]
        interval = "—" if model == "MKT" else f"[{spread.delta_ci_low_bp:.2f}, {spread.delta_ci_high_bp:.2f}]"
        lines.append(f"| {model} | {level.rmse_bp:.1f} | {spread.rmse_bp:.1f} | "
                     f"{spread.rmse_minus_mkt_bp:+.1f} | {interval} |")
    lines += [
        "",
        "![Forecast error differences](forecast_transfer.png)",
        "",
        "| Foreign VAL + MOM | Scope | High-minus-low Δ vs. MKT, bp | 95% paired block CI, bp |",
        "|---|---|---:|---:|",
    ]
    foreign = results["transfer_metrics"].query(
        "model == @FOREIGN and endpoint == 'High minus low' and scope in ['All', 'Equity', 'Non-equity']",
    )
    for row in foreign.itertuples():
        lines.append(f"| {row.variant} | {row.scope} | {row.rmse_minus_mkt_bp:+.1f} | "
                     f"[{row.delta_ci_low_bp:.1f}, {row.delta_ci_high_bp:.1f}] |")
    lines += [
        "",
        f"All bootstrap intervals use {reps:,} replications and 12-month circular blocks. "
        "The static estimates re-fit both passes in each draw. Forecast intervals resample paired monthly losses "
        "with the fitted forecasting rules taken as given. A negative RMSE difference favors the named model.",
        "",
        "The forecast exercise is pseudo-out-of-sample because the input files contain revised historical series. "
        "The global factor comparator can contain securities from the target market. The MKT benchmark remains "
        "the same across models and can contain securities from the equity target markets.",
        "",
    ]
    (output / "summary.md").write_text("\n".join(lines), encoding="utf-8")
