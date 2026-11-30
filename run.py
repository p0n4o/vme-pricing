"""Reproduce the tables and figures from the local data snapshots."""

import argparse
from importlib.metadata import version
import json
from pathlib import Path
from platform import python_version

import numpy as np

from vme.data import PUBLICATION_SPLIT, load_panel
from vme.models import baseline, mean_inference
from vme.reporting import write_figures, write_summary
from vme.transfer import forecast_metrics, walk_forward

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--output", type=Path, default=ROOT / "results")
    parser.add_argument("--bootstrap", type=int, default=1999, help="replications per confidence interval")
    parser.add_argument("--seed", type=int, default=51937)
    options = parser.parse_args()
    if options.bootstrap < 99 or options.seed < 0:
        parser.error("Use at least 99 bootstrap replications and a nonnegative seed.")

    panel, coverage, files = load_panel(options.data_dir)
    samples = {"Full": panel, "Post-publication": panel.loc[PUBLICATION_SPLIT:]}
    print(f"Balanced panel: {panel.index[0]} to {panel.index[-1]} ({len(panel)} months).", flush=True)
    results = baseline(panel, samples, options.bootstrap, options.seed)
    factors = panel[["MKT", "VAL", "MOM"]]
    factor_stats = factors.describe().T[["mean", "std", "min", "max"]]
    factor_stats["hac_p_mean"] = mean_inference(factors.to_numpy())["hac_p"]
    factor_stats["annualized_sharpe"] = np.sqrt(12) * factor_stats["mean"] / factor_stats["std"]
    results.update({
        "coverage": coverage, "factor_summary": factor_stats.reset_index(names="factor"),
        "factor_correlations": factors.corr().reset_index(names="factor"),
    })
    print("Estimated OLS and Fama–MacBeth specifications. Running held-out forecasts.", flush=True)
    forecasts, source_prices, folds = walk_forward(panel)
    metrics, spreads = forecast_metrics(forecasts, options.bootstrap, options.seed)
    results.update({
        "transfer_metrics": metrics, "transfer_forecasts": forecasts, "transfer_spreads": spreads,
        "transfer_source_prices": source_prices, "transfer_folds": folds,
    })
    destination = options.output
    destination.mkdir(parents=True, exist_ok=True)
    for name, frame in results.items():
        frame.to_csv(destination / f"{name}.csv", index=False, float_format="%.10g")
    metadata = {
        "source_files": files, "bootstrap_replications": options.bootstrap, "seed": options.seed,
        "common_first_month": str(panel.index[0]), "common_last_month": str(panel.index[-1]),
        "common_months": len(panel), "forecast_first_month": str(PUBLICATION_SPLIT),
        "python": python_version(),
        "packages": {name: version(name) for name in ("numpy", "pandas", "scipy", "openpyxl", "statsmodels", "matplotlib")},
        "return_units": "decimal in estimates/forecast columns; basis points in fields ending in _bp",
    }
    (destination / "run.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    write_figures(results, destination)
    write_summary(results, metadata, destination)
    print(f"Saved tables, figures and summary to {destination.resolve()}.")


if __name__ == "__main__":
    main()
