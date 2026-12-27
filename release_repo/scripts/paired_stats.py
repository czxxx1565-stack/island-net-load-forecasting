"""Daily paired evaluation of Fusion model against the forecast baselines.

Each hypothesis compares one baseline at one lead. Original and added
baselines are corrected separately and together. Bootstrap intervals concern
the mean daily RMSE difference. Wilcoxon tests use paired signed ranks.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

if __package__:
    from .evaluation_data import FUSION, LEADS, test_forecasts, check_support
else:
    from evaluation_data import FUSION, LEADS, test_forecasts, check_support

# Freeze the original alphabetical draw order, with the extra comparisons
# appended. Rolling residual is a component, outside both baseline families.
ORIGINAL = ("DLinear", "Direct XGB", "PatchTST", "Persistence", "Previous day",
            "Previous week", "TimesNet", "iTransformer")
ADDED = ("Equal blend", "Seasonal ETS")


def holm(values):
    """Step-down familywise adjustment, returned in original hypothesis order."""
    p = np.asarray(values, dtype=float)
    if not (np.isfinite(p) & (p >= 0) & (p <= 1)).all():
        raise ValueError("Invalid unadjusted probability")
    order = np.argsort(p, kind="stable")
    adjusted = np.empty(len(p))
    adjusted[order] = np.minimum(1.0, np.maximum.accumulate(p[order] * np.arange(len(p), 0, -1)))
    return adjusted


def complete_days(data, methods):
    """Keep a common sample of complete target days over every method and lead."""
    horizons = check_support(data, methods)
    panel = data.loc[data.method.isin([FUSION, *methods])].copy()
    panel["day"] = panel.target_time.dt.strftime("%Y-%m-%d")
    records = []
    for (method, horizon, day), part in panel.groupby(["method", "horizon", "day"]):
        if len(part) == 96:
            rmse = float(np.sqrt(np.mean((part.y_true - part.prediction) ** 2)))
            records.append(dict(method=method, horizon=horizon, day=day, n=96, RMSE=rmse))
    if not records:
        raise ValueError("No complete target days available")
    daily = pd.DataFrame(records)
    counts = daily.groupby("day").size()
    days = sorted(counts[counts == (len(methods) + 1) * len(horizons)].index)
    selected = daily.loc[daily.day.isin(days)].reset_index(drop=True)
    return selected, days, horizons


def bootstrap_ci(delta, rng, replicates, block_days):
    """Sample circular blocks over the sorted retained days and trim to n days."""
    n = len(delta)
    starts = rng.integers(0, n, size=(replicates, (n + block_days - 1) // block_days))
    indices = ((starts[:, :, None] + np.arange(block_days)) % n).reshape(replicates, -1)
    return np.quantile(delta[indices[:, :n]].mean(axis=1), [.025, .975])


def evaluate_pairs(frame, month="2022-07", replicates=10000, block_days=3, seed=3407):
    """Return paired statistics and daily scores, using all supplied paper baselines.

    For a reduced demonstration only the methods and leads present are tested.
    Family sizes are included in the output to distinguish these runs.
    """
    if replicates <= 0 or block_days <= 0:
        raise ValueError("replicates and block_days must be positive integers")
    data = test_forecasts(frame)
    data = data.loc[data.period == pd.Period(month, freq="M")]
    available = set(data.method.unique())
    methods = [name for name in ORIGINAL + ADDED if name in available]
    if not methods:
        raise ValueError("No eligible comparison models found")
    daily, days, horizons = complete_days(data, methods)
    if len(days) < max(2, block_days):
        raise ValueError("Too few common complete target days for the requested block length")
    scores = daily.pivot(index="day", columns=["method", "horizon"], values="RMSE").loc[days]
    rng = np.random.default_rng(seed)
    rows = []
    for method in methods:
        for h in horizons:
            delta = (scores[method, h] - scores[FUSION, h]).to_numpy()
            low, high = bootstrap_ci(delta, rng, replicates, block_days)
            if not np.any(delta):
                # Identical predictions have no nonzero signed ranks.
                statistic, p = 0.0, 1.0
            else:
                test = wilcoxon(delta, alternative="two-sided", zero_method="wilcox", method="auto")
                statistic, p = float(test.statistic), float(test.pvalue)
            rows.append(dict(method=method, horizon=int(h), lead=LEADS[h],
                             mean_daily_gain_kW=float(delta.mean()),
                             CI95_low_kW=float(low), CI95_high_kW=float(high),
                             W=statistic, p_raw=p, complete_days=len(days), points_per_day=96,
                             family="original" if method in ORIGINAL else "added",
                             replicates=replicates, block_days=block_days, seed=seed))
    pairs = pd.DataFrame(rows)
    groups = pairs.groupby("family")["p_raw"]
    pairs["family_size"] = groups.transform("size")
    pairs["holm_set"] = groups.transform(holm)
    pairs["extended_size"] = len(pairs)
    pairs["holm_all"] = holm(pairs.p_raw)
    return pairs, daily


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--input", type=Path, default=Path("results/predictions.csv"))
    cli.add_argument("--output", type=Path, default=Path("results"))
    cli.add_argument("--month", default="2022-07")
    cli.add_argument("--replicates", type=int, default=10000)
    cli.add_argument("--block-days", type=int, default=3)
    cli.add_argument("--seed", type=int, default=3407)
    cli.add_argument("--require-full", action="store_true",
                     help="Require all ten baselines at all five study leads")
    args = cli.parse_args()
    pairs, daily = evaluate_pairs(args.input, args.month, args.replicates, args.block_days, args.seed)
    if args.require_full and len(pairs) != 50:
        cli.error("Full Table A1 requires all ten baselines at all five leads")
    args.output.mkdir(parents=True, exist_ok=True)
    daily.to_csv(args.output / "daily_rmse.csv", index=False)
    pairs.to_csv(args.output / "paired_stats.csv", index=False)
    for family, subset in pairs.groupby("family", sort=False):
        print(f"{family} Holm p < 0.05: {(subset.holm_set < .05).sum()}/{len(subset)}")
    print(f"Combined Holm p < 0.05: {(pairs.holm_all < .05).sum()}/{len(pairs)}")
    print(f"Complete target days: {daily.day.nunique()}")


if __name__ == "__main__":
    main()
