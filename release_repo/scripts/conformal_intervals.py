"""Empirical rolling split conformal evaluation at 80% and 90%.

Use one long table of valid held-out test forecasts from successive runs. The
preceding month's out-of-sample scores can initialize the main calibration.
The current-only sensitivity run removes even those earlier test residuals.
No validation or fitting residuals are used.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

if __package__:
    from .evaluation_data import FUSION, LEADS, test_forecasts, check_support
else:
    from evaluation_data import FUSION, LEADS, test_forecasts, check_support

METHODS = (FUSION, "DLinear", "Direct XGB")
QUANTILES = ((0.05, "lower90"), (0.10, "lower80"), (0.50, "prediction"),
             (0.90, "upper80"), (0.95, "upper90"))


def rolling_bounds(test, warm, minimum):
    """Return causal limits and an audit trail for one model at one horizon."""
    all_rows = pd.concat([warm, test], ignore_index=True)
    q = all_rows.target_time.to_numpy(dtype="datetime64[ns]")
    tau = test.origin_time.to_numpy(dtype="datetime64[ns]")
    if not (q[1:] > q[:-1]).all():
        raise ValueError("Calibration targets must be unique and strictly increasing")
    start = tau - np.timedelta64(7, "D")
    left = np.searchsorted(q, start, side="right")
    right = np.searchsorted(q, tau, side="right")
    use = (right - left) >= minimum
    if not use.any():
        raise ValueError("Insufficient matured test errors to construct intervals")
    lo, hi = left[use], right[use]
    n = hi - lo
    if not ((q[lo] > start[use]) & (q[hi - 1] <= tau[use]) & (n <= 7 * 96)).all():
        raise ValueError("Invalid causal calibration bounds")
    # ceil((n + 1) * c), expressed with integers to avoid rounding artifacts.
    ranks = ((n[:, None] + 1) * np.array([8, 9]) + 9) // 10
    if (ranks > n[:, None]).any():
        raise ValueError("Too few errors for the 90% finite-sample order statistic")
    scores = np.abs(all_rows.prediction.to_numpy() - all_rows.y_true.to_numpy())
    radii = np.empty((len(n), 2))
    for i, (a, b) in enumerate(zip(lo, hi)):
        order = ranks[i] - 1
        # Only the scores with target q in (tau - 7 days, tau] are eligible.
        radii[i] = np.partition(scores[a:b], order)[order]
    if not (radii[:, 0] <= radii[:, 1]).all():
        raise ValueError("Prediction intervals are not nested")
    prev = np.minimum(hi, len(warm)) - np.minimum(lo, len(warm))
    result = test.loc[use].drop(columns="period").reset_index(drop=True)
    result["calibration"] = "previous_backtest" if len(warm) else "current_only"
    result["calibration_n"] = n
    result["previous_n"] = prev
    result["current_n"] = n - prev
    result["first_q"], result["last_q"] = q[lo], q[hi - 1]
    for j, level in enumerate((80, 90)):
        result[f"rank{level}"] = ranks[:, j]
        result[f"lower{level}"] = result.prediction - radii[:, j]
        result[f"upper{level}"] = result.prediction + radii[:, j]
    return result


def score(points, available):
    """Normalize the width only at scoring time on the evaluated target support."""
    y = points.y_true.to_numpy(float)
    span = float(np.ptp(y))
    if span <= 0:
        raise ValueError("PINAW is undefined for constant observed targets")
    h = int(points.horizon.iat[0])
    info = dict(calibration=points.calibration.iat[0], method=points.method.iat[0],
                horizon=h, lead=LEADS[h], n=len(points), omitted_initial=available - len(points),
                first_origin=points.origin_time.iat[0], last_origin=points.origin_time.iat[-1],
                min_calibration_n=int(points.calibration_n.min()),
                max_calibration_n=int(points.calibration_n.max()),
                origins_using_previous=int((points.previous_n > 0).sum()),
                target_range_kW=span)
    # The symmetric endpoints and point forecast are quantile proxies. Only
    # the two central intervals are calibrated, not individual tail quantiles.
    pinball = []
    for u, col in QUANTILES:
        e = y - points[col].to_numpy(float)
        loss = np.mean(np.maximum(u * e, (u - 1) * e))
        pinball.append(dict(**info, quantile=u, forecast_column=col, pinball_kW=float(loss)))
    metrics = []
    for level in (80, 90):
        a, b = (points[f"{side}{level}"].to_numpy(float) for side in ("lower", "upper"))
        width = b - a
        coverage = (a <= y) & (y <= b)
        penalty = 2.0 / ((100 - level) / 100)
        winkler = width + penalty * (np.maximum(a - y, 0) + np.maximum(y - b, 0))
        metrics.append(dict(**info, nominal_pct=level, covered_n=int(coverage.sum()),
                            PICP=coverage.mean(), PICP_pct=100 * coverage.mean(),
                            PINAW=width.mean() / span, PINAW_pct=100 * width.mean() / span,
                            mean_width_kW=width.mean(), Winkler_kW=winkler.mean(),
                            mean_pinball_5q_kW=np.mean([p["pinball_kW"] for p in pinball])))
    return metrics, pinball


def evaluate_intervals(frame, month="2022-07", min_calibration=24):
    """Return metric, point and pinball DataFrames. Accept a DataFrame or CSV path."""
    if not isinstance(min_calibration, int) or not 9 <= min_calibration <= 672:
        raise ValueError("Minimum calibration size must be between 9 and 672")
    data = test_forecasts(frame)
    period = pd.Period(month, freq="M")
    current = data.loc[data.period == period]
    previous = data.loc[(data.period == period - 1) & data.method.isin(METHODS)]
    horizons = check_support(current, METHODS)
    if len(previous) and check_support(previous, METHODS) != horizons:
        raise ValueError("Previous and current tests require matching horizons")
    metrics, points, pins = [], [], []
    for warm_start in ([True, False] if len(previous) else [False]):
        for h in horizons:
            for method in METHODS:
                test = current.loc[(current.horizon == h) & (current.method == method)]
                if warm_start:
                    warm = previous.loc[(previous.horizon == h) & (previous.method == method)]
                else:
                    warm = previous.iloc[:0]
                bounds = rolling_bounds(test, warm, min_calibration)
                rows, losses = score(bounds, len(test))
                points.append(bounds)
                metrics.extend(rows)
                pins.extend(losses)
    return pd.DataFrame(metrics), pd.concat(points, ignore_index=True), pd.DataFrame(pins)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--input", type=Path, default=Path("results/predictions.csv"))
    cli.add_argument("--output", type=Path, default=Path("results"))
    cli.add_argument("--month", default="2022-07", help="Target month as YYYY-MM")
    cli.add_argument("--min-calibration", type=int, default=24)
    args = cli.parse_args()
    metrics, points, pins = evaluate_intervals(args.input, args.month, args.min_calibration)
    args.output.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(args.output / "conformal_metrics.csv", index=False)
    points.to_csv(args.output / "conformal_points.csv.gz", index=False)
    pins.to_csv(args.output / "pinball.csv", index=False)
    summary = metrics.groupby(["calibration", "method", "nominal_pct"], sort=False)[
        ["PICP_pct", "PINAW_pct", "Winkler_kW", "mean_pinball_5q_kW"]
    ].mean().reset_index()
    summary.to_csv(args.output / "conformal_summary.csv", index=False)
    print(summary.round(5).to_string(index=False))


if __name__ == "__main__":
    main()
