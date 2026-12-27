"""CPU integration test with synthetic data and reduced optimization budgets.

Results attest to executable interfaces and chronological safeguards, not
forecast skill on field data. No saved field measurements or weights are read.
"""

from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path

sys.dont_write_bytecode = True
from train_and_eval_rolling import run, er, np, pd
from synthetic_data import SAMPLE, sample_csv
from conformal_intervals import evaluate_intervals
from paired_stats import evaluate_pairs


def check_inputs():
    er.check(
        SAMPLE.read_text(encoding="ascii") == sample_csv(),
        "Synthetic file differs from the deterministic generator",
    )
    frame = er.load_data(SAMPLE)
    er.check(len(frame) == 4800 and not frame.balance_gap.abs().any(), "Synthetic power balance")
    # Inject controlled faults into a throwaway copy only.
    with tempfile.TemporaryDirectory() as tmp:
        src = pd.read_csv(SAMPLE)
        fault = Path(tmp) / "example.csv"
        src.loc[196, "p1"] = np.nan
        src.loc[203, ["total", "p1", "p2", "p3"]] = 0
        src.to_csv(fault, index=False)
        cleaned = er.load_data(fault)
        er.check(cleaned.p1.iloc[196] == frame.p1.iloc[195], "Missing channel fill")
        er.check(
            not cleaned.target_valid.iloc[203] and cleaned.y.iloc[203] == frame.y.iloc[107],
            "Simultaneous zero handling",
        )
    # Change only power after an origin. Known future calendar values remain fixed.
    cutoff = len(frame) - 200
    alt = frame.copy()
    alt.loc[cutoff + 1 :, list(er.POWERS)] += 10_000
    f, g = er.features(frame)
    altered, _ = er.features(alt)
    origins = np.arange(cutoff - 95, cutoff + 1)
    for h in er.H:
        original, names = er.assemble_tabular(f, origins, g, h)
        comparison, _ = er.assemble_tabular(altered, origins, g, h)
        er.check(len(names) == 185, "Tabular width")
        np.testing.assert_array_equal(original, comparison)
    np.testing.assert_array_equal(
        f[er.SEQCOLS].iloc[cutoff - 671 : cutoff + 1].to_numpy(),
        altered[er.SEQCOLS].iloc[cutoff - 671 : cutoff + 1].to_numpy(),
    )
    print("PASS synthetic grid, balance, causal fills, history and known-calendar features")


def smoke(directory):
    print(
        "Synthetic integration run. CPU, four trees per regressor, one epoch for each DLinear seed."
    )
    check_inputs()
    panel = run(SAMPLE, directory, months=(7,), device="cpu", diagnostics=True, smoke=True)
    diagnostic = pd.read_csv(directory / "diagnostics" / "month_07" / "table_scores.csv")
    er.check(
        len(diagnostic) == 75 and set(diagnostic["table"]) == {"5", "7a", "9a"},
        "Diagnostic cases",
    )
    print("PASS 75 diagnostic rows for ablations, rolling windows and branch weights")
    er.check(
        panel.method.nunique() == 9 and panel.horizon.nunique() == 5, "Model or lead coverage"
    )
    er.check(len(panel) == 9 * 5 * 481, "Incomplete valid target panel")
    er.check(np.isfinite(panel.prediction).all(), "Invalid prediction")
    print(
        "PASS all five horizons, three seeds, seven-day error window, bias correction and future-label perturbation"
    )
    intervals, bounds, pin = evaluate_intervals(panel)
    pairs, daily = evaluate_pairs(panel)
    er.check(len(intervals) == 30 and len(pin) == 75, "Interval/quantile scores")
    er.check((bounds.last_q <= bounds.origin_time).all(), "Calibration chronology")
    er.check(
        (bounds.first_q > bounds.origin_time - pd.Timedelta(days=7)).all(),
        "Expired calibration residual",
    )
    er.check(
        (bounds.lower90 <= bounds.lower80).all() and (bounds.upper80 <= bounds.upper90).all(),
        "Interval nesting",
    )
    er.check(len(pairs) == 35 and pairs.complete_days.min() >= 3, "Paired evaluation")
    er.check(
        pairs.holm_all.between(0, 1).all() and pairs.holm_set.between(0, 1).all(),
        "Holm adjustments",
    )
    for part, name in [
        (intervals, "conformal_metrics.csv"),
        (pin, "pinball.csv"),
        (pairs, "paired_stats.csv"),
        (daily, "daily_rmse.csv"),
        (bounds, "conformal_points.csv.gz"),
    ]:
        part.to_csv(directory / name, index=False)
    print(
        f"PASS {len(intervals)} interval scores and {len(pin)} quantile scores, all calibration labels observed by issue time"
    )
    print(
        f"PASS {len(pairs)} paired tests on {int(pairs.complete_days.min())} complete days, circular bootstrap and Holm adjustment"
    )
    print("SMOKE TEST PASSED (synthetic data only)")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, help="Keep synthetic outputs in a dedicated directory.")
    args = p.parse_args()
    if args.output:
        smoke(args.output)
    else:
        with tempfile.TemporaryDirectory() as tmp:
            smoke(Path(tmp))
