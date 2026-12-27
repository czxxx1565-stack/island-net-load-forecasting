"""Convert a local, unfilled power CSV to an audited 15-minute grid.

The original calendar flags and splits are specific to calendar year 2022.
The seven portable fields replace equipment IDs in the source workbook.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

STEP = pd.Timedelta(minutes=15)
H = (1, 4, 16, 32, 96)
SEEDS = (3407, 2024, 42)
POWERS = ("y", "total", "pv", "wind", "p1", "p2", "p3")
RAW = ("pv", "p1", "p2", "p3", "wind", "total")
CLOCK = ["tod_sin", "tod_cos", "dow_sin", "dow_cos", "month_sin", "month_cos"]
DAY = ["is_weekend", "is_holiday"]
SEQCOLS = [*POWERS, *CLOCK, *DAY, "telemetry_zero_flag"]


@dataclass
class Config:
    month: int
    train_end: str
    val_end: str
    test_end: str
    seq_len: int = 672
    xgb_estimators: int = 240
    xgb_depth: int = 5
    xgb_learning_rate: float = 0.035
    neural_epochs: int = 48
    neural_patience: int = 6
    neural_seeds: tuple = SEEDS
    device: str = "cpu"
    smoke: bool = False


def config(m, device="cpu", smoke=False):
    """Train through the month before validation. Test in month m."""
    start = pd.Timestamp(2022, m, 1)
    cfg = Config(
        m,
        str(start - pd.offsets.MonthBegin(1) - STEP),
        str(start - STEP),
        str(start + pd.offsets.MonthBegin(1) - STEP),
        device=device,
        smoke=smoke,
    )
    if smoke:
        cfg.xgb_estimators = 4
        cfg.neural_epochs = 1
    return cfg


def load_data(csv_path):
    """Read power in kW, always keeping wind signed and gap flags separate."""
    df = pd.read_csv(
        csv_path,
        usecols=lambda k: k in {"datetime", *RAW, "target_valid", "telemetry_zero_flag"},
        float_precision="round_trip",
    )
    if "target_valid" in df or "telemetry_zero_flag" in df:
        raise ValueError(
            "Supply the original, unfilled CSV. The audit export has already been preprocessed."
        )
    if {"datetime", *RAW} - set(df):
        raise ValueError("Expected datetime,pv,p1,p2,p3,wind,total fields.")
    df["datetime"] = pd.to_datetime(df.datetime, errors="raise")
    if df.datetime.dt.tz is not None or df.datetime.isna().any():
        raise ValueError("Use valid, timezone-naive local timestamps.")
    # A workbook alignment row precedes the study period. It cannot initialize history.
    df = (
        df.loc[df.datetime.between("2022-01-01", "2022-08-01")]
        .sort_values("datetime")
        .reset_index(drop=True)
    )
    if (
        df.empty
        or not df.datetime.diff().iloc[1:].eq(STEP).all()
        or not df.datetime.eq(df.datetime.dt.floor("15min")).all()
    ):
        raise ValueError(
            "Require a continuous, duplicate-free quarter-hour grid in Jan–July 2022."
        )
    for k in RAW:
        df[k] = pd.to_numeric(df[k], errors="raise").astype(float)
        if np.isinf(df[k]).any():
            raise ValueError("Infinite power reading in " + k)
        df["missing_" + k] = df[k].isna()
    # Missing channel cells are forward-filled in the primary protocol.
    # Only observed simultaneous zeros invalidate a primary target.
    ch = ["p1", "p2", "p3", "total"]
    anomalous = df[ch].eq(0).all(axis=1)
    df["target_valid"] = ~anomalous
    df["telemetry_zero_flag"] = anomalous.astype(float)
    df.loc[anomalous, ch] = df[ch].shift(96).loc[anomalous]
    df[list(RAW)] = df[list(RAW)].ffill()
    if df[list(RAW)].isna().any().any():
        raise ValueError(
            "Missing leading values have no causal fill. Supply a complete first row."
        )
    df["pv"] = df.pv.clip(lower=0)
    df["y"] = df.p1 + df.p2 + df.p3
    df["y_balance"] = df.total - df.pv - df.wind
    df["balance_gap"] = df.y - df.y_balance
    dt = df.datetime.dt
    minute = dt.hour * 60 + dt.minute
    for term, period, phase in [
        ("tod", 1440, minute),
        ("dow", 7, dt.dayofweek),
        ("month", 12, dt.month),
    ]:
        df[term + "_sin"] = np.sin(2 * np.pi * phase / period)
        df[term + "_cos"] = np.cos(2 * np.pi * phase / period)
    df["is_weekend"] = (dt.dayofweek >= 5).astype(float)
    # Model convention includes New Year's Day, even though its national
    # day off transferred to the previous year (see the calendar comparison).
    holiday = ["2022-01-01", "2022-02-28", "2022-03-01", "2022-04-15", "2022-05-02", "2022-05-23"]
    df["is_holiday"] = dt.normalize().isin(pd.to_datetime(holiday)).astype(float)
    df["month_progress"] = (dt.day - 1 + minute / 1440) / dt.days_in_month
    return df


def features(d):
    """Retain feature order for feature subsampling in the fitted trees."""
    lags = {"y": (0, 1, 2, 4, 8, 16, 32, 48, 96, 192, 672)}
    lags.update({k: (0, 1, 4, 16, 96, 192, 672) for k in ("total", "pv", "wind")})
    lags.update({k: (0, 1, 4, 16, 96, 192) for k in ("p1", "p2", "p3")})
    values = {f"{k}_lag{l}": d[k].shift(l) for k, steps in lags.items() for l in steps}
    for k in POWERS:
        for n in (4, 16, 96, 192):
            window = d[k].rolling(n, min_periods=n)
            for stat in ("mean", "std", "min", "max"):
                values[f"{k}_roll{n}_{stat}"] = getattr(window, stat)()
    for k, l in [("y", 1), ("y", 4), ("y", 96), ("pv", 1), ("wind", 1)]:
        values[f"{k}_ramp{l}"] = d[k] - d[k].shift(l)
    groups = {
        "history": [*values, "telemetry_zero_flag"],
        "calendar": [*CLOCK, "month_progress"],
        "daytype": DAY,
    }
    return pd.concat([d, pd.DataFrame(values)], axis=1), groups


def feature_columns(groups, stage):
    order = ["history", "calendar", "daytype"]
    return [col for key in order[: order.index(stage) + 1] for col in groups[key]]


def assemble_tabular(df, origins, groups, horizon, stage="daytype"):
    cols = feature_columns(groups, stage)
    # Pick the deterministic columns BEFORE reading target rows.
    ctx = {"history": [], "calendar": CLOCK, "daytype": CLOCK + DAY}[stage]
    current = df[cols].iloc[origins].to_numpy(np.float32)
    known = df[ctx].iloc[origins + horizon].to_numpy(np.float32)
    X = np.column_stack([current, known])
    return X, cols + ["target_" + k for k in ctx]


def valid_origins(df, seq_len=672):
    return np.arange(max(672, seq_len - 1), len(df) - max(H), dtype=np.int64)


def aligned_split_masks(df, origins, cfg):
    q = df.datetime.to_numpy()
    first, last = q[origins + 1], q[origins + 96]
    train, val, test = map(pd.Timestamp, [cfg.train_end, cfg.val_end, cfg.test_end])
    return last <= train, (first > train) & (last <= val), (first > val) & (last <= test)


def make_items(df, origins, masks):
    """Selection excludes the first fourteen days of the validation month."""
    train, val, test = masks
    ev = val | test
    ix = origins[ev]
    if not all(m.any() for m in masks):
        raise ValueError("Each split must have enough history and a full target span.")
    vs = df.datetime.iloc[origins[val][0] + 1].to_period("M").start_time
    items = {}
    o = df.datetime.iloc[ix].to_numpy("datetime64[ns]")
    for h in H:
        q = df.datetime.iloc[ix + h]
        valid = df.target_valid.iloc[ix + h].to_numpy(bool)
        select = val[ev] & (q >= vs + pd.Timedelta(days=14)).to_numpy() & valid
        if not select.any() or not (test[ev] & valid).any():
            raise ValueError("Empty selection or test set after filtering.")
        target = q.to_numpy("datetime64[ns]")
        items[h] = dict(
            ix=ix,
            y=df.y.iloc[ix + h].to_numpy(float),
            valid=valid,
            origin_ns=o.astype(np.int64),
            target_ns=target.astype(np.int64),
            slots=((q.dt.hour * 60 + q.dt.minute) // 15).to_numpy(np.int64),
            is_test=test[ev],
            selection=select,
            origin_time=o,
            target_time=target,
        )
        if (
            not np.all(target - o == np.timedelta64(15 * h, "m"))
            or target[select].max() > o[test[ev]].min()
        ):
            raise ValueError("Incorrect split or forecast chronology.")
    return items


def partition(m, f, g, discard=None, cfg=None):
    cfg = cfg or config(m)
    origins = valid_origins(f, cfg.seq_len)
    history = f[feature_columns(g, "history")].iloc[origins]
    origins = origins[~history.isna().any(axis=1).to_numpy()]
    if discard is not None:
        prefix = np.r_[0, np.cumsum(discard)]
        origins = origins[prefix[origins + 1] == prefix[origins - 672]]
    masks = aligned_split_masks(f, origins, cfg)
    return cfg, origins, masks, make_items(f, origins, masks)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.input.resolve() == args.output.resolve():
        parser.error("Select a separate output path.")
    data = load_data(args.input)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    data.to_csv(args.output, index=False)
    print(f"Clean grid: {len(data)} records, {int((~data.target_valid).sum())} invalid targets.")
