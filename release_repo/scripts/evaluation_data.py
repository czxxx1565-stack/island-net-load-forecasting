"""Common input checks for interval scoring and paired comparisons."""
from __future__ import annotations

import numpy as np
import pandas as pd

LEADS = {1: "15 min", 4: "1 h", 16: "4 h", 32: "8 h", 96: "24 h"}
FUSION = "Fusion model"
COLUMNS = ["origin_time", "target_time", "horizon", "method", "y_true", "prediction"]


def test_forecasts(frame):
    """Accept held-out rolling forecasts only, on the local quarter-hour grid.

    Supply one row per valid (method, horizon, target_time). If flags are
    available, rows marked as invalid or as non-test rows are discarded.
    """
    if not isinstance(frame, pd.DataFrame):
        frame = pd.read_csv(frame, float_precision="round_trip")
    if not set(COLUMNS).issubset(frame):
        raise ValueError(f"Prediction columns required: {COLUMNS}")
    keep = np.ones(len(frame), dtype=bool)
    for name in ("is_test", "valid", "target_valid"):
        if name in frame:
            mask = frame[name].astype(str).str.lower().map(
                {"false": False, "0": False, "true": True, "1": True}
            )
            if mask.isna().any():
                raise ValueError(f"Expected Boolean column {name}")
            keep &= mask.to_numpy(bool)
    data = frame.loc[keep, COLUMNS].copy()
    if data.empty or data.isna().any().any():
        raise ValueError("Expected nonempty test records with complete fields")
    for col in ("origin_time", "target_time"):
        data[col] = pd.to_datetime(data[col], format="mixed", errors="raise")
        if data[col].dt.tz is not None or not data[col].eq(data[col].dt.floor("15min")).all():
            raise ValueError(f"Use local times at 15-minute boundaries in {col}")
    data["horizon"] = pd.to_numeric(data.horizon)
    if not data.horizon.isin(LEADS).all():
        raise ValueError(f"Unrecognized lead time, expected steps in {list(LEADS)}")
    data["horizon"] = data.horizon.astype(int)
    if not (data.target_time - data.origin_time).eq(
            pd.to_timedelta(15 * data.horizon, unit="min")).all():
        raise ValueError("Forecast origin + horizon does not match target time")
    if "month" in frame:
        recorded = pd.to_numeric(frame.loc[keep, "month"])
        if not np.array_equal(recorded.to_numpy(), data.target_time.dt.month.to_numpy()):
            raise ValueError("Supply the test month of each target, without validation rows")
    for name in ("y_true", "prediction"):
        data[name] = pd.to_numeric(data[name]).astype(float)
        if not np.isfinite(data[name]).all():
            raise ValueError(f"Nonfinite {name} on valid test rows")
    data["method"] = data.method.replace({
        "Direct XGBoost": "Direct XGB",
        "Direct XGB + DLinear (50/50)": "Equal blend",
        "Daily persistence": "Previous day",
        "Weekly persistence": "Previous week",
    })
    if data.duplicated(["method", "horizon", "target_time"]).any():
        raise ValueError("Duplicate test forecast")
    obs = data.groupby("target_time").y_true.agg(["max", "min"])
    if (obs["max"] - obs["min"]).gt(1e-8).any():
        raise ValueError("Inconsistent observations for the same target")
    data["period"] = data.target_time.dt.to_period("M")
    return data.sort_values(["method", "horizon", "target_time"]).reset_index(drop=True)


def check_support(df, methods):
    """Verify identical target times within each lead, including incomplete days."""
    reference = df.loc[df.method == FUSION, ["horizon", "target_time"]]
    if reference.empty:
        raise ValueError("No fusion forecasts for the requested test period")
    for method in methods:
        times = df.loc[df.method == method, ["horizon", "target_time"]]
        if not times.reset_index(drop=True).equals(reference.reset_index(drop=True)):
            raise ValueError(f"Unmatched horizons or valid target times for {method}")
    return sorted(reference.horizon.unique())
