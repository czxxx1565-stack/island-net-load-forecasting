"""Historical input sensitivity for Table 7b.

For a gap between s and r, a forecast at tau < r uses the original causal
fallback. At tau >= r the right anchor is known and the historical readings
can be linearly interpolated. Training labels always come from the original
measurement stream, with the eligibility mask of the specific treatment.
"""

from __future__ import annotations

from collections import defaultdict

import numpy as np
import pandas as pd


class Histories:
    """Supply windows to the rolling engine without allocating an N x 672 x 16 cube."""

    ndim = 3

    def __init__(self, full, custom):
        self.full, self.custom = full, custom

    def __getitem__(self, index):
        if index in self.custom:
            return self.custom[index]
        return self.full[index - 671 : index + 1]


def repaired_history(source, joint):
    """Create a completed history and an index of values unavailable as of issue."""
    frame = source.copy()
    pending = defaultdict(list)
    for col in ("p1", "p2", "p3", "total", "pv", "wind"):
        missing = source["missing_" + col].to_numpy(bool)
        bad = (
            source.telemetry_zero_flag.to_numpy(bool)
            if col not in ("pv", "wind")
            else np.zeros(len(source), bool)
        )
        bad = bad | missing if joint else bad
        indices = np.flatnonzero(bad)
        for span in np.split(indices, np.flatnonzero(np.diff(indices) != 1) + 1):
            if not len(span):
                continue
            left, right = span[0] - 1, span[-1] + 1
            if left < 0 or right >= len(frame):
                continue  # An unclosed gap always retains the fallback.
            if right - span[0] > 64 and col in ("p1", "p2", "p3"):
                # E2 references the target clock slot from at least 64 steps ago.
                raise ValueError("Channel gap exceeds the minimum same-slot lookback.")
            a, b = source[col].iat[left], source[col].iat[right]
            frame.loc[span, col] = a + (b - a) * (span - left) / (right - left)
            for tau in span:
                pending[tau].append((col, int(span[0])))
    frame["y"] = frame.p1 + frame.p2 + frame.p3
    return frame, pending


def _custom_windows(source, completed, pending, origins, groups):
    """Patch tabular data and sequence histories for each still-open gap."""
    import engine as er

    positions = {t: i for i, t in enumerate(origins)}
    columns = er.feature_columns(groups, "daytype")
    windows, features = {}, {}
    for tau, gaps in pending.items():
        if tau not in positions:
            continue
        start = max(0, tau - 680)
        history = completed.iloc[start : tau + 1].copy()
        for col, first in gaps:
            begin = max(first, start)
            history.loc[begin:tau, col] = source.loc[begin:tau, col]
        history["y"] = history.p1 + history.p2 + history.p3
        windows[tau] = history[er.SEQCOLS].tail(672).to_numpy(np.float32)
        tabular, _ = er.features(history.reset_index(drop=True))
        features[positions[tau]] = tabular[columns].iloc[-1].to_numpy(np.float32)

    def patch(matrix, h):
        for row, values in features.items():
            matrix[row, : len(values)] = values
        return matrix

    return windows, patch


def _live_setup(source, completed, histories, origins, masks):
    """Fit normalization on the actual training windows, including local overrides."""
    import engine as er

    seq = completed[er.SEQCOLS].to_numpy(np.float32)
    train = origins[masks[0]]
    past = np.array([t for t in train if t not in histories], int)
    extra = [histories[t].astype(float) for t in train if t in histories]
    diff = np.zeros(len(seq) + 1, np.int64)
    np.add.at(diff, past - 671, 1)
    np.add.at(diff, past + 1, -1)
    weight = np.cumsum(diff)[:-1].astype(float)[:, None]
    size = weight.sum() + 672 * len(extra)
    if size != len(train) * 672 or size == 0:
        raise ValueError("Invalid training window lengths")
    mu = ((seq * weight).sum(0) + sum(z.sum(0) for z in extra)) / size
    var = (
        ((seq - mu) ** 2 * weight).sum(0) + sum(((z - mu) ** 2).sum(0) for z in extra)
    ) / size
    scale = np.sqrt(var)
    scale[scale < 1e-12] = 1.0

    def norm(x):
        return ((x - mu) / scale).astype(np.float32)

    live = Histories(norm(seq), {t: norm(x) for t, x in histories.items()})
    target_ix = origins[:, None] + np.arange(1, 97)
    labels = source.y.to_numpy(np.float32)[target_ix]
    valid = source.target_valid.to_numpy(np.float32)[target_ix]
    return dict(
        values=live,
        targets=((labels - mu[0]) / scale[0]).astype(np.float32),
        valid=valid,
        mean=mu,
        scale=scale,
        origins=origins,
        masks=masks,
    )


def prepare(source, case, cfg):
    """Build origin-specific arrays for one of the four alternative protocols."""
    import engine as er

    if case not in {"linear_zero", "drop_zero", "linear_joint", "drop_joint"}:
        raise ValueError("Unknown treatment")
    source = source.copy()
    joint = case.endswith("_joint")
    if joint:
        missing = source.filter(regex=r"^missing_").any(axis=1)
        source.loc[missing, "target_valid"] = False
    drop = case.startswith("drop")
    discard = ~source.target_valid.to_numpy(bool) if drop else None
    completed, pending = (source, {}) if drop else repaired_history(source, joint)
    f, groups = er.features(completed)
    _, origins, masks, _ = er.partition(cfg.month, f, groups, discard=discard, cfg=cfg)
    items = er.make_items(source, origins, masks)
    patch = None
    if pending:
        histories, patch = _custom_windows(source, completed, pending, origins, groups)
        setup = _live_setup(source, completed, histories, origins, masks)
        # The E2 anchor is closed for every supported gap. Current baselines
        # and all training targets retain their values as observed at issue.
        f["closed_y"] = f.y
        for name in ("p1", "p2", "p3", "y"):
            f[name] = source[name]
    else:
        setup = er.neural_setup(source, origins, masks)
    return f, groups, origins, masks, items, patch, setup
