"""Optional rolling diagnostics for Tables 5–9a, A3 and Figures 3–6, 8.

The rolling driver supplies the fitted forecasts and clean historical frame.
All outputs are aggregates. Separate monthly directories avoid pooling origins
across refits. The test-optimal weight is computed for reporting only.
"""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

CHANNELS = ["p1", "p2", "p3"]
POWERS = CHANNELS + ["total", "pv", "wind"]
PREDICTORS = ["E1_current", "E2_day", "E3_component"]
SCORES = ["RMSE", "MAE", "R2", "WMAPE_pct"]
GRID = np.arange(41) / 40


def rmse(y, prediction):
    return float(np.sqrt(np.mean(np.square(y - prediction))))


def scores(y, p):
    """Point scores on an already aligned target set."""
    y, p = np.asarray(y, float), np.asarray(p, float)
    if not len(y) or y.shape != p.shape or not np.isfinite([y, p]).all():
        raise ValueError("Expected finite predictions and targets on common support")
    error = y - p
    sst = np.square(y - y.mean()).sum()
    total = np.abs(y).sum()
    return dict(
        n=len(y),
        RMSE=rmse(y, p),
        MAE=np.abs(error).mean(),
        R2=1 - np.square(error).sum() / sst if sst else np.nan,
        WMAPE_pct=100 * np.abs(error).sum() / total if total else np.nan,
    )


def mask_test(a, pred):
    return a["is_test"] & a["valid"] & np.isfinite(pred)


def score_row(a, pred, **tags):
    keep = mask_test(a, pred)
    return dict(**tags, **scores(a["y"][keep], pred[keep]))


def adaptive(origin, target, actual, residual, linear, prior):
    """Equation (23), one test month and one lead only, sorted by target."""
    actual, residual, linear = (np.asarray(x, dtype=float) for x in (actual, residual, linear))
    if not 0 <= prior <= 1 or not np.isfinite([actual, residual, linear]).all():
        raise ValueError("Invalid prior or nonfinite branch data")
    q = np.asarray(target, dtype="datetime64[ns]")
    tau = np.asarray(origin, dtype="datetime64[ns]")
    if (
        not len(q)
        or np.isnat(q).any()
        or np.isnat(tau).any()
        or np.any(q[1:] <= q[:-1])
        or np.any(tau >= q)
        or np.any(q - tau != q[0] - tau[0])
        or np.unique(q.astype("datetime64[M]")).size != 1
    ):
        raise ValueError("Expected one ordered test month and a single positive lead")
    start = np.searchsorted(q, tau - np.timedelta64(7, "D"), "right")
    stop = np.searchsorted(q, tau, "right")
    if np.any(stop > np.arange(len(q))):
        raise ValueError("A target has not matured at its forecast origin")

    def trailing(values):
        cumul = np.r_[0.0, np.cumsum(values)]
        return cumul[stop] - cumul[start]

    n = stop - start
    diff = residual - linear
    denom = trailing(diff**2)
    fit = np.clip(trailing(diff * (actual - linear)) / np.maximum(denom, 1e-10), 0, 1)
    valid = (n >= 24) & (denom > 1e-10)
    w = np.where(valid, (n * fit + 96 * prior) / (n + 96), prior)
    return w, n


def _correlation(u, v):
    if not len(u) or not np.ptp(u) or not np.ptp(v):
        return np.nan
    return float(np.corrcoef(u, v)[0, 1])


def _lags(x, target, h):
    e = pd.Series(x, index=pd.DatetimeIndex(target))
    fields = {}
    for key, lag in (("lag1", 1), ("lag_h", h), ("lag96", 96)):
        prev = e.reindex(e.index - pd.Timedelta(minutes=15 * lag)).to_numpy()
        good = np.isfinite(prev)
        fields[key] = _correlation(x[good], prev[good])
        fields[key + "_pairs"] = int(good.sum())
    return fields


def rolling_diagnostics(rows, m, h, a, z):
    """Select the on/off policy on validation, then score the test alternatives."""
    selection = a["selection"]
    test = mask_test(a, z["fusion"])
    if (
        not np.any(selection)
        or not np.any(test)
        or a["target_ns"][selection].max() > a["origin_ns"][test].min()
    ):
        raise ValueError("Validation must end by the first test origin")
    v = a["y"][selection]
    on_err = rmse(v, z["fusion"][selection])
    off_err = rmse(v, z["off"][selection])
    if not np.isfinite([on_err, off_err]).all():
        raise ValueError("The validation set needs finite forecasts for both policies")
    use_bias = bool(on_err <= off_err)
    selected = z["fusion"] if use_bias else z["off"]
    key = dict(month=m, horizon=h)
    for method, pred in (
        ("always_on", z["fusion"]),
        ("always_off", z["off"]),
        ("validation_switch", selected),
    ):
        rows["t06_bias_switch"].append(
            score_row(
                a,
                pred,
                **key,
                method=method,
                switch_on=use_bias,
                val_on=on_err,
                val_off=off_err,
                lambda_on=z["lambda_h"],
                lambda_off=z["off_lambda"],
            )
        )
    y, q = a["y"][test], a["target_time"][test]
    r, linear = z["residual"][test], z["linear"][test]
    prior = float(z["lambda_h"])
    for name, raw, corrected in [
        ("fusion", "off", "fusion"),
        ("residual", "raw_residual", "residual"),
        ("linear", "raw_linear", "linear"),
    ]:
        x = y - z[raw][test]
        e = y - z[corrected][test]
        val_mean = np.mean(v - z[raw][selection])
        delta = x - e
        record = dict(
            **key,
            branch=name,
            validation_raw_bias=val_mean,
            test_raw_bias=x.mean(),
            bias_drift=x.mean() - val_mean,
            corrected_bias=e.mean(),
            mean_delta2=np.mean(delta**2),
            twice_cross=2 * np.mean(delta * x),
            delta_MSE=np.mean(e**2) - np.mean(x**2),
            raw_RMSE=rmse(y, y - x),
            on_RMSE=rmse(y, y - e),
            **_lags(x, q, h),
        )
        if name == "fusion":
            fixed_off = z["off_lambda"]
            cf = y - (fixed_off * r + (1 - fixed_off) * linear)
            record.update(
                effect_at_off_lambda=np.mean(cf**2 - x**2),
                effect_reweight=np.mean(e**2 - cf**2),
            )
        rows["t06_bias_diagnostics"].append(record)

    origin = a["origin_time"][test]
    weight, n = adaptive(origin, q, y, r, linear, prior)
    cut = len(y) // 2
    altered = np.where(q > origin[cut], y + 10000.0, y)
    check, _ = adaptive(origin, q, altered, r, linear, prior)
    np.testing.assert_allclose(weight[: cut + 1], check[: cut + 1], rtol=0, atol=1e-12)
    updates = weight * r + (1 - weight) * linear
    for name, pred in (
        ("fixed", z["fusion"][test]),
        ("adaptive", updates),
        ("residual", r),
        ("linear", linear),
    ):
        rows["t05_adaptive_metrics"].append(dict(**key, method=name, **scores(y, pred)))
    # Retrospective diagnostics start here. No candidate feeds the online rule.
    grid_loss = [rmse(y, w * r + (1 - w) * linear) for w in GRID]
    best = GRID[np.argmin(grid_loss)]
    denom = np.dot(r - linear, r - linear)
    opt = np.clip(np.dot(y - linear, r - linear) / denom, 0, 1) if denom else prior
    rows["t05_weight_drift"].append(
        dict(
            **key,
            validation_lambda=prior,
            test_grid_lambda=best,
            drift=best - prior,
            absolute_drift=abs(best - prior),
            test_continuous_lambda=opt,
            mean_adaptive_lambda=weight.mean(),
            adaptive_active=int(np.sum(n >= 24)),
            fixed_RMSE=rmse(y, z["fusion"][test]),
            adaptive_RMSE=rmse(y, updates),
            hindsight_grid_RMSE=min(grid_loss),
            residual_RMSE=rmse(y, r),
            linear_RMSE=rmse(y, linear),
        )
    )
    return selected, scores(y, updates)


def channel_diagnostics(rows, h, f, a, z, omitted):
    """Raw E3 variance and additive changes in *fused* RMSE after retuning."""
    keep = mask_test(a, z["fusion"]) & np.isfinite(omitted)
    loc = a["ix"][keep]
    signal = f[CHANNELS].to_numpy(float)
    origin = signal[loc]
    truth = signal[loc + h]
    estimates = np.column_stack([a[k][keep] for k in CHANNELS])
    np.testing.assert_allclose(estimates.sum(1), a["E3_component"][keep], atol=1e-6)
    np.testing.assert_allclose(truth.sum(1), a["y"][keep], atol=1e-6)
    errors = truth - estimates
    n = len(truth)
    if n < 2:
        raise ValueError(
            "Need at least two aligned observations per lead for a covariance estimate"
        )
    cov = np.cov(errors.T, ddof=0)
    for i, name in enumerate(CHANNELS):
        rows["t10_channel_errors"].append(
            dict(
                horizon=h,
                channel=name,
                n=n,
                rmse_kw=rmse(truth[:, i], estimates[:, i]),
                mean_error_kw=errors[:, i].mean(),
                variance_kw2=cov[i, i],
            )
        )
        for j, other in enumerate(CHANNELS):
            rows["t10_error_covariance"].append(
                dict(
                    horizon=h,
                    row=name,
                    column=other,
                    n=n,
                    ddof=0,
                    error_covariance_kw2=cov[i, j],
                    error_pearson=_correlation(errors[:, i], errors[:, j]),
                )
            )
    cross = 2 * np.triu(cov, k=1).sum()
    variance = errors.sum(1).var(ddof=0)
    np.testing.assert_allclose(variance, cov.trace() + cross, atol=1e-7)
    rows["t10_variance_decomposition"].append(
        dict(
            horizon=h,
            n=n,
            variance_sum_kw2=cov.trace(),
            twice_covariance_sum_kw2=cross,
            variance_e3_kw2=variance,
            variance_reconstructed_kw2=cov.trace() + cross,
        )
    )

    # Endpoint leaders are proxies. Ties and imputed origins remain in the totals.
    missing = f[["missing_" + col for col in POWERS]].any(axis=1).to_numpy()
    valid = f.target_valid.to_numpy(bool)[loc] & ~missing[loc] & ~missing[loc + h]
    ties = ((origin == origin.max(axis=1, keepdims=True)).sum(1) > 1) | (
        (truth == truth.max(axis=1, keepdims=True)).sum(1) > 1
    )
    comparable = valid & ~ties
    changed = comparable & (origin.argmax(axis=1) != truth.argmax(axis=1))
    ef = truth.sum(1) - z["fusion"][keep]
    ed = truth.sum(1) - omitted[keep]
    full = np.sqrt(np.mean(ef**2))
    drop = np.sqrt(np.mean(ed**2))
    rows["t10_e3_ablation"].append(
        dict(
            horizon=h,
            n=n,
            n_usable=int(comparable.sum()),
            changed_leader_pairs=int(changed.sum()),
            changed_leader_pct_usable=(
                100 * changed.sum() / comparable.sum() if comparable.any() else np.nan
            ),
            full_rmse_kw=full,
            without_e3_rmse_kw=drop,
            delta_rmse_kw=full - drop,
        )
    )
    total = 0.0
    for label, mask in [
        ("changed_leader", changed),
        ("same_leader", comparable & ~changed),
        ("tied_leader", valid & ties),
        ("imputed_endpoint", ~valid),
    ]:
        if not mask.any():
            continue
        weighted = np.sum(ef[mask] ** 2 - ed[mask] ** 2) / n
        contribution = weighted / (full + drop) if full + drop else 0.0
        total += contribution
        rows["t10_e3_groups"].append(
            dict(
                horizon=h,
                group=label,
                n=int(mask.sum()),
                pct_all=100 * mask.mean(),
                full_rmse_kw=np.sqrt(np.mean(ef[mask] ** 2)),
                without_e3_rmse_kw=np.sqrt(np.mean(ed[mask] ** 2)),
                weighted_delta_mse_kw2=weighted,
                delta_rmse_contribution_kw=contribution,
            )
        )
    np.testing.assert_allclose(total, full - drop, atol=1e-8)


def _record(rows, table, case, h, a, pred, **tags):
    rows["table_scores"].append(score_row(a, pred, table=table, case=case, horizon=h, **tags))


def _correct_and_fuse(a, raw, linear):
    import engine as er

    corrected, _ = er.tune_correct(a, raw, {}, None)
    return er.blend(a, corrected, linear, {})[0]


def _ablate(rows, f, h, a, z, switch):
    import engine as er

    smaller, _ = er.gate(a, PREDICTORS[:2], 7)
    without = _correct_and_fuse(a, smaller, z["linear"])
    equal = sum(a[key] for key in PREDICTORS) / len(PREDICTORS)
    cases = {
        "Fusion model": z["fusion"],
        "Without E3": without,
        "Without online correction": z["off"],
        "Equal weights": _correct_and_fuse(a, equal, z["linear"]),
        "Residual branch": z["residual"],
        "DLinear": z["linear"],
        "Bias switch": switch,
    }
    for case, forecast in cases.items():
        _record(rows, "5", case, h, a, forecast)
    for days in (1, 3, 7, 14):
        raw, _ = er.gate(a, PREDICTORS, days)
        pred = z["fusion"] if days == 7 else _correct_and_fuse(a, raw, z["linear"])
        _record(rows, "7a", f"Window {days}d", h, a, pred, window_days=days)
    channel_diagnostics(rows, h, f, a, z, without)

    # Daily share of monthly squared error on the untrimmed valid support.
    use = mask_test(a, z["fusion"])
    error2 = pd.Series(
        (a["y"][use] - z["fusion"][use]) ** 2, index=pd.DatetimeIndex(a["target_time"][use])
    )
    total = error2.sum()
    for day, sample in error2.groupby(error2.index.date):
        rows["daily_error_share"].append(
            dict(
                horizon=h,
                target_day=day,
                n=len(sample),
                squared_error_pct=100 * sample.sum() / total if total else np.nan,
            )
        )


def _classes(f, observed=False):
    holiday = f.is_holiday.to_numpy(bool).copy()
    if observed:
        holiday &= ~f.datetime.dt.normalize().eq(pd.Timestamp("2022-01-01")).to_numpy()
    return np.where(holiday, "holiday", np.where(f.is_weekend > 0, "weekend", "weekday"))


def _describe(rows, f):
    """Descriptive statistics only. No aggregate is supplied as a feature."""
    month = f.datetime.dt.month
    for observed in (False, True):
        kind = "national_observed" if observed else "project"
        levels = _classes(f, observed)
        for label, split in (
            ("Jan-May", month <= 5),
            ("June", month == 6),
            ("July", month == 7),
        ):
            for name in ("weekday", "weekend", "holiday"):
                group = f.loc[split & (levels == name)]
                y = group.loc[group.target_valid, "y"]
                rows["t04_day_type_counts"].append(
                    dict(
                        calendar=kind,
                        split=label,
                        day_type=name,
                        days=group.datetime.dt.normalize().nunique(),
                        records=len(group),
                        valid=len(y),
                        excluded=len(group) - len(y),
                        mean_kW=y.mean(),
                        std_kW=y.std(ddof=0),
                        peak_kW=y.max(),
                    )
                )
    periods = [(m, month == m) for m in range(1, 8)]
    periods.extend([("Jan-May", month <= 5), ("Jun-Jul", month.isin([6, 7]))])
    for label, when in periods:
        group = f.loc[when & f.target_valid]
        total = group.total.sum()
        rows["t05_monthly_load"].append(
            dict(
                period=label,
                n=len(group),
                mean_kW=group.y.mean(),
                std_kW=group.y.std(ddof=0),
                peak_kW=group.y.max(),
                negative_wind_count=int((group.wind < 0).sum()),
                renewable_share_pct=(
                    100 * (group.pv.sum() + group.wind.sum()) / total if total else np.nan
                ),
            )
        )
    flags = {k: f["missing_" + k].to_numpy(bool) for k in POWERS}
    flags["simultaneous_zero"] = f.telemetry_zero_flag.to_numpy(bool)
    for name, flag in flags.items():
        ix = np.flatnonzero(flag)
        for run in np.split(ix, np.flatnonzero(np.diff(ix) != 1) + 1):
            if len(run):
                rows["t11_gap_intervals"].append(
                    dict(
                        field=name,
                        start=f.datetime.iloc[run[0]],
                        end_inclusive=f.datetime.iloc[run[-1]],
                        gap_steps=len(run),
                        affected_minutes=15 * len(run),
                    )
                )


def _features(rows, f, groups, origins, masks, base, cfg):
    """Hold DLinear fixed and refit only the residual branch."""
    import engine as er

    calendar = {}
    for case in ("history", "calendar", "daytype", "interaction", "separate"):
        if case != "daytype":
            items = er.make_items(f, origins, masks)
            stage = case if case in ("history", "calendar") else "daytype"
            mode = case if case in ("interaction", "separate") else "base"
            er.train_trees(case, f, groups, origins, masks, items, cfg, mode=mode, stage=stage)
        for h, (main, z) in base.items():
            if case == "daytype":
                forecast, weight = z["fusion"], z["lambda_h"]
            else:
                a = items[h]
                raw, _ = er.gate(a, PREDICTORS, 7)
                rr, _ = er.tune_correct(a, raw, {}, None)
                forecast, weight, _ = er.blend(a, rr, z["linear"], {})
            _record(rows, "6", case, h, main, forecast, lambda_h=weight)
            if case == "calendar":
                calendar[h] = (forecast, weight)

    for h, (a, z) in base.items():
        old, w = calendar[h]
        cf = w * z["residual"] + (1 - w) * z["linear"]
        use = mask_test(a, z["fusion"]) & np.isfinite(old)
        types = _classes(f)[a["ix"] + h]
        for label in ["all", "weekday", "weekend", "holiday"]:
            keep = use if label == "all" else use & (types == label)
            if not keep.any():
                continue
            mse = [np.mean((a["y"][keep] - p[keep]) ** 2) for p in (old, cf, z["fusion"])]
            rows["t04_mse_attribution"].append(
                dict(
                    horizon=h,
                    day_type=label,
                    n=keep.sum(),
                    calendar_RMSE=np.sqrt(mse[0]),
                    daytype_RMSE=np.sqrt(mse[2]),
                    delta_MSE=mse[2] - mse[0],
                    weighted_delta_MSE=(mse[2] - mse[0]) * keep.sum() / use.sum(),
                    residual_change_at_old_weight=mse[1] - mse[0],
                    weight_change_on_new_residual=mse[2] - mse[1],
                )
            )


def _refit(tag, cfg, f, groups, origins, masks, items, setup, patch=None):
    import engine as er

    er.train_trees(tag, f, groups, origins, masks, items, cfg, patch=patch)
    seeds = {
        s: er.train_neural("DLinear", 8, s, setup, tag, cfg=cfg)[0] for s in cfg.neural_seeds
    }
    return {h: (a, er.evaluate(cfg.month, h, a, seeds)) for h, a in items.items()}


def _training_windows(rows, f, groups, origins, masks, base, cfg):
    import engine as er

    first = f.datetime.to_numpy()[origins + 1]
    for days in (30, 60, 90, 150):
        begin = pd.Timestamp(cfg.train_end) - pd.Timedelta(days=days) + pd.Timedelta(minutes=15)
        train = masks[0] & (first >= np.datetime64(begin))
        limited = (train, masks[1], masks[2])
        # Select by the first *target*. Earlier lags may still form inputs.
        if np.array_equal(train, masks[0]):
            fitted = base
        else:
            items = er.make_items(f, origins, limited)
            fitted = _refit(
                f"w{days}",
                cfg,
                f,
                groups,
                origins,
                limited,
                items,
                er.neural_setup(f, origins, limited),
            )
        for h, (a, z) in fitted.items():
            for label, field in [
                ("Direct XGBoost", "direct"),
                ("DLinear", "linear"),
                ("Fusion model", "fusion"),
            ]:
                _record(
                    rows,
                    "8",
                    f"{days} d, {label}",
                    h,
                    a,
                    z[field],
                    training_days=days,
                    training_origins=int(train.sum()),
                )


def _sensitivity(rows, f, groups, base, cfg):
    from diagnostic_history import prepare

    # Strip computed lags before building the alternative history.
    source = f.drop(columns=[k for k in groups["history"] if k != "telemetry_zero_flag"])
    forecasts = defaultdict(dict)
    for case in ("previous_day", "linear_zero", "drop_zero", "linear_joint", "drop_joint"):
        if case == "previous_day":
            fitted = base
        else:
            hist, g, origins, masks, items, patch, setup = prepare(source, case, cfg)
            fitted = _refit(case, cfg, hist, g, origins, masks, items, setup, patch)
        for h, (a, z) in fitted.items():
            use = mask_test(a, z["fusion"])
            forecasts[h][case] = pd.Series(z["fusion"][use], index=a["target_time"][use])
            rows["t07_sensitivity"].append(
                score_row(
                    a,
                    z["fusion"],
                    horizon=h,
                    case=case,
                    month=cfg.month,
                    test_origins=int(a["is_test"].sum()),
                    tree_train_n=a["n_train"],
                )
            )

    for h, by_case in forecasts.items():
        common = pd.DataFrame(by_case).dropna()
        actual = source.set_index("datetime").y.loc[common.index].to_numpy()
        for case, series in common.items():
            rows["table_scores"].append(
                dict(table="7b", case=case, horizon=h, **scores(actual, series.to_numpy()))
            )


def run(month, f, g, origins, masks, items, seeds, cfg, output_dir, smoke=False):
    """Called after a month is fitted. Smoke mode omits extra model fits."""
    import engine as er

    out = Path(output_dir) / "diagnostics" / f"month_{month:02d}"
    out.mkdir(parents=True, exist_ok=True)
    rows = defaultdict(list)
    base = {}
    for h, a in items.items():
        z = er.evaluate(month, h, a, seeds)
        base[h] = a, z
        for label, field in [
            ("Residual branch", "residual"),
            ("DLinear", "linear"),
            ("Fusion model", "fusion"),
        ]:
            _record(rows, "9a", label, h, a, z[field])
        if month >= 4 or smoke:
            switch, updated = rolling_diagnostics(rows, month, h, a, z)
            rows["table_scores"].append(
                dict(table="9a", case="Adaptive fusion", horizon=h, **updated)
            )
            if month == 7 or smoke:
                _ablate(rows, f, h, a, z, switch)

    if month == 7 and not smoke:
        _describe(rows, f)
        _features(rows, f, g, origins, masks, base, cfg)
        _training_windows(rows, f, g, origins, masks, base, cfg)
        _sensitivity(rows, f, g, base, cfg)

    for name, records in rows.items():
        table = pd.DataFrame(records)
        table.to_csv(out / (name + ".csv"), index=False)
    scores_by_horizon = pd.DataFrame(rows["table_scores"])
    means = scores_by_horizon.groupby(["table", "case"], sort=False)[SCORES].mean()
    means.to_csv(out / "table_means.csv")
    return out
