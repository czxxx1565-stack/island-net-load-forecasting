"""Causal training, validation, correction, forecasting and scoring.

All masks refer to target timestamps. State updates have a single advancing
pointer per horizon. Rolling window sums stop at the last observed target.
"""

from __future__ import annotations

import itertools, random, time
from types import SimpleNamespace
from scipy.optimize import minimize
import torch
from torch.utils.data import DataLoader, Dataset
from xgboost import XGBRegressor
from sequence_models import MODELS
import numpy as np
import pandas as pd
from preprocess import (
    H,
    SEEDS,
    SEQCOLS,
    POWERS,
    Config,
    config,
    load_data,
    features,
    feature_columns,
    assemble_tabular,
    make_items,
    partition,
)

PARAMS = np.array(
    list(itertools.product([0.90, 0.96], [0.93, 0.98], [0.60, 0.80], [60.0, 100.0])),
    dtype=np.float64,
)

S = 96


def check(condition, detail):
    if not condition:
        raise ValueError(detail)


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_xgb(cfg, seed=3407):
    return XGBRegressor(
        n_estimators=cfg.xgb_estimators,
        max_depth=cfg.xgb_depth,
        learning_rate=cfg.xgb_learning_rate,
        min_child_weight=3,
        subsample=0.85,
        colsample_bytree=0.82,
        reg_alpha=0.05,
        reg_lambda=1.2,
        objective="reg:squarederror",
        tree_method="hist",
        n_jobs=1,
        random_state=seed,
        device="cuda" if cfg.device.startswith("cuda") else "cpu",
    )


def metric(y, p):
    e = np.asarray(y) - np.asarray(p)
    return {
        "RMSE": float(np.sqrt(np.mean(e * e))),
        "MAE": float(np.mean(np.abs(e))),
        "WMAPE_pct": float(100 * np.sum(np.abs(e)) / np.sum(np.abs(y))),
        "R2": float(1 - np.sum(e * e) / np.sum((y - np.mean(y)) ** 2)),
    }


def correct_grid(origin_ns, target_ns, slots, pred, y, valid, params):
    n = len(y)
    k = len(params)
    out = np.full((n, k), np.nan)
    gs = np.zeros(k)
    ss = np.zeros((96, k))
    seen = np.zeros(96, np.bool_)
    pointer = 0
    # Advance all candidate parameter sets together. Updates always use
    # observed labels and uncorrected forecasts, once per eligible target.
    gd, sd, gw, cap = params.T
    for i in range(n):
        while pointer < n and target_ns[pointer] <= origin_ns[i]:
            j = pointer
            pointer += 1
            if not valid[j] or not np.isfinite(pred[j]):
                continue
            raw = y[j] - pred[j]
            slot = slots[j]
            error = np.minimum(cap, np.maximum(-cap, raw))
            gs = gd * gs + (1 - gd) * error
            ss[slot] = sd * ss[slot] + (1 - sd) * error if seen[slot] else error
            seen[slot] = True
        slot = slots[i]
        local = ss[slot] if seen[slot] else gs
        delta = gw * gs + (1 - gw) * local
        out[i] = pred[i] + np.minimum(cap, np.maximum(-cap, delta))
    return out


def correct(item, pred):
    out = correct_grid(
        item["origin_ns"],
        item["target_ns"],
        item["slots"],
        np.asarray(pred, dtype=float),
        item["y"],
        item["valid"],
        PARAMS,
    )
    val = item["selection"] & np.isfinite(pred)
    scores = np.mean((out[val] - item["y"][val, None]) ** 2, axis=0)
    best = int(np.argmin(scores))
    return out[:, best], dict(
        zip(["global_decay", "slot_decay", "global_weight", "cap"], PARAMS[best])
    )


def gate(item, names, window):
    preds = np.column_stack([item[n] for n in names])
    good = item["valid"] & np.all(np.isfinite(preds), axis=1)
    sums = np.vstack(
        [
            np.zeros((1, len(names))),
            np.cumsum(np.where(good[:, None], (preds - item["y"][:, None]) ** 2, 0), axis=0),
        ]
    )
    counts = np.r_[0, np.cumsum(good)]
    right = np.searchsorted(item["target_ns"], item["origin_ns"], side="right")
    left = np.searchsorted(
        item["target_ns"], item["origin_ns"] - int(window * 86400e9), side="right"
    )
    n = counts[right] - counts[left]
    scores = np.sqrt(np.maximum(0, (sums[right] - sums[left]) / np.maximum(1, n[:, None])))
    best = (np.inf, None, None)
    for power in (0.5, 1.0, 2.0, 4.0):
        inv = (scores + 1e-6) ** (-power)
        weights = inv / inv.sum(axis=1, keepdims=True)
        pred = (weights * preds).sum(axis=1)
        pred[n < 24] = np.nan
        val = item["selection"] & np.isfinite(pred)
        score = float(np.mean((pred[val] - item["y"][val]) ** 2))
        if score < best[0]:
            best = (score, pred, power)
    return best[1], best[2]


def mse(y, p):
    return float(np.mean((y - p) ** 2))


def val(a, p):
    return a["selection"] & np.isfinite(p)


def test(a, p):
    return a["is_test"] & a["valid"] & np.isfinite(p)


def scores(a, p, **kw):
    mask = test(a, p)
    return dict(**kw, n=int(mask.sum()), **metric(a["y"][mask], p[mask]))


def tune_correct(a, p, tag, grid):
    z = correct_grid(a["origin_ns"], a["target_ns"], a["slots"], p, a["y"], a["valid"], PARAMS)
    ix = val(a, p)
    s = np.mean((z[ix] - a["y"][ix, None]) ** 2, axis=0)
    j = int(np.argmin(s))

    def params(i):
        return dict(zip(["rho_g", "rho_s", "alpha", "C_kW"], PARAMS[i]))

    if grid is not None:
        grid.extend(
            dict(
                **tag,
                step="bias",
                **params(i),
                n_val=int(ix.sum()),
                validation_RMSE=v**0.5,
                selected=i == j,
            )
            for i, v in enumerate(s)
        )
    return z[:, j], dict(**tag, **params(j), n_val=int(ix.sum()), branch_val_RMSE=s[j] ** 0.5)


def tune_gamma(a, tag, grid=None, names=("E1_current", "E2_day", "E3_component")):
    raw, gamma = gate(a, names, 7)
    if grid is not None:
        P = np.column_stack([a[n] for n in names])
        good = a["valid"] & np.all(np.isfinite(P), axis=1)
        c = np.vstack(
            [
                np.zeros((1, P.shape[1])),
                np.cumsum(np.where(good[:, None], (P - a["y"][:, None]) ** 2, 0), axis=0),
            ]
        )
        count = np.r_[0, np.cumsum(good)]
        q = a["target_ns"]
        o = a["origin_ns"]
        l = np.searchsorted(q, o - 7 * 86400 * 10**9, "right")
        r = np.searchsorted(q, o, "right")
        assert np.all((r == 0) | (q[np.maximum(r - 1, 0)] <= o))
        n = count[r] - count[l]
        e = np.sqrt(np.maximum(0, (c[r] - c[l]) / np.maximum(1, n[:, None])))
        for t in (0.5, 1.0, 2.0, 4.0):
            w = (e + 1e-6) ** (-t)
            w = w / w.sum(1, keepdims=True)
            u = (P * w).sum(axis=1)
            u[n < 24] = np.nan
            v = val(a, u)
            grid.append(
                dict(
                    **tag,
                    step="gamma",
                    gamma=t,
                    n_val=int(v.sum()),
                    validation_RMSE=mse(a["y"][v], u[v]) ** 0.5,
                    selected=t == gamma,
                )
            )
            if t == gamma:
                np.testing.assert_allclose(raw, u, equal_nan=True, rtol=0, atol=1e-10)
    return raw, gamma


def blend(a, rr, ll, tag, grid=None):
    v = val(a, rr) & np.isfinite(ll)
    assert v.sum() > 0
    weights = np.arange(41) / 40
    s = np.array([mse(a["y"][v], w * rr[v] + (1 - w) * ll[v]) for w in weights])
    j = int(s.argmin())
    w = weights[j]
    if grid is not None:
        grid.extend(
            dict(
                **tag,
                step="lambda",
                lambda_h=t,
                n_val=int(v.sum()),
                validation_RMSE=s[i] ** 0.5,
                selected=i == j,
            )
            for i, t in enumerate(weights)
        )
    return w * rr + (1 - w) * ll, w, s[j] ** 0.5


def evaluate(m, h, a, seeds, grid=None, params=None, case="main", other=None):
    key = dict(month=m, horizon=h, case=case)

    def tag(branch, seed):
        return dict(**key, branch=branch, seed=seed)

    rr0, gamma = tune_gamma(a, tag("residual", 3407), grid)
    rr, par = tune_correct(a, rr0, tag("residual", 3407), grid)
    logs = [par]
    parts = []
    for s, z in seeds.items():
        u, pr = tune_correct(a, z[:, h - 1], tag("DLinear", s), grid)
        logs.append(pr)
        parts.append(u)
    ll = np.mean(parts, axis=0)
    ll0 = np.mean(list(seeds.values()), axis=0)[:, h - 1]
    fusion, w, v = blend(a, rr, ll, tag("fusion", "ensemble"), grid)
    off, wo, vo = blend(a, rr0, ll0, tag("bias_off", "ensemble"), grid)
    result = dict(
        residual=rr,
        linear=ll,
        fusion=fusion,
        lambda_h=w,
        gamma=gamma,
        val_RMSE=v,
        raw_residual=rr0,
        raw_linear=ll0,
        off=off,
        off_lambda=wo,
        off_val_RMSE=vo,
    )
    for row in logs:
        row.update(
            lambda_h=w, fusion_val_RMSE=v, gamma=gamma if row["branch"] == "residual" else None
        )
    if "direct" in a:
        result["direct"], pr = tune_correct(a, a["direct"], tag("Direct XGB", 3407), grid)
        logs.append(pr)
    if other:
        for name, models in other.items():
            parts = []
            for seed, z in models.items():
                u, pr = tune_correct(a, z[:, h - 1], tag(name, seed), grid)
                logs.append(pr)
                parts.append(u)
            result[name] = np.mean(parts, axis=0)
    if params is not None:
        params.extend(logs)
    return result


class WindowDataset(Dataset):
    def __init__(self, values, origins, targets, valid):
        self.values = values
        self.origins = origins
        self.targets = targets
        self.valid = valid

    def __len__(self):
        return len(self.origins)

    def __getitem__(self, i):
        t = self.origins[i]
        return (
            torch.from_numpy(
                self.values[t - 671 : t + 1] if self.values.ndim == 2 else self.values[t]
            ),
            torch.from_numpy(self.targets[i]),
            torch.from_numpy(self.valid[i]),
        )


def neural_setup(df, origins, masks):
    values = df[SEQCOLS].to_numpy(np.float32)
    diff = np.zeros(len(df) + 1, dtype=np.int64)
    starts = origins[masks[0]] - 671
    ends = origins[masks[0]] + 1
    np.add.at(diff, starts, 1)
    np.add.at(diff, ends, -1)
    weights = np.cumsum(diff)[:-1].astype(float)
    mean = np.sum(values * weights[:, None], axis=0) / weights.sum()
    scale = np.sqrt(np.sum((values - mean) ** 2 * weights[:, None], axis=0) / weights.sum())
    scale[scale < 1e-12] = 1
    scaled = ((values - mean) / scale).astype(np.float32)
    targets = np.stack([df.y.to_numpy(np.float32)[origins + i] for i in range(1, 97)], axis=1)
    valid = np.stack(
        [df.target_valid.to_numpy(bool)[origins + i] for i in range(1, 97)], axis=1
    ).astype(np.float32)
    target_scaled = ((targets - mean[0]) / scale[0]).astype(np.float32)
    return {
        "values": scaled,
        "origins": origins,
        "targets": target_scaled,
        "valid": valid,
        "mean": mean,
        "scale": scale,
        "masks": masks,
    }


def configuration(width, channels):
    return SimpleNamespace(
        task_name="long_term_forecast",
        seq_len=672,
        label_len=48,
        pred_len=96,
        enc_in=channels,
        dec_in=channels,
        c_out=channels,
        individual=False,
        moving_avg=25,
        d_model=width,
        n_heads=2 if width == 8 else 4,
        e_layers=1,
        d_layers=1,
        d_ff=width * 2,
        factor=3,
        dropout=0.1,
        activation="gelu",
        embed="timeF",
        freq="t",
        top_k={8: 1, 16: 2, 32: 3}[width],
        num_kernels=2 if width == 8 else 3,
        distil=True,
        output_attention=False,
        num_class=2,
    )


def train_neural(name, width, seed, setup, month, cfg=None):
    options = cfg or config(month)
    device = options.device
    seed_everything(seed)
    cfg = configuration(width, len(SEQCOLS))
    model = MODELS[name](cfg).to(device)
    batch = 256 if name == "DLinear" else (32 if name == "TimesNet" else 64)
    train, val, test = setup["masks"]
    ds = lambda m: WindowDataset(
        setup["values"], setup["origins"][m], setup["targets"][m], setup["valid"][m]
    )
    train_loader = DataLoader(ds(train), batch_size=batch, shuffle=True, num_workers=0)
    val_loader = DataLoader(ds(val), batch_size=batch, shuffle=False, num_workers=0)
    opt = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.0001)
    best = np.inf
    best_state = None
    stale = 0
    best_epoch = 0
    trace = []
    start = time.perf_counter()
    for epoch in range(1, options.neural_epochs + 1):
        model.train()
        total = 0.0
        count = 0.0
        for xb, yb, mb in train_loader:
            xb = xb.to(device)
            yb = yb.to(device)
            mb = mb.to(device)
            opt.zero_grad(set_to_none=True)
            pred = model(xb, None, None, None)[:, :, 0]
            loss = (((pred - yb) ** 2) * mb).sum() / mb.sum().clamp_min(1)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total += float(loss.detach()) * float(mb.sum())
            count += float(mb.sum())
        model.eval()
        vs = 0.0
        vc = 0.0
        with torch.no_grad():
            for xb, yb, mb in val_loader:
                pred = model(xb.to(device), None, None, None)[:, :, 0]
                yb = yb.to(device)
                mb = mb.to(device)
                vs += float((((pred - yb) ** 2) * mb).sum())
                vc += float(mb.sum())
        score = vs / vc
        trace.append({"epoch": epoch, "train_MSE": total / count, "validation_MSE": score})
        if score < best - 1e-6:
            best = score
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            stale = 0
        else:
            stale += 1

        if stale >= options.neural_patience:
            break
    train_time = time.perf_counter() - start
    model.load_state_dict(best_state)
    model.eval()
    ev = val | test
    loader = DataLoader(
        ds(ev), batch_size=1 if name == "TimesNet" else batch, shuffle=False, num_workers=0
    )
    pieces = []
    t = time.perf_counter()
    with torch.no_grad():
        for xb, _, _ in loader:
            pieces.append(model(xb.to(device), None, None, None)[:, :, 0].cpu().numpy())
    infer = time.perf_counter() - t
    prediction = np.concatenate(pieces).astype(float) * setup["scale"][0] + setup["mean"][0]
    meta = {
        "model": name,
        "width": width,
        "seed": seed,
        "parameters": sum(p.numel() for p in model.parameters()),
        "epochs": len(trace),
        "best_epoch": best_epoch,
        "max_epochs": options.neural_epochs,
        "patience": options.neural_patience,
        "train_seconds": train_time,
        "inference_seconds": infer,
        "trace": trace,
        "configuration": vars(cfg),
    }

    return prediction, meta, model


def train_trees(
    label, f, g, origins, masks, items, cfg, mode="base", patch=None, stage="daytype"
):
    """Refit direct, E1, E2 and three E3 channels at every lead."""
    tr, va, te = masks
    for h, a in items.items():
        X, names = assemble_tabular(f, origins, g, h, stage)
        check(stage != "daytype" or X.shape[1] == 185, "Feature count")
        check(np.isfinite(X).all(), "Nonfinite power feature")
        j = origins + h
        weekend = f.is_weekend.to_numpy()[j]
        holiday = f.is_holiday.to_numpy()[j]
        if mode == "interaction":
            for k, c in [("weekend", weekend), ("holiday", holiday)]:
                for phase in ["tod_sin", "tod_cos"]:
                    X = np.column_stack((X, (c * f[phase].to_numpy()[j]).astype("float32")))
                    names.append("target_" + k + "_x_" + phase)
        fit = tr & f.target_valid.to_numpy()[j]
        ev = va | te
        assert f.datetime.iloc[j[fit]].max() <= pd.Timestamp(cfg.train_end)
        if patch is not None:
            X = patch(X, h)
        y = f.y.to_numpy()
        baseline_day = j - 96 * (h // 96 + 1)
        past = f.closed_y.to_numpy() if "closed_y" in f else y
        assert (baseline_day < origins).all()
        targets = {
            "direct": (y[j], np.zeros(len(origins))),
            "E1_current": (y[j] - y[origins], y[origins]),
            "E2_day": (y[j] - past[baseline_day], past[baseline_day]),
        }
        for col in ["p1", "p2", "p3"]:
            v = f[col].to_numpy()
            targets[col] = (v[j] - v[origins], v[origins])
        separate = mode == "separate"
        route = (weekend + holiday > 0) if separate else np.zeros(len(X), bool)

        preds = {}
        for k, (target, base) in targets.items():
            p = np.full(len(origins), np.nan)
            for group in [False, True] if separate else [False]:
                fit_at = fit & (route == group)
                evaluate_at = ev & (route == group)
                if not evaluate_at.any():
                    continue
                check(fit_at.any(), "No training data for target day type")
                model = build_xgb(cfg)
                model.fit(X[fit_at], target[fit_at], verbose=False)
                p[evaluate_at] = model.predict(X[evaluate_at]).astype(float) + base[evaluate_at]
            preds[k] = p[ev]
            check(np.isfinite(preds[k]).all(), "Nonfinite tree output")
        a.update(preds)
        a["E3_component"] = sum(preds[k] for k in ("p1", "p2", "p3"))
        a["n_train"] = int(fit.sum())
        a["n_special"] = int((fit & route).sum())
    return items


def ets_update(level, seasons, i, value, valid, alpha, gamma):
    """Single innovation, shared by the level and current seasonal phase."""
    if valid:
        slot = i % S
        error = value - level - seasons[slot]
        level += alpha * error
        seasons[slot] += gamma * error
    return level


def ets_fit(y, valid):
    """Conditional SSE over valid one-step targets. Fit on the training split."""
    warm = 7 * S
    check(len(y) > warm and valid[:warm].all(), "ETS initialization")
    profile = y[:warm].reshape(7, S).mean(axis=0)
    level0 = float(profile.mean())
    season0 = (profile - level0).tolist()
    # Fix the first seven days as initialization. Conditioning on the first
    # week avoids using any observation twice in fitting the smoothing rates.
    samples = [(i % S, float(y[i])) for i in range(warm, len(y)) if valid[i]]
    scale = len(samples) * float(np.var(y[warm:][valid[warm:]]))
    check(scale > 0, "ETS training variance")

    def objective(theta):
        # gamma=(1-alpha)*b enforces 0 < gamma < 1-alpha.
        a, b = map(float, theta)
        g = (1 - a) * b
        lev, sea = level0, season0.copy()
        sse = 0.0
        for slot, obs in samples:
            e = obs - lev - sea[slot]
            sse += e * e
            lev += a * e
            sea[slot] += g * e
        return sse / scale

    opt = minimize(
        objective,
        x0=(0.4, 0.2),
        bounds=[(1e-5, 1 - 1e-5)] * 2,
        method="L-BFGS-B",
        options={"maxiter": 150, "ftol": 1e-12, "maxls": 50},
    )
    check(opt.success and np.isfinite(opt.fun), ("ETS optimization", opt.message))
    alpha, b = map(float, opt.x)
    gamma = (1 - alpha) * b
    lev, sea = level0, season0.copy()
    for i in range(warm, len(y)):
        lev = ets_update(lev, sea, i, float(y[i]), bool(valid[i]), alpha, gamma)
    meta = dict(
        model="ETS(A,N,A)",
        period=S,
        alpha=alpha,
        gamma=gamma,
        initialization="Mean daily profile of first 7 training days, centered at its grand mean.",
        objective="One-step conditional SSE over valid observations after initialization.",
        optimizer="L-BFGS-B",
        optimizer_status=str(opt.message),
        iterations=int(opt.nit),
        training_n=len(samples),
        training_RMSE_kW=float(np.sqrt(opt.fun * scale / len(samples))),
        invalid_handling="Skip invalid innovations in training and sequential state updates.",
        updates="Update level and seasonal state through the current origin. No refitting or future values.",
    )
    return lev, sea, meta


def seasonal_ets(df, cfg, ix):
    """Advance through validation and test readings, stopping exactly at each origin."""
    y = df.y.to_numpy(float)
    valid = df.target_valid.to_numpy(bool)
    start = int((df.datetime <= pd.Timestamp(cfg.train_end)).sum())
    lev, season, meta = ets_fit(y[:start], valid[:start])
    out = {h: np.empty(len(ix)) for h in H}
    pointer = start
    for j, i in enumerate(ix):
        while pointer <= i:
            lev = ets_update(
                lev, season, pointer, y[pointer], valid[pointer], meta["alpha"], meta["gamma"]
            )
            pointer += 1
        for h in H:
            out[h][j] = lev + season[(i + h) % S]
    return out, meta
