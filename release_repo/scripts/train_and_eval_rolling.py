"""Fit expanding monthly splits without reading any previously fitted forecasts.

Run with --help for examples of the core and extended protocols. Local result
files contain measured values whenever a real, authorized input is supplied.
Keep such results private.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

sys.dont_write_bytecode = True
for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import pandas as pd
import torch

import engine as er


def json_file(path, rows):
    path.write_text(json.dumps(rows, indent=2, allow_nan=False), encoding="utf-8")


def fit_sequence(name, width, seed, setup, cfg, log):
    print(f"Fit {cfg.month:02d} {name}, width={width}, seed={seed}", flush=True)
    pred, meta, _ = er.train_neural(name, width, seed, setup, cfg.month, cfg)
    log.append(dict(month=cfg.month, **meta))
    return pred


def fit_comparators(setup, items, cfg, log, capacity, reselect_timesnet):
    """Choose capacity using only the held-out validation segment.

    The revised paper retains the originally selected TimesNet capacity (8).
    Predictions for identification of correction parameters and for the
    complete test are made in separate one-origin calls. Optionally repeat
    the width search under this same inference protocol as a new experiment.
    """
    others = {}
    for name in ("PatchTST", "TimesNet", "iTransformer"):
        fixed = name == "TimesNet" and not reselect_timesnet
        candidates = []
        first = cfg.neural_seeds[0]
        for width in (8,) if fixed else (8, 16, 32):
            pred = fit_sequence(name, width, first, setup, cfg, log)
            errors = []
            for h, a in items.items():
                corrected, _ = er.correct(a, pred[:, h - 1])
                v = a["selection"]
                errors.append(er.mse(a["y"][v], corrected[v]) ** 0.5)
            score = float(np.mean(errors))
            capacity.append(
                dict(
                    month=cfg.month,
                    method=name,
                    selection_seed=first,
                    width=width,
                    validation_mean_RMSE=score,
                    fixed_width=fixed,
                    selected=False,
                )
            )
            candidates.append((score, width, pred, capacity[-1]))
        _, width, winning, record = min(candidates, key=lambda v: v[0])
        record["selected"] = True
        others[name] = {first: winning}
        for seed in cfg.neural_seeds[1:]:
            others[name][seed] = fit_sequence(name, width, seed, setup, cfg, log)
    return others


def forecasts(f, h, item, z, ets, extras):
    y = f.y.to_numpy()
    ix = item["ix"]
    return {
        "Persistence": y[ix],
        "Previous day": y[ix + h - 96 * (h // 96 + 1)],
        "Previous week": y[ix + h - 672],
        "Direct XGB": z["direct"],
        "Rolling residual": z["residual"],
        "DLinear": z["linear"],
        **{key: z[key] for key in extras},
        "Seasonal ETS": ets[h],
        "Equal blend": 0.5 * z["direct"] + 0.5 * z["linear"],
        "Fusion model": z["fusion"],
    }


def prefix_check(a, h, seed_predictions, z):
    """Falsify a future-label leak in weighting, bias states and fusion."""
    ids = np.flatnonzero(a["is_test"])
    cut = a["origin_ns"][ids[len(ids) // 2]]
    altered = a["y"].copy()
    altered[a["target_ns"] > cut] += 10_000
    rerun = er.evaluate(7, h, {**a, "y": altered}, seed_predictions)
    use = a["is_test"] & (a["origin_ns"] <= cut)
    for name in ("fusion", "residual", "linear", "direct"):
        np.testing.assert_allclose(z[name][use], rerun[name][use], atol=1e-10, rtol=0)


def run(
    input_path,
    output,
    months=(3, 4, 5, 6, 7),
    device="auto",
    neural_baselines=False,
    diagnostics=False,
    smoke=False,
    reselect_timesnet=False,
):
    """Return the long table of scored forecasts and write local CSV/JSON outputs."""
    torch.set_num_threads(1)
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Select --device cpu or auto.")
    output = Path(output)
    if Path(input_path).resolve().parent == output.resolve():
        raise ValueError("Use a dedicated results directory separate from the data folder.")
    if len(set(months)) != len(months):
        raise ValueError("Each rolling month may be requested only once.")
    output.mkdir(parents=True, exist_ok=True)
    d = er.load_data(input_path)
    f, g = er.features(d)
    trainlog, capacity, params, grid, parts, metrics, etslog = [], [], [], [], [], [], []
    print(f"Grid rows={len(d)}, device={device}, sequence=672x{len(er.SEQCOLS)}")
    for month in months:
        cfg = er.config(month, device=device, smoke=smoke)
        cfg, o, masks, items = er.partition(month, f, g, cfg=cfg)
        print(
            f"Month {month:02d}, origins (train/validation/test):",
            "/".join(str(mask.sum()) for mask in masks),
            flush=True,
        )
        er.train_trees("main", f, g, o, masks, items, cfg)
        setup = er.neural_setup(f, o, masks)
        seeds = {
            seed: fit_sequence("DLinear", 8, seed, setup, cfg, trainlog)
            for seed in cfg.neural_seeds
        }
        extras = {}
        if neural_baselines and month == 7:
            extras = fit_comparators(setup, items, cfg, trainlog, capacity, reselect_timesnet)
        ets, meta = er.seasonal_ets(f, cfg, items[1]["ix"])
        etslog.append(dict(month=month, **meta))
        for h, a in items.items():
            z = er.evaluate(month, h, a, seeds, grid, params, other=extras)
            if smoke:
                prefix_check(a, h, seeds, z)
            keep = a["valid"] & a["is_test"]
            y = a["y"][keep]
            for name, p in forecasts(f, h, a, z, ets, extras).items():
                er.check(np.all(np.isfinite(p[keep])), f"{name} nonfinite forecast at h={h}")
                parts.append(
                    pd.DataFrame(
                        dict(
                            month=month,
                            horizon=h,
                            origin_time=a["origin_time"][keep],
                            target_time=a["target_time"][keep],
                            method=name,
                            y_true=y,
                            prediction=p[keep],
                        )
                    )
                )
                metrics.append(
                    dict(
                        month=month,
                        horizon=h,
                        method=name,
                        n=int(keep.sum()),
                        **er.metric(y, p[keep]),
                    )
                )
        if diagnostics:
            from diagnostics import run as diagnose

            diagnose(month, f, g, o, masks, items, seeds, cfg, output, smoke=smoke)
    panel = pd.concat(parts, ignore_index=True)
    panel.to_csv(output / "predictions.csv", index=False)
    pd.DataFrame(metrics).to_csv(output / "metrics.csv", index=False)
    pd.DataFrame(params).to_csv(output / "selected_params.csv", index=False)
    pd.DataFrame(grid).to_csv(output / "search_grid.csv", index=False)
    if capacity:
        pd.DataFrame(capacity).to_csv(output / "width_selection.csv", index=False)
    json_file(output / "training.json", trainlog)
    json_file(output / "ets.json", etslog)
    print(
        f"Scored {len(panel)} forecasts and {len(metrics)} month/model/horizon combinations.",
        flush=True,
    )
    return panel


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, required=True, help="Unfilled chronological CSV.")
    p.add_argument(
        "--output", type=Path, default=Path("results"), help="Fresh local result folder."
    )
    p.add_argument(
        "--months", type=int, nargs="+", choices=(3, 4, 5, 6, 7), default=[3, 4, 5, 6, 7]
    )
    p.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    p.add_argument(
        "--neural-baselines",
        action="store_true",
        help="Also fit PatchTST, TimesNet and iTransformer in July.",
    )
    p.add_argument(
        "--diagnostics", action="store_true", help="Run ablations and sensitivity analyses."
    )
    p.add_argument(
        "--reselect-timesnet",
        action="store_true",
        help="Optional sensitivity study. Reopen neural width search using single-origin inference.",
    )
    args = p.parse_args()
    if args.reselect_timesnet and not args.neural_baselines:
        p.error("--reselect-timesnet requires --neural-baselines")
    run(
        args.input,
        args.output,
        args.months,
        args.device,
        args.neural_baselines,
        args.diagnostics,
        reselect_timesnet=args.reselect_timesnet,
    )
