"""Audit the public parameter grid or compare it with a real rolling refit."""
import argparse
import csv
import json
import math
from pathlib import Path

CONFIGS = Path(__file__).resolve().parents[1] / 'configs'


def key(b):
    return int(b["month"]), int(b["horizon"]), b["branch"], int(b["seed"])


def reference():
    spec = json.loads((CONFIGS / 'model_spec.json').read_text(encoding='utf-8'))
    groups = json.loads((CONFIGS / 'rolling_selection.json').read_text(encoding='utf-8'))
    settings = {}
    pairs = {(x["month"], x["horizon"]) for x in groups}
    if len(groups) != 20 or pairs != {(m, h) for m in range(4, 8) for h in spec["steps"]}:
        raise ValueError("The rolling selection must cover five leads in four months")
    for g in groups:
        for b in g["branches"]:
            row = dict(month=g["month"], horizon=g["horizon"], **b)
            if b["branch"] in ("residual", "DLinear"):
                row["lambda_h"] = g["lambda_h"]
            if b["branch"] == "residual":
                row["gamma"] = g["gamma"]
            if key(row) in settings or row["seed"] not in spec["seeds"]:
                raise ValueError("Unexpected or duplicate branch seed")
            for name, grid in spec["parameter_grid"].items():
                if name in row and not any(math.isclose(row[name], x, abs_tol=1e-12) for x in grid):
                    raise ValueError(f"Out-of-grid {name} for {key(row)}")
            settings[key(row)] = row
    if len(settings) != 145:
        raise ValueError("Expected 145 main branch/seed rows")
    return settings


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--selected", type=Path, help="selected_params.csv produced by a private full fit")
    cli.add_argument("--strict", action="store_true", help="Fail on missing rows or any setting difference")
    args = cli.parse_args()
    expected = reference()
    print("Public selection grid OK: 20 month/lead groups, 145 branch/seed rows.")
    if args.selected is None:
        if args.strict:
            cli.error("--strict requires --selected")
        return
    obs = {}
    with args.selected.open(encoding='utf-8-sig', newline='') as fp:
        for b in csv.DictReader(fp):
            k = key(b)
            if k[0] == 3 or b.get("case", "main") != "main":
                continue
            if k in obs:
                raise ValueError("Duplicate selection " + str(k))
            obs[k] = b
    misses = set(expected) - set(obs)
    diff = []
    for k in sorted(set(expected) & set(obs)):
        for col in ('lambda_h', 'gamma', 'rho_g', 'rho_s', 'alpha', 'C_kW'):
            if col in expected[k] and (not obs[k].get(col) or
                    not math.isclose(float(obs[k][col]), float(expected[k][col]), abs_tol=1e-10)):
                diff.append((k, col, expected[k][col], obs[k].get(col)))
    print(f"Compared {len(expected)-len(misses)} rows, missing {len(misses)}, different fields {len(diff)}.")
    for key_, col, ref, actual in diff:
        print(key_, col, "reference", ref, "refit", actual)
    if args.strict and (misses or diff):
        raise SystemExit(1)


if __name__ == '__main__':
    main()

