"""Generate a fully artificial 50-day example on a 15-minute clock.

The fixed seed controls independent integer innovations. All coefficients are
illustrative. The code has no input data files, learned weights or downloads.
"""

import argparse
from datetime import datetime, timedelta
from pathlib import Path
from random import Random

SAMPLE = Path(__file__).resolve().parents[1] / "data" / "sample_synthetic_data.csv"


def peak(slot, center, width):
    return max(0, width - abs(slot - center))


def sample_csv():
    """Return deterministic, balanced rows in kW with LF terminators."""
    start = datetime(2022, 5, 18)
    rng = Random(3407)
    lines = ["datetime,pv,p1,p2,p3,wind,total"]
    breeze = 30
    for i in range(50 * 96):
        day, slot = divmod(i, 96)
        now = start + timedelta(minutes=15 * i)
        demand = 610 + 5 * peak(slot, 35, 15) + 8 * peak(slot, 75, 18)
        demand += 45 * (now.weekday() >= 5) + 6 * (day % 9) + rng.randint(-12, 12)
        sun = peak(slot, 48, 23) * (7 + day % 4)
        breeze = max(10, min(125, breeze + rng.randint(-6, 6)))
        net = demand - sun - breeze
        p3 = net // 8 if slot > 60 else 0
        p1 = (net - p3) * (45 if day % 3 == 0 else 64) // 100
        p2 = net - p1 - p3
        lines.append(f"{now:%Y-%m-%d %H:%M:%S},{sun},{p1},{p2},{p3},{breeze},{demand}")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument("--output", type=Path, default=SAMPLE)
    path = arg.parse_args().output
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(sample_csv().encode("ascii"))
    print("Saved 4,800 synthetic quarter-hour records.")
