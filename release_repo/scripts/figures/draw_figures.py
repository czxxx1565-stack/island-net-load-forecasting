"""Rebuild the paper figures from public aggregate scores or private interval output."""
import argparse
from pathlib import Path
import style
from architecture import architecture
from comparisons import baseline, ablation, window, training, rolling
from diagnostic_views import intervals, diagnostics

FUNCTIONS = [architecture, baseline, ablation, window, training, rolling, intervals, diagnostics]
if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("numbers", nargs="*", type=int, help="Default: the seven public figures, excluding Figure 7.")
    p.add_argument("--input", type=Path, default=style.INPUT, help="Private directory of conformal scores and intervals")
    p.add_argument("--output", type=Path, default=style.OUT)
    p.add_argument("--preview", action="store_true", help="Fast PNG previews only")
    args = p.parse_args()
    if not __debug__:
        raise RuntimeError("Run without -O so the data checks are active.")
    style.INPUT = args.input
    style.OUT = args.output
    style.WORK = args.output / "preview"
    for n in args.numbers or (1, 2, 3, 4, 5, 6, 8):
        if n not in range(1, 9):
            p.error("Figure numbers must be 1 through 8.")
        if n == 7 and not (style.INPUT / "conformal_points.csv.gz").exists():
            p.error("Run conformal_intervals.py on authorized June and July test forecasts before drawing Figure 7.")
        style.export(n, FUNCTIONS[n-1](), args.preview)
