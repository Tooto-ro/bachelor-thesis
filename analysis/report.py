"""
analysis/report.py — one command, everything: all stats tables (terminal +
analysis/report.txt) and all figures (analysis/plots/<dataset>/).

Usage:  python analysis/report.py
"""

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))

from analysis import stats
from analysis import plots

if __name__ == "__main__":
    for fn in [stats.clean_results, stats.search_cost, stats.inference_stats,
               stats.co2, stats.ablation_deltas]:
        fn()
    stats.OUT.write_text("\n".join(stats._lines), encoding="utf-8")
    print(f"\nSaved: {stats.OUT}\n")

    for name, fn in plots.FIGURES.items():
        print(f"\n-- {name} " + "-" * 50)
        fn()
    print(f"\nAll figures in {plots.PLOT_ROOT}/")