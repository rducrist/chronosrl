"""Plot an eval metric of a seed sweep as the mean over seeds with a ±1 std band.

The metric is parsed from the `epoch ... | eval/<metric> <value>` lines of the run logs.

pixi run python -m chronosrl.evaluation.manipulation.plot_seed_sweep
"""

import argparse
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def parse(log: Path, metric: str) -> dict[int, float]:
    """Return {global_step: value} of ``metric`` from the eval lines of ``log``."""
    pattern = re.compile(rf"\| step\s+(\d+) \|.*\| {re.escape(metric)} ([-\d.e]+)")
    curve = {}
    for line in log.read_text().splitlines():
        if line.startswith("epoch") and (match := pattern.search(line)):
            curve[int(match[1])] = float(match[2])
    return curve


def main():
    """Parse the logs, print the final evals and save the plot."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--logs", default="runs/logs/oldgains-noterm-s*.log", help="Glob of logs")
    parser.add_argument("--metric", default="eval/goal_reached", help="e.g. eval/time_at_goal")
    parser.add_argument(
        "--out", type=Path, default=Path("plots/manipulation/oldgains_noterm_goal_reached.pdf")
    )
    args = parser.parse_args()

    logs = sorted(Path().glob(args.logs))
    curves = {log.stem: parse(log, args.metric) for log in logs}
    # Only the steps every seed evaluated, so the mean is over the same seeds everywhere
    steps = np.array(sorted(set.intersection(*(set(curve) for curve in curves.values()))))
    values = np.array([[curve[step] for step in steps] for curve in curves.values()])
    mean, std = values.mean(0), values.std(0)

    for name, row in zip(curves, values):
        print(f"{name}: final {row[-1]:.3f}")
    print(f"mean ± std over {len(curves)} seeds: {mean[-1]:.3f} ± {std[-1]:.3f}")

    color = "#2a78d6"
    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.fill_between(steps, mean - std, mean + std, color=color, alpha=0.2, lw=0, label="±1 std")
    ax.plot(steps, mean, color=color, lw=2, label=f"mean over {len(curves)} seeds")
    ax.set_xlabel("environment steps")
    ax.set_ylabel(args.metric)
    ax.grid(alpha=0.3)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig(args.out)
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
