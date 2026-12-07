"""Plot crazyflow_race eval curves for one comparison of single-seed runs (seed 1000).

Each eval is the share of 100 platform flights with the mean policy that complete the track. The
raw evals are drawn faint and a centered moving average over `--window` evals on top.

- depth: all 4 gates as goal, network depth 8, 16 and 32.
- horizon: depth 16, the policy sees the next k = 1, 2 or 4 gates as goals.

pixi run -e crazyflow python -m chronosrl.evaluation.crazyflow.plot_race_runs --comparison depth
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

import wandb
from chronosrl.evaluation.crazyflow.plot_action_spaces import smooth

# Comparison -> {label: wandb run id}; the runs of a comparison differ only in what the label names
COMPARISONS = {
    "depth": {"depth 8": "h47xwg98", "depth 16": "7gtxvqwt", "depth 32": "uns0sh5w"},
    "horizon": {"k = 1": "tmhd3f1b", "k = 2": "19razi68", "k = 4": "7gtxvqwt"},
}
# The first three categorical slots of plot_action_spaces, in label order
COLORS = ["#2a78d6", "#eb6834", "#1baf7a"]


def fetch(project: str, run_id: str, metric: str) -> tuple[np.ndarray, np.ndarray]:
    """Return the env steps and values of ``metric`` at a run's evals."""
    rows = wandb.Api().run(f"{project}/{run_id}").scan_history(keys=["global_step", metric])
    # The train rows carry global_step too, with a None eval metric
    evals = [(row["global_step"], row[metric]) for row in rows if row[metric] is not None]
    steps, values = map(np.array, zip(*evals))
    return steps, values


def main():
    """Fetch the runs, print a summary per run and save the plot."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--comparison", required=True, choices=list(COMPARISONS))
    parser.add_argument("--metric", default="eval/sequence_completed")
    parser.add_argument("--project", default="rducristian-technical-university-of-munich/chronosrl")
    parser.add_argument(
        "--window", type=int, default=9, help="Evals per moving average, odd (1: no smoothing)"
    )
    parser.add_argument(
        "--out", type=Path, help="Default: plots/crazyflow/race_<comparison>_<metric>.pdf"
    )
    args = parser.parse_args()
    out = args.out or Path(
        f"plots/crazyflow/race_{args.comparison}_{args.metric.split('/')[-1]}.pdf"
    )

    fig, ax = plt.subplots(figsize=(5, 3.5))
    for (label, run_id), color in zip(COMPARISONS[args.comparison].items(), COLORS):
        steps, values = fetch(args.project, run_id, args.metric)
        print(
            f"{label}: {len(values)} evals, best {values.max():.2f}, "
            f"last 10 {values[-10:].mean():.2f}, mean {values.mean():.3f}",
            flush=True,
        )
        smoothed = np.array(list(smooth(dict(zip(steps, values)), args.window).values()))
        ax.plot(steps / 1e6, values, color=color, linewidth=1, alpha=0.25)
        ax.plot(steps / 1e6, smoothed, color=color, linewidth=2, label=label)

    ax.set_xlabel("Environment steps (M)")
    ax.set_ylabel(args.metric.split("/")[-1].replace("_", " ").capitalize())
    ax.set_ylim(0, 1)
    ax.grid(color="0.9")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, loc="upper left", title="1 seed each", title_fontsize=9)
    fig.tight_layout()
    fig.savefig(out)
    print(f"saved {out}", flush=True)


if __name__ == "__main__":
    main()
