"""Plot the state coverage the critic trains on around the first gate of a crazyflow_race run.

Reads the ``coverage/epoch_<N>.npz`` volumes the trainer saves every epoch: drone positions in
the first gate's frame, weighted by how often replay sampling draws them. For each chosen epoch
it plots a top view, a side view and the gate plane, and it prints, for every epoch, the share
of the weight crossing the gate plane that lies inside the opening.

python -m chronosrl.evaluation.crazyflow.drone_race_coverage --run <run dir>
python -m chronosrl.evaluation.crazyflow.drone_race_coverage --run <run dir> --epochs 10 40 80
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from jax.scipy.spatial.transform import Rotation
from matplotlib.colors import LogNorm
from matplotlib.patches import Rectangle

from chronosrl.environments.crazyflow.drone_race_env import DroneRaceEnv

HALF_OPENING = 0.2  # m, gate.xml: the collision boxes start here
HALF_OUTER = 0.36  # m, gate.xml: the collision boxes end here
PLANE = 0.05  # m, half thickness of the slab around the gate plane


def axes_m() -> list[np.ndarray]:
    """Voxel centres along the normal, sideways and up axes of the gate frame."""
    low, res = DroneRaceEnv.COVERAGE_LOW, DroneRaceEnv.COVERAGE_RESOLUTION
    return [low[i] + res * (np.arange(n) + 0.5) for i, n in enumerate(DroneRaceEnv.COVERAGE_SHAPE)]


def opening_share(counts: np.ndarray) -> float:
    """Share of the weight in the gate-plane slab that lies inside the opening."""
    x, y, z = axes_m()
    slab = counts[np.abs(x) < PLANE].sum(axis=0)  # (y, z)
    inside = (np.abs(y)[:, None] < HALF_OPENING) & (np.abs(z)[None, :] < HALF_OPENING)
    return float(slab[inside].sum() / max(slab.sum(), 1e-12))


def draw_gate(ax: plt.Axes, plane: bool) -> None:
    """Outline the opening and the outer frame, or the gate's extent in a top or side view."""
    if plane:
        for half, style in ((HALF_OPENING, "-"), (HALF_OUTER, "--")):
            ax.add_patch(
                Rectangle((-half, -half), 2 * half, 2 * half, fill=False, ls=style, ec="black")
            )
    else:
        ax.plot([0, 0], [-HALF_OUTER, -HALF_OPENING], color="black", lw=3)
        ax.plot([0, 0], [HALF_OPENING, HALF_OUTER], color="black", lw=3)


def nominal_spawn(run: Path) -> np.ndarray:
    """The platform spawn of the run in the nominal frame of the first gate in gate_order."""
    env = json.loads((run / "config.json").read_text())["environment"]
    gate = env["track"]["gates"][env["track"]["gate_order"][0] - 1]
    normal = np.asarray(Rotation.from_euler("xyz", np.array(gate["rpy"])).as_matrix())[:, 0]
    side = np.cross([0.0, 0.0, 1.0], normal)
    side = side / np.linalg.norm(side)
    spawn = (np.array(env["spawn"]["low"]) + np.array(env["spawn"]["high"])) / 2
    relative = spawn - np.array(gate["pos"])
    return np.array([relative @ axis for axis in (normal, side, np.cross(normal, side))])


def plot(run: Path, epochs: list[int], out: Path) -> None:
    """One row per epoch: top view, side view and the gate plane, on a shared log colour scale."""
    x, y, z = axes_m()
    spawn = nominal_spawn(run)
    volumes = [np.load(run / "coverage" / f"epoch_{e:03d}.npz")["counts"] for e in epochs]
    views = [(v.sum(axis=2), v.sum(axis=1), v[np.abs(x) < PLANE].sum(axis=0)) for v in volumes]
    positive = [w[w > 0] for row in views for w in row if np.any(w > 0)]
    norm = LogNorm(min(p.min() for p in positive), max(p.max() for p in positive))

    fig, axes = plt.subplots(
        len(epochs), 3, figsize=(16, 3.8 * len(epochs)), squeeze=False, layout="constrained"
    )
    for row, epoch, (top, side, plane), volume in zip(axes, epochs, views, volumes, strict=True):
        for ax, image, (h, v), (h_label, v_label), is_plane in (
            (row[0], top, (x, y), ("along normal [m]", "sideways [m]"), False),
            (row[1], side, (x, z), ("along normal [m]", "up [m]"), False),
            (row[2], plane, (y, z), ("sideways [m]", "up [m]"), True),
        ):
            mesh = ax.pcolormesh(h, v, image.T, norm=norm, cmap="viridis", shading="nearest")
            draw_gate(ax, is_plane)
            ax.set(xlabel=h_label, ylabel=v_label, aspect="equal")
        for ax, (h, v) in ((row[0], (0, 1)), (row[1], (0, 2))):
            ax.plot(spawn[h], spawn[v], "r*", ms=14, mec="white", label="platform spawn")
        row[1].axhline(spawn[2], color="white", ls=":", lw=1)  # the floor, at the platform height
        row[2].set(xlim=(-0.6, 0.6), ylim=(-0.6, 0.6))
        row[0].legend(loc="upper left", fontsize=8)
        row[0].set_title(f"epoch {epoch}: top view")
        row[1].set_title("side view")
        row[2].set_title(f"gate plane ±{PLANE} m: {opening_share(volume):.0%} in opening")
    fig.colorbar(mesh, ax=axes, shrink=0.6, label="sampling weight")
    fig.savefig(out, dpi=120, bbox_inches="tight")
    print(f"saved {out}")


def main() -> None:
    """Print the opening share per epoch and plot the chosen epochs."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--run", type=Path, required=True, help="Run directory with coverage/")
    parser.add_argument("--epochs", type=int, nargs="*", help="Defaults to 4 spread over the run")
    args = parser.parse_args()

    files = sorted((args.run / "coverage").glob("epoch_*.npz"))
    available = [int(f.stem.split("_")[1]) for f in files]
    assert available, f"no coverage volumes in {args.run / 'coverage'}"
    for epoch in available:
        counts = np.load(args.run / "coverage" / f"epoch_{epoch:03d}.npz")["counts"]
        print(
            f"epoch {epoch:3d}: {opening_share(counts):.1%} of the gate-plane weight in the opening"
        )
    epochs = args.epochs or sorted(
        {available[int(i)] for i in np.linspace(0, len(available) - 1, 4)}
    )
    plot(args.run, epochs, args.run / "coverage" / "gate1_coverage.png")


if __name__ == "__main__":
    main()
