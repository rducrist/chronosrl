"""Roll out saved policies: Crazyflow native viewer, pendulum animation or JaxGCRL HTML playback.

python -m chronosrl.rollout --run runs/crazyflow_position/srl
python -m chronosrl.rollout --ik --seed 0   # arm_binpick_hard with the IK controller
"""

import argparse
import json
import os
import pickle
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import jax
import jax.numpy as jnp
import numpy as np
import yaml

from chronosrl.environments import get_environment
from chronosrl.networks import Policy


# region Crazyflow
@dataclass
class Episode:
    """One rolled-out crazyflow episode in a single world."""

    # (sim data, goals (K, 3), goals reached, task) per step; the task is the race track, or {}
    frames: list[tuple[Any, np.ndarray, int, dict]]
    successes: list[float] = field(default_factory=list)
    errors: list[float] = field(default_factory=list)
    sequence_done: list[float] = field(default_factory=list)
    crashed: bool = False  # ended by termination rather than the episode_length truncation


def make_actor(
    env: Any, algorithm: dict[str, Any], params: Any
) -> Callable[[jax.Array], jax.Array]:
    """Return the deterministic policy: obs to a ``(1, chunk_length, action_size)`` chunk."""
    chunk_length = algorithm["action_chunk_length"]
    policy = Policy(env.action_size * chunk_length, algorithm["width"], algorithm["depth"])
    # Deterministic policy: tanh of the mean, a flat chunk of `chunk_length` actions.
    act = jax.jit(lambda obs: jnp.tanh(policy.apply(params, env.policy_observation(obs))[0]))
    return lambda obs: act(obs).reshape(1, chunk_length, env.action_size)


def run_episode(
    reset: Callable,
    step: Callable,
    act: Callable[[jax.Array], jax.Array],
    chunk_length: int,
    key: jax.Array,
    max_steps: int,
) -> Episode:
    """Spawn a single world from ``key`` and roll out one episode of at most ``max_steps``."""
    state = reset(key[None])
    goals = np.asarray(state.goal[0])  # (K, 3), the whole sequence before any goal is reached
    task = state.task  # constant over the episode
    episode = Episode(frames=[(state.data, goals, 0, task)])
    for index in range(max_steps):
        # Query the policy once per chunk and execute the chunk's actions open-loop.
        if index % chunk_length == 0:
            chunk = act(state.obs)
        state = step(state, chunk[:, index % chunk_length])
        episode.successes.append(float(state.metrics["success"][0]))
        episode.errors.append(float(state.metrics["goal_error"][0]))
        episode.sequence_done.append(float(state.metrics["sequence_done"][0]))
        if bool(state.done[0]):
            # Same-step autoreset returns a different episode: omit that frame.
            episode.crashed = not bool(state.info["truncation"][0])
            break
        episode.frames.append((state.data, goals, int(state.info["progress"][0]), task))
    return episode


def summarize(episodes: list[Episode]) -> dict[str, Any]:
    """Return the metrics of every episode and their means over all episodes."""
    per_episode = [
        {
            "spawn": np.asarray(episode.frames[0][0].states.pos[0, 0], float).round(3).tolist(),
            "goals": episode.frames[0][1].astype(float).round(3).tolist(),
            "steps": len(episode.successes),
            "time_at_goal": float(np.sum(episode.successes)),
            "goal_reached": bool(np.any(episode.successes)),
            "goal_error": float(np.mean(episode.errors)),
            "sequence_completed": bool(np.any(episode.sequence_done)),
            # sequence_done stays 1 from the step the last goal is reached to the episode end
            "time_to_complete": (
                len(episode.sequence_done) - float(np.sum(episode.sequence_done)) + 1.0
                if np.any(episode.sequence_done)
                else None
            ),
            "crashed": episode.crashed,
        }
        for episode in episodes
    ]
    names = ("steps", "time_at_goal", "goal_reached", "goal_error", "sequence_completed", "crashed")
    mean = {name: float(np.mean([metrics[name] for metrics in per_episode])) for name in names}
    # Over the completed episodes only
    times = [m["time_to_complete"] for m in per_episode if m["time_to_complete"] is not None]
    mean["time_to_complete"] = float(np.mean(times)) if times else None
    return {"mean": mean, "episodes": per_episode}


def play(
    env: Any, frames: list[tuple[Any, np.ndarray, int, dict]], dt: float, fps: float, loop: bool
) -> None:
    """Replay ``(sim data, goals, goals reached, task)`` frames, ``dt`` s apart, in the viewer."""
    import glfw
    import mujoco

    print(
        "Opening Crazyflow's native MuJoCo viewer "
        "(red = current goal, orange = later goals, green = reached).",
        flush=True,
    )
    # Maze envs: walls exist only as xy cells, drawn as boxes up to the ceiling of the bounds
    wall_xy = np.asarray(getattr(env, "wall_xy", np.zeros((0, 2))))
    cam_config = None
    if len(wall_xy):
        wall_height = float(env.bounds_high[2])
        wall_size = np.array([env.scaling / 2, env.scaling / 2, wall_height / 2])
        # Look down on the maze centre from far enough to see all of it
        rows, cols = env.walls.shape
        center = np.array([(rows - 1) * env.scaling / 2, (cols - 1) * env.scaling / 2, 0.0])
        cam_config = {
            "lookat": center,
            "distance": 1.2 * max(rows, cols) * env.scaling,
            "elevation": -60.0,
        }
    # Race envs: the gates and obstacles are mocap bodies, moved to each episode's track
    race = hasattr(env, "place_track")
    if race:
        # The lsy drone racing world view
        cam_config = {"lookat": np.zeros(3), "distance": 5.0, "azimuth": 180.0, "elevation": -25.0}
    frame_count = int(np.ceil((len(frames) - 1) * dt * fps)) + 1
    while True:
        started = time.perf_counter()
        for index in range(frame_count):
            viewer = env.sim.viewer
            if viewer is not None:
                window = viewer.viewer.window
                if window is None or glfw.window_should_close(window):
                    return
            data, goals, progress, task = frames[min(int(index / (fps * dt)), len(frames) - 1)]
            env.sim.data = data
            if race:
                # render syncs only the drone into mjx_data, the track stays where it is placed
                env.sim.mjx_data = env.place_track(env.sim.mjx_data, task)
            if viewer is not None:
                # The viewer clears markers after every render, so re-add the goals each frame.
                # Reached goals green, the current one red, the later ones faded orange
                for k, goal in enumerate(goals):
                    if k < progress:
                        rgba = [0.0, 1.0, 0.0, 0.3]
                    elif k == progress:
                        rgba = [1.0, 0.0, 0.0, 0.6]
                    else:
                        rgba = [1.0, 0.6, 0.0, 0.3]
                    viewer.viewer.add_marker(
                        type=mujoco.mjtGeom.mjGEOM_SPHERE,
                        pos=goal,
                        size=np.full(3, env.goal_radius),
                        rgba=np.array(rgba),
                        label=str(k + 1),
                    )
                for x, y in wall_xy:
                    viewer.viewer.add_marker(
                        type=mujoco.mjtGeom.mjGEOM_BOX,
                        pos=np.array([x, y, wall_size[2]]),
                        size=wall_size,
                        rgba=np.array([0.7, 0.5, 0.3, 0.5]),
                        label="",
                    )
            env.sim.render(world=0, cam_config=cam_config)
            time.sleep(max(0.0, started + (index + 1) / fps - time.perf_counter()))
        if not loop:
            break


def rollout_crazyflow(
    args: argparse.Namespace, run: Path, config: dict[str, Any], checkpoint: dict[str, Any]
) -> None:
    """Roll out ``args.episodes`` episodes from different spawns, save metrics and replay them.

    Every episode is reset from its own key, so the env's spawn sampling gives each one a new
    spawn and goal, and episode ``i`` gets the same spawn for the same ``args.seed``.

    Args:
        args: Parsed command-line arguments of `main`.
        run: Run directory containing `model.pkl`.
        config: Saved run config with "environment" and "algorithm" sections.
        checkpoint: Unpickled `model.pkl`; its "policy" entry holds the policy params.
    """
    from ml_collections import config_dict

    from chronosrl.environments.crazyflow import eval_config, make_env
    from chronosrl.environments.crazyflow.wrappers import Wrapper

    output = args.output or run / f"rollout{epoch_suffix(args)}_seed{args.seed}.json"
    if output.suffix != ".json":
        raise ValueError(
            "Crazyflow --output must be a .json metrics file; playback uses its native viewer"
        )
    env_config = config_dict.ConfigDict(config["environment"])
    env_config.device = args.device
    # Runs from before goal sequences have neither key, early goal sequence runs use nr_goals
    if "nr_waypoints" not in env_config.task:
        env_config.task.nr_waypoints = env_config.task.get("nr_goals", 1)
    # The wrappers the config enables set the action size the policy was trained with
    env = make_env(eval_config(env_config), nr_envs=1)
    if args.goal_cell is not None:
        # Only this cell as goal: spawn reads goal_xy when reset/step are traced
        maze = env
        while isinstance(maze, Wrapper):
            maze = maze.env
        maze.goal_xy = jnp.array([args.goal_cell], jnp.float32) * maze.scaling  # (1, 2)
    algorithm = config["algorithm"]
    act = make_actor(env, algorithm, checkpoint["policy"])
    reset, step = jax.jit(env.reset), jax.jit(env.step)
    print(
        f"Rolling out {run.name} ({env_config.name}) for {args.episodes} episodes, "
        f"seed {args.seed}, device {args.device}",
        flush=True,
    )
    try:
        keys = jax.random.split(jax.random.PRNGKey(args.seed), args.episodes)
        episodes = [
            run_episode(reset, step, act, algorithm["action_chunk_length"], key, args.steps)
            for key in keys
        ]
        metrics = {
            "run": str(run),
            "environment": env_config.name,
            "seed": args.seed,
            **summarize(episodes),
        }
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(metrics, indent=2) + "\n")
        print(json.dumps(metrics["mean"], indent=2), flush=True)
        print(f"Metrics: {output.resolve()}", flush=True)
        if not args.no_render:
            # Episodes play back to back
            frames = [frame for episode in episodes for frame in episode.frames]
            play(env, frames, 1.0 / env_config.freq, args.fps, args.loop)
    finally:
        env.sim.close()


def pendulum_frame(
    theta: float, goal: float, goal_radius: float, torque: float, step: int, success: bool
) -> np.ndarray:
    """Draw one pendulum frame: the goal tolerance wedge, the rod and the applied torque."""
    from PIL import Image, ImageDraw

    size, length = 400, 150
    center = np.array([size / 2, size / 2])
    image = Image.new("RGB", (size, size), "white")
    draw = ImageDraw.Draw(image)

    def tip(angle: float) -> tuple[float, float]:
        # theta = 0 is upright; image y points down
        return tuple(center + length * np.array([np.sin(angle), -np.cos(angle)]))

    # PIL angles run clockwise from 3 o'clock, so upright (theta = 0) is -90 degrees
    tolerance = np.degrees(2 * np.arcsin(goal_radius / 2))
    heading = np.degrees(goal) - 90
    box = [*(center - length - 20), *(center + length + 20)]
    draw.pieslice(box, heading - tolerance, heading + tolerance, fill=(255, 205, 205))
    draw.ellipse([*(np.array(tip(goal)) - 8), *(np.array(tip(goal)) + 8)], outline="red", width=3)
    draw.line([tuple(center), tip(theta)], fill="black", width=8)
    bob = np.array(tip(theta))
    draw.ellipse([*(bob - 14), *(bob + 14)], fill="green" if success else "royalblue")
    draw.ellipse([*(center - 6), *(center + 6)], fill="black")
    draw.text((10, 10), f"step {step}   torque {torque:+.2f}", fill="black")
    return np.asarray(image)


# region Pendulum
def rollout_pendulum(
    args: argparse.Namespace, run: Path, config: dict[str, Any], checkpoint: dict[str, Any]
) -> None:
    """Roll out a pendulum checkpoint for one episode and save metrics and a real-time animation.

    Args:
        args: Parsed command-line arguments of `main`.
        run: Run directory containing `model.pkl`.
        config: Saved run config with "environment" and "algorithm" sections.
        checkpoint: Unpickled `model.pkl`; its "policy" entry holds the policy params.
    """
    import imageio.v3 as iio
    from ml_collections import config_dict

    from chronosrl.environments.toy_examples.pendulum_env import PendulumEnv

    env_config = config_dict.ConfigDict(config["environment"])
    env = PendulumEnv(env_config, nr_envs=1)
    algorithm = config["algorithm"]
    chunk_length = algorithm["action_chunk_length"]
    policy = Policy(env.action_size * chunk_length, algorithm["width"], algorithm["depth"])
    params = checkpoint["policy"]
    reset, step = jax.jit(env.reset), jax.jit(env.step)
    # Deterministic policy: tanh of the mean, a flat chunk of `chunk_length` actions.
    act = jax.jit(lambda obs: jnp.tanh(policy.apply(params, env.policy_observation(obs))[0]))
    print(f"Rolling out {run.name} ({config['environment']['name']}), seed {args.seed}", flush=True)
    state = reset(jax.random.split(jax.random.PRNGKey(args.seed), 1))
    frames = []
    successes, errors = [], []
    ended = False
    for index in range(args.steps):
        if index % chunk_length == 0:
            chunk = act(state.obs).reshape(1, chunk_length, env.action_size)
        action = chunk[:, index % chunk_length]
        frames.append(
            pendulum_frame(
                float(state.theta[0]),
                float(state.goal[0]),
                env.goal_radius,
                float(action[0, 0]) * env_config.max_torque,
                index,
                bool(state.metrics["success"][0]),
            )
        )
        state = step(state, action)
        successes.append(float(state.metrics["success"][0]))
        errors.append(float(state.metrics["goal_error"][0]))
        if bool(state.done[0]):
            # Same-step autoreset returns a different episode: stop before drawing it.
            ended = True
            break
    output = args.output or run / f"rollout{epoch_suffix(args)}_seed{args.seed}.gif"
    if output.suffix not in (".gif", ".mp4"):
        raise ValueError("Pendulum --output must be a .gif or .mp4 animation")
    output.parent.mkdir(parents=True, exist_ok=True)
    # One frame per policy step, played back in real time
    if output.suffix == ".gif":
        iio.imwrite(output, np.stack(frames), duration=1000 * env_config.dt, loop=0)
    else:
        iio.imwrite(output, np.stack(frames), fps=1 / env_config.dt)
    metrics = {
        "run": str(run),
        "environment": config["environment"]["name"],
        "seed": args.seed,
        "steps": len(successes),
        "time_at_goal": float(np.sum(successes)),
        "goal_reached": bool(np.any(successes)),
        "goal_error": float(np.mean(errors)),
        "episode_ended": ended,
    }
    output.with_suffix(".json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps(metrics, indent=2), flush=True)
    print(f"Animation: {output.resolve()}", flush=True)


def epoch_suffix(args: argparse.Namespace) -> str:
    """Return `_epoch<N>` when a specific epoch is rolled out, so outputs don't overwrite."""
    return "" if args.epoch is None else f"_epoch{args.epoch:03d}"


def load_run(
    path: Path, epoch: int | None
) -> tuple[Path, dict[str, Any], Any, dict[str, Any] | None]:
    """Find a run directory and load its config and checkpoint.

    Config sources: the original SRL args.pkl (if there is no config.json), the runner's
    config.json, or as a last resort the matching wandb config.yaml.

    Args:
        path: Run directory, or a parent whose last run (by name) with a model.pkl is used.
        epoch: Load checkpoints/epoch_<N>.pkl instead of the latest model.pkl.

    Returns:
        The run directory, its config with "environment" and "algorithm" sections, the unpickled
        checkpoint and the original SRL config (None for native runs).
    """
    run = path.resolve()
    if not (run / "model.pkl").exists():
        candidates = sorted(run.glob("*/model.pkl"), key=lambda p: p.parent.name)
        if not candidates:
            raise FileNotFoundError(f"No model.pkl found in {run}")
        run = candidates[-1].parent
    config_path = run / "config.json"
    original_config = None
    if (run / "args.pkl").exists() and not config_path.exists():
        try:
            from omegaconf import OmegaConf
        except ImportError as error:
            raise ImportError(
                "Reading args.pkl requires omegaconf in the benchmark environment"
            ) from error
        with (run / "args.pkl").open("rb") as file:
            original_config = OmegaConf.to_container(pickle.load(file), resolve=True)
        architecture = original_config["architecture"]
        config = {
            "environment": {"name": original_config["env"]["env_id"]},
            "algorithm": {
                "width": architecture["actor_network_width"],
                "depth": architecture["actor_network_depth"],
                "action_chunk_length": 1,
            },
        }
    elif config_path.exists():
        config = json.loads(config_path.read_text())
    else:
        config = None
        for config_file in sorted(Path("wandb").glob("run-*-*/files/config.yaml")):
            saved = yaml.safe_load(config_file.read_text())
            runner = saved.get("runner", {}).get("value", {})
            if str(runner.get("run_name")) == run.name:
                config = {
                    key: saved[key]["value"] for key in ("algorithm", "environment", "runner")
                }
                break
        if config is None:
            raise FileNotFoundError(
                f"No saved config for {run}; expected config.json or matching wandb config"
            )
    checkpoint_path = run / "model.pkl"
    if epoch is not None:
        checkpoint_path = run / "checkpoints" / f"epoch_{epoch:03d}.pkl"
        if not checkpoint_path.exists():
            raise FileNotFoundError(f"No checkpoint for epoch {epoch}: {checkpoint_path}")
    with checkpoint_path.open("rb") as file:
        checkpoint = pickle.load(file)
    return run, config, checkpoint, original_config


def main():
    """Parse arguments, load the run's config and checkpoint, and roll out the policy."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=Path("runs/srl/default"))
    parser.add_argument("--environment", help="Override the saved environment name")
    parser.add_argument(
        "--epoch", type=int, help="Load checkpoints/epoch_<N>.pkl instead of the latest model.pkl"
    )
    parser.add_argument("--seed", type=int, default=1000)
    parser.add_argument(
        "--steps", type=int, default=1000, help="Max policy steps (per episode for Crazyflow)"
    )
    parser.add_argument(
        "--episodes", type=int, default=10, help="Crazyflow: episodes, each from a new spawn"
    )
    parser.add_argument("--fps", type=float, default=60, help="Playback frames per second")
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--device", choices=("cpu", "gpu"), default="cpu", help="Crazyflow rollout device"
    )
    parser.add_argument(
        "--no-render",
        action="store_true",
        help="Crazyflow: compute metrics without opening a window",
    )
    parser.add_argument(
        "--loop", action="store_true", help="Crazyflow: repeat playback until the window is closed"
    )
    parser.add_argument(
        "--goal-cell",
        type=int,
        nargs=2,
        metavar=("I", "J"),
        help="Crazyflow maze: always use this (row, col) cell as the goal",
    )
    parser.add_argument(
        "--source-repo",
        type=Path,
        default=Path(__file__).resolve().parents[2] / "survival-reinforcement-learning",
        help="Original SRL repository (needed for args.pkl checkpoints)",
    )
    parser.add_argument(
        "--ik",
        action="store_true",
        help="arm_binpick_hard: roll out the IK controller instead of a checkpoint (env: --config)",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/arm_binpick_hard.toml"),
        help="--ik: experiment config whose [environment] section builds the env",
    )
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("--steps must be positive")
    if args.episodes < 1:
        parser.error("--episodes must be positive")
    if not np.isfinite(args.fps) or args.fps <= 0:
        parser.error("--fps must be finite and positive")
    if args.ik:
        rollout_ik(args)
        return
    try:
        run, config, checkpoint, original_config = load_run(args.run, args.epoch)
    except (FileNotFoundError, ImportError) as error:
        parser.error(str(error))
    name = args.environment or config["environment"]["name"]
    if name.startswith("go2"):
        parser.error("This viewer currently supports JaxGCRL environments only")
    algorithm = config["algorithm"]
    chunk_length = algorithm["action_chunk_length"]
    if name.startswith("crazyflow_"):
        from chronosrl.environments.crazyflow import ENVS

        if name not in ENVS or original_config is not None:
            parser.error(f"Crazyflow playback requires a native checkpoint of one of {list(ENVS)}")
        rollout_crazyflow(args, run, config, checkpoint)
        return
    if name.startswith("pendulum_"):
        if original_config is not None:
            parser.error("Pendulum playback requires a native pendulum checkpoint")
        rollout_pendulum(args, run, config, checkpoint)
        return
    # Apply the project's Brax/MuJoCo compatibility setup for benchmark checkpoints.
    environment_module = get_environment(name)
    if original_config is not None:
        source_repo = args.source_repo.resolve()
        if not (source_repo / "srl/utils/actors.py").exists():
            parser.error("Specify --source-repo pointing to the original SRL repository")
        sys.path.insert(0, str(source_repo))
        from flax import linen as nn
        from srl.envs import make_env
        from srl.utils.actors import Actor

        architecture = original_config["architecture"]
        activation_name = architecture["activation"].lower()
        if activation_name not in ("swish", "silu", "relu", "gelu", "elu"):
            parser.error(f"Unsupported original actor activation: {activation_name}")
        env, _, _, _ = make_env(name)
        policy = Actor(
            env.action_size,
            algorithm["width"],
            algorithm["depth"],
            bool(architecture["use_residuals"]),
            getattr(nn, activation_name),
        )
        if not isinstance(checkpoint, (tuple, list)) or len(checkpoint) != 3:
            parser.error("Original SRL checkpoint must contain (alpha, actor, critic)")
        params = checkpoint[1]

        def policy_observation(obs: jax.Array) -> jax.Array:
            return obs

    else:
        from ml_collections import config_dict

        env_config = environment_module.eval_config(config_dict.ConfigDict(config["environment"]))
        env = environment_module.TASKS[name](env_config)
        policy = Policy(env.action_size * chunk_length, algorithm["width"], algorithm["depth"])
        params = checkpoint["policy"]
        policy_observation = env.policy_observation
    act = jax.jit(lambda obs: jnp.tanh(policy.apply(params, policy_observation(obs))[0]))
    output = args.output or run / f"rollout{epoch_suffix(args)}_seed{args.seed}.html"
    rollout_jaxgcrl(args, env, name, act, chunk_length, str(run), output)


# region JaxGCRL
def rollout_jaxgcrl(
    args: argparse.Namespace,
    env: Any,
    name: str,
    act: Callable[[jax.Array], jax.Array],
    chunk_length: int,
    label: str,
    output: Path,
) -> None:
    """Roll out one JaxGCRL episode with ``act`` (obs to a flat action chunk), save HTML playback.

    Args:
        args: Parsed command-line arguments of `main`.
        env: Unbatched JaxGCRL env.
        name: Environment name, saved with the metrics.
        act: Deterministic policy, obs to a flat chunk of ``chunk_length`` actions.
        chunk_length: Actions per policy query, executed open-loop.
        label: What is rolled out (run directory or controller), saved with the metrics.
        output: HTML viewer path; the metrics go next to it as .json.
    """
    from brax.io import html

    reset = jax.jit(env.reset)
    step = jax.jit(env.step)
    print(f"Rolling out {label} ({name}), seed {args.seed}", flush=True)
    state = reset(jax.random.PRNGKey(args.seed))
    states = [jax.device_get(state.pipeline_state)]
    successes = []
    for index in range(args.steps):
        if index % chunk_length == 0:
            chunk = act(state.obs).reshape(chunk_length, env.action_size)
        state = step(state, chunk[index % chunk_length])
        states.append(jax.device_get(state.pipeline_state))
        successes.append(float(state.metrics["success"]))
        if bool(state.done):
            break
    output.parent.mkdir(parents=True, exist_ok=True)
    # The viewer uses the system timestep as the interval between saved rollout frames:
    # system.dt in brax 0.10, system.opt.timestep in brax >= 0.14 (System is an mjx.Model).
    # Frames are env steps, so env.dt plays them back in real time.
    system = jax.device_get(env.sys)
    if hasattr(system, "dt"):
        viewer_sys = system.replace(dt=float(env.dt))
    else:
        viewer_sys = system.replace(opt=system.opt.replace(timestep=float(env.dt)))
    output.write_text(html.render(viewer_sys, states, height="100vh", colab=False))
    metrics = {
        "run": label,
        "environment": name,
        "seed": args.seed,
        "steps": len(successes),
        "time_at_goal": float(np.sum(successes)),
        "goal_reached": bool(np.any(successes)),
    }
    output.with_suffix(".json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps(metrics, indent=2))
    print(f"Viewer: {output.resolve()}")


def rollout_ik(args: argparse.Namespace) -> None:
    """Roll out the deterministic IK controller on arm_binpick_hard, env from ``args.config``."""
    import tomllib

    from ml_collections import config_dict

    from chronosrl.environments import jaxgcrl
    from chronosrl.environments.jaxgcrl.manipulation.ik_controller import make_controller

    with args.config.open("rb") as file:
        env_config = config_dict.ConfigDict(tomllib.load(file)["environment"])
    if env_config.name != "arm_binpick_hard":
        raise ValueError(f"The IK controller drives arm_binpick_hard, not {env_config.name}")
    env = jaxgcrl.TASKS[env_config.name](jaxgcrl.eval_config(env_config))
    act = jax.jit(make_controller(env))
    output = args.output or Path("runs/ik_controller") / f"rollout_seed{args.seed}.html"
    rollout_jaxgcrl(args, env, env_config.name, act, 1, "ik_controller", output)


if __name__ == "__main__":
    main()
