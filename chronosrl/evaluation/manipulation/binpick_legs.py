"""Count how far binpick checkpoints get through the legs of a pick: reach, close, lift, place.

Rolls out the mean policy from fresh spawns and reports, per checkpoint, the share of episodes in
which each event happens at least once:

- reached:      the grasp point (finger pad centre) comes within --near of the cube
- closed_near:  the gripper command is "close" while the grasp point is near the cube
- held_lift:    the cube is above its spawn by --lift while closed and near
- free_lift:    the cube is above its spawn by --lift while the grasp point is not near: a kick,
                throw or bounce
- sustained:    the cube stays above its spawn by --lift for --hold-steps steps in a row. A thrown
                cube comes down within about 7 steps (0.35 s for a 15 cm rise), so this separates
                carrying from throwing without relying on the --near threshold
- at_target:    the cube is within the eval goal radius of the target, held or not
- held_target:  the cube is at the target while closed and near: carried there
- success:      the run's own eval success, all its waypoints in order and the last one reached

Each episode also gets a failure stage: the first of reached, closed_near, sustained and at_target
that never happens, or "placed". The scores are comparable across runs because every run is
scored on the same events and spawns.

The script supports the three goal layouts trained so far, inferred from the policy's input size:
- 20: cube-only goal, final goal only (K = 1), old observation layout
- 23: cube-only goals [lift, place] (K = 2), old layout; lift height from the run config
- 29: [cube, grasp point] goals [reach, place] (K = 2), the current env layout
Physics run on the current env; the grasp site in the XML has no mass, so old runs see the same
dynamics they were trained on.

python -m chronosrl.evaluation.manipulation.binpick_legs --run <run dir> [<run dir> ...]
python -m chronosrl.evaluation.manipulation.binpick_legs --run <run dir> --epoch 50 100 150
"""

import argparse
import json
import os
from collections.abc import Callable
from pathlib import Path
from typing import Any

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import jax
import jax.numpy as jnp
import numpy as np
from ml_collections import config_dict

from chronosrl.environments.jaxgcrl.manipulation.arm_binpick_hard import ArmBinpickHard
from chronosrl.networks import Policy
from chronosrl.rollout import load_run

LAYOUTS = {20: "cube_k1", 23: "cube_lift", 29: "extended"}
STAGES = ("reached", "closed_near", "sustained", "at_target")


def policy_input_size(params: Any) -> int:
    """Observation size the policy was trained on, read from the first layer's kernel."""
    sizes = {leaf.shape[0] for leaf in jax.tree.leaves(params) if leaf.ndim == 2}
    matches = sizes & set(LAYOUTS)
    if len(matches) != 1:
        raise ValueError(f"Cannot infer the goal layout from kernel input sizes {sorted(sizes)}")
    return matches.pop()


def make_rollout(
    env: ArmBinpickHard, layout: str, run_config: dict, params: Any, policy: Policy
) -> Callable[[jax.Array], dict[str, jax.Array]]:
    """Jitted (keys) -> per-step signals of one mean-policy episode per key."""
    env_config = run_config["environment"]
    radius = env_config["task"]["eval_goal_radius"]
    lift_height = env_config["task"].get("lift_height", 0.0)
    delta = env_config["action"]["delta"]
    episode_length = env_config["episode_length"]

    def initial_goal(pipeline_state: Any, extended_goal: jax.Array) -> jax.Array:
        """The run's own waypoints for this spawn and target."""
        cube, target = pipeline_state.q[:3], extended_goal[1, :3]
        if layout == "cube_k1":
            return target[None]
        if layout == "cube_lift":
            return jnp.stack([cube.at[2].add(lift_height), target])
        return extended_goal

    def achieved(pipeline_state: Any) -> jax.Array:
        cube = pipeline_state.q[:3]
        if layout == "extended":
            return jnp.concatenate([cube, pipeline_state.site_xpos[0]])
        return cube

    def observation(pipeline_state: Any, goal: jax.Array) -> jax.Array:
        if layout == "extended":
            return env._get_obs(pipeline_state, goal)
        # Old layout: [cube, joints, link7 position, link7 velocity, finger distance, goals]
        fingers = pipeline_state.x.pos[10] - pipeline_state.x.pos[9]
        return jnp.concatenate(
            [
                pipeline_state.q[:3],
                pipeline_state.q[14:21],
                pipeline_state.x.pos[8],
                pipeline_state.xd.vel[8],
                jnp.linalg.norm(fingers)[None],
                goal.reshape(-1),
            ]
        )

    def episode(key: jax.Array) -> dict[str, jax.Array]:
        start = env.reset(key)
        pipeline_state = start.pipeline_state
        goal = initial_goal(pipeline_state, start.info["goal"])
        nr_waypoints = goal.shape[0]

        def step(carry: tuple, _: None) -> tuple[tuple, dict[str, jax.Array]]:
            pipeline_state, goal, progress = carry
            mean, _ = policy.apply(params, observation(pipeline_state, goal))
            action = jnp.tanh(mean)
            ctrl = env._convert_action_to_actuator_input_joint_angle(
                action, env._get_arm_angles(pipeline_state), delta_control=delta
            )
            pipeline_state = env.pipeline_step(pipeline_state, ctrl)
            passed = (jnp.linalg.norm(achieved(pipeline_state) - goal[0]) < radius) & (
                progress < nr_waypoints
            )
            goal = jnp.where(passed, jnp.concatenate([goal[1:], goal[-1:]]), goal)
            progress = progress + passed
            signals = {
                "cube": pipeline_state.q[:3],
                "grasp": pipeline_state.site_xpos[0],
                "closed": action[-1] > 0,
                "sequence_done": progress >= nr_waypoints,
            }
            return (pipeline_state, goal, progress), signals

        _, signals = jax.lax.scan(
            step, (pipeline_state, goal, jnp.zeros((), jnp.int32)), None, length=episode_length
        )
        return {**signals, "spawn": pipeline_state.q[:3], "target": start.info["goal"][1, :3]}

    return jax.jit(jax.vmap(episode))


def score(
    signals: dict[str, np.ndarray], radius: float, near: float, lift: float, hold_steps: int
) -> dict:
    """Per-episode events and failure stages, reduced to shares over the episodes."""
    cube, grasp = signals["cube"], signals["grasp"]  # (N, T, 3)
    spawn, target = signals["spawn"][:, None], signals["target"][:, None]  # (N, 1, 3)
    is_near = np.linalg.norm(grasp - cube, axis=-1) < near
    held = is_near & signals["closed"]
    lifted = cube[..., 2] > spawn[..., 2] + lift
    at_target = np.linalg.norm(cube - target, axis=-1) < radius
    # Longest run of consecutive lifted steps per episode
    stretch, longest = np.zeros(len(cube), dtype=int), np.zeros(len(cube), dtype=int)
    for t in range(lifted.shape[1]):
        stretch = np.where(lifted[:, t], stretch + 1, 0)
        longest = np.maximum(longest, stretch)
    events = {
        "reached": is_near.any(1),
        "closed_near": held.any(1),
        "held_lift": (lifted & held).any(1),
        "free_lift": (lifted & ~is_near).any(1),
        "sustained": longest >= hold_steps,
        "at_target": at_target.any(1),
        "held_target": (at_target & held).any(1),
        "success": (at_target & signals["sequence_done"]).any(1),
    }
    stage = np.full(len(cube), "placed", dtype=object)
    for name in reversed(STAGES):
        stage = np.where(events[name], stage, name)
    first = {
        name: float(np.median(np.argmax(event, axis=1)[event.any(1)])) if event.any() else None
        for name, event in (
            ("reached", is_near),
            ("closed_near", held),
            ("held_lift", lifted & held),
        )
    }
    return {
        "events": {name: float(value.mean()) for name, value in events.items()},
        "failure_stage": {name: float(np.mean(stage == name)) for name in (*STAGES, "placed")},
        "median_first_step": first,
        "max_cube_rise": float(np.median((cube[..., 2] - spawn[..., 2]).max(1))),
        "longest_lift_steps": float(np.median(longest[longest > 0])) if longest.any() else 0.0,
    }


def main() -> None:
    """Score the requested checkpoints and print one row per checkpoint."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--run", type=Path, nargs="+", required=True, help="Run directories")
    parser.add_argument("--epoch", type=int, nargs="*", help="Checkpoint epochs (default: latest)")
    parser.add_argument("--episodes", type=int, default=256)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--near", type=float, default=0.03, help="m, grasp point to cube")
    parser.add_argument("--lift", type=float, default=0.03, help="m, cube rise above its spawn")
    parser.add_argument("--hold-steps", type=int, default=10, help="steps lifted in a row")
    args = parser.parse_args()

    results = []
    for path in args.run:
        for epoch in args.epoch or [None]:
            run, run_config, checkpoint, _ = load_run(path, epoch)
            if run_config["runner"].get("action_chunk_length", 1) != 1:
                raise ValueError("Action chunks are not supported")
            params = checkpoint["policy"]
            layout = LAYOUTS[policy_input_size(params)]

            env_config = config_dict.ConfigDict(run_config["environment"])
            env_config.nr_envs = env_config.nr_eval_envs = args.episodes  # Warp contact buffer
            env = ArmBinpickHard(env_config)
            algorithm = run_config["algorithm"]
            policy = Policy(env.action_size, algorithm["width"], algorithm["depth"])
            rollout = make_rollout(env, layout, run_config, params, policy)

            keys = jax.random.split(jax.random.PRNGKey(args.seed), args.episodes)
            signals = jax.device_get(rollout(keys))
            radius = run_config["environment"]["task"]["eval_goal_radius"]
            result = {
                "run": run.name,
                "epoch": epoch if epoch is not None else "latest",
                "layout": layout,
                **score(signals, radius, args.near, args.lift, args.hold_steps),
            }
            results.append(result)
            suffix = "" if epoch is None else f"_epoch{epoch:03d}"
            (run / f"legs{suffix}.json").write_text(json.dumps(result, indent=2) + "\n")

    columns = (
        "reached",
        "closed_near",
        "held_lift",
        "free_lift",
        "sustained",
        "at_target",
        "held_target",
    )
    header = f"{'run':<46} {'epoch':>6} {'layout':>10} " + " ".join(f"{c:>11}" for c in columns)
    print(header + f" {'success':>8} {'lift_steps':>10}")
    for result in results:
        events = result["events"]
        print(
            f"{result['run']:<46} {result['epoch']!s:>6} {result['layout']:>10} "
            + " ".join(f"{events[c]:>11.2f}" for c in columns)
            + f" {events['success']:>8.2f} {result['longest_lift_steps']:>10.0f}"
        )
    print("\nFailure stage (first leg never reached):")
    for result in results:
        stages = "  ".join(f"{k} {v:.2f}" for k, v in result["failure_stage"].items())
        print(f"  {result['run']} [{result['epoch']}]: {stages}")


if __name__ == "__main__":
    main()
