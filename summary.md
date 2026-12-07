# Session summary, 2026-11-05 (branch `goal_sequencing`)

## Goal

Uniform random waypoint goals generalize too poorly. The new setup is a fixed track: 3 nominal
waypoints with truncated normal noise, starting from a fixed spawn, like the gate layout in
`crazyflow_drone_racing.toml`. That file uses uniform noise, not normal.

## What was built

**Track env** in [drone_track_env.py](chronosrl/environments/crazyflow/drone_track_env.py)
- `DroneTrackEnv(DroneEnv)` overrides only `sample_goals`:
  `nominal + std * truncated_normal(±clip)`. It asserts one nominal row per waypoint.
- We chose a subclass, not a wrapper. Goals are sampled inside `DroneEnv.step` during the
  autoreset, which a wrapper cannot hook into.
- `DroneEnv` got a `sample_goals(key)` method (uniform box) that `spawn` calls. It reads
  `goal.low/high` only when present.
- Registered as `crazyflow_track` in `ENVS`. Config: [crazyflow_track.toml](configs/crazyflow_track.toml).

**Config** in `crazyflow_track.toml`
- `nr_waypoints = 3`, `nominal` with 3 rows, `std = [0.1, 0.1, 0.05]`, `clip = 2.0`.
- Fixed spawn at `(-1.5, 0.75, 0.01)`, `max_speed = 0.0`.
- `goal_radius = 0.05` for training and relabeling, `eval_goal_radius = 0.1` for eval and rollout.

**Eval goal radius**
- Optional `[environment.task] eval_goal_radius`. `eval_config()` in
  [crazyflow/\_\_init\_\_.py](chronosrl/environments/crazyflow/__init__.py) applies it to the eval
  env in `create_env` and in `rollout.py`. Training and relabeling keep `goal_radius`.
- Why: the drone flies in the right direction, but the critic smooths the goal edge, so it passes
  the goals just outside 0.05 m.
- Goals pop earlier in eval. State the eval radius when reporting numbers.
- Old runs have no `eval_goal_radius` in their saved config, so their rollouts still use their
  `goal_radius`.

**Relabeling cleanup** in [relabeling.py](chronosrl/relabeling.py)
- Removed `waypoint_distance_power` (distance-weighted next-waypoint sampling) and
  `relabel_goal_radius`. Both keys are also gone from the position and track configs.
- What remains is plain SRL with goal sequences:
  - The future strategy draws K future steps and sorts them.
  - The number of remaining waypoints is random, padded with the last one.
  - The critic gets `[g1, …, g_{K-1} | g_K × goal_sequence_length]`, and the actor is evaluated with
    the same layout.
  - With `goal_sequence_length = 1` the critic sees exactly the env goals `[g1, g2, g3]`.

**Other fixes**
- Maze env: returns `(n, 1, 3)` goals and asserts `nr_waypoints == 1`. Removed the leftover
  `rest_speed` from the maze config.
- Fixed `DroneEnv` docstrings. Ruff-fixed and formatted `relabeling.py`, `trainer.py` and `rollout.py`.
- Verified: the track, maze and position envs all build and step; relabeling and crazyflie tests
  pass; short training runs on the track config complete.

## How to run

The shell's `PYTHONPATH` points into lsy_drone_racing, so unset it:

```bash
env -u PYTHONPATH pixi run -e crazyflow python experiments/experiment.py --config=configs/crazyflow_track.toml
env -u PYTHONPATH pixi run -e crazyflow python -m chronosrl.rollout --run runs/crazyflow_track/srl/
```

- Always pass `--run` to the rollout. The default `runs/srl/default` holds old runs whose configs
  predate the env layout, so they fail with `KeyError: 'task'`.
- Rollout flags: `--epoch N`, `--episodes`, `--no-render`, `--loop`, `--device gpu`.

## Training is poor: suspects, in the order to test

1. **Spawn height.** z = 0.01 is 1 cm above the termination plane (`bounds.low` z = 0), so any drop
   ends the episode. Untrained eval episodes lasted about 60 of 500 steps. Try spawning at
   z = 0.3–0.5, or lower the bound.
2. **Leg lengths.** Start → g1 is 2.17 m, g1 → g2 is 0.90 m, g2 → g3 is 2.34 m. In
   [waypoint_spacing_bottleneck.md](waypoint_spacing_bottleneck.md), pairs 2–4 m apart completed
   0% of the time. Add intermediate nominal points so every leg is ≤ 1 m.
3. **Spawning at waypoints** (training only). Spawn at the sampled g_k with the remaining goals
   `[g_{k+1}, …, pad]`. This puts data where eval needs it and makes legs completable one at a time.
   A code sketch is in the chat. Design points:
   - Keep about 50% start spawns.
   - Spawn at the sampled g_k, not the nominal point.
   - Give a small velocity (toward g_{k+1}).
   - The eval env must keep the fixed start: needs a training-only key like `spawn.goal_prob`.
   - `progress` can stay 0 in the training env, since only the eval metrics and rollout colours read it.

   This does not shorten long legs, so do 2 first.

## Still open

See [OPEN.md](OPEN.md):
- The maze env supports only one waypoint.
- `ruff format` would collapse the `u_maze` grid, which needs a `# fmt: skip` or acceptance.

Nothing from today is committed yet.
