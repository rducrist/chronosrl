# Open issues

## DroneMazeEnv supports only one waypoint

The maze `spawn` now returns `(n, 1, 3)` goals, so it runs with the `(n, K, 3)` base `step`, and
`__init__` asserts `nr_waypoints == 1`. Waypoint sequences in the maze need `spawn` to sample K goal
cells, and a check that the maze `policy_observation` and `observation` handle K goals.

## Formatting

`ruff format` would collapse the `u_maze` grid in
[maze_layouts.py](chronosrl/environments/maze_layouts.py) into one line. Keep the grid with
`# fmt: skip`, or accept the reformat.
