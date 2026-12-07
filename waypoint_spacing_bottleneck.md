# Waypoint spacing bottleneck (crazyflow_position, 2026-11-04)

Run `20261104-112544_srl_s1000_goal-sequencing_velocity`: SRL, 2 waypoints, tail goal with
`goal_sequence_length = 10`, `goal_radius = 0.1`. Eval stalled at about 0.3–0.5
`sequence_completed` from epoch ~80, and the training metrics were flat
(`labels/reached` 0.912, `hazard_loss` 2.04, `q_value` ≈ −320).

## Failures are decided before the first waypoint

200 rollout episodes of the latest checkpoint (deterministic policy, 500 steps):

- Completed 43.5%, reached any waypoint 45%, crashed 31%.
- Every crash happens before the first waypoint is reached (median crash at step 172).
- Once g1 is reached, the sequence is almost always completed. The observation is then
  `[g2, g2]`, with zero spacing.

## Success depends on the spacing |g2 − g1|, not on the spawn distance

| \|g2 − g1\| | episodes | completed | crashed |
|---|---|---|---|
| 0–0.5 m | 19 | 95% | 0% |
| 0.5–1 m | 71 | 61% | 8% |
| 1–1.5 m | 65 | 32% | 29% |
| 1.5–2 m | 34 | 15% | 79% |
| 2–4 m | 11 | 0% | 91% |

The spawn-to-g1 distance shows no trend (39–56% completed in every bin), and neither does the
goal height (40–45%).

## Hindsight relabeling under-samples wide spacings

Spacing of the relabeled `[g1, g2]` the policy trains on, for samples with both waypoints left
(128 envs × 1000 steps of this policy), against the goal pairs the env samples at reset:

| \|g2 − g1\| | relabeled | env goals |
|---|---|---|
| 0–0.5 m | 45.7% | 9.4% |
| 0.5–1 m | 24.9% | 27.3% |
| 1–1.5 m | 15.2% | 41.4% |
| 1.5–2 m | 7.8% | 18.0% |
| 2–4 m | 6.1% | 3.9% |
| median | 0.57 m | 1.15 m |

59% of env goal pairs are 1–2 m apart, against 23% of the training pairs. Training is
concentrated where the policy already succeeds and is thin where it fails.

## Cause

Both relabeled waypoints are drawn from one stretch of the drone's own trajectory and then
sorted. That trajectory includes a lot of hovering (about 64 of 500 steps at the goal) and slow
approaches, so the two points are usually close. The policy fails on wide pairs, so it rarely
flies them, and the data never widens on its own.

## Options

1. Relabeling: sample g2 farther from g1, weighted by its distance from g1 or by a larger time gap.
2. Weight each relabeled sample by (env share / relabeled share) of its spacing bin. This
   targets the eval distribution, but the weights get noisy for rare wide pairs.
3. Curriculum: cap |g2 − g1| at reset and widen it as success improves.
