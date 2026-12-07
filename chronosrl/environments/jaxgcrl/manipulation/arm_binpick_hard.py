"""Binpick-Hard: Lift a cube from the blue bin, then move it to a random location in the red bin.

- Observation space: 18-dim obs + one 3D cube-position goal.
- Action space:      5-dim, each element in [-1, 1], corresponding to target angles for joints
                     1, 2, 4, 6, and finger closedness.

See _get_obs() and ArmEnvs._convert_action() for details.
"""

import jax
from brax import base
from brax.envs.base import State
from jax import numpy as jnp

from chronosrl.environments.jaxgcrl.manipulation.arm_envs import ArmEnvs, asset_path


class ArmBinpickHard(ArmEnvs):
    """Binpick-hard task: move the cube from the blue bin to a goal in the red bin."""

    def _get_xml_path(self) -> str:
        return asset_path("panda_binpick_hard.xml")

    @property
    def action_size(self) -> int:
        """5-dim action: target angles for joints 1, 2, 4, 6 and finger closedness."""
        return 5  # Override default (actuator count)

    # See ArmEnvs._set_environment_attributes for descriptions of attributes
    def _set_environment_attributes(self):
        self.env_name = "arm_binpick_hard"
        self.episode_length = self.config.episode_length

        self.goal_indices = (0, 3)  # Cube position
        self.goal_radius = self.config.task.goal_radius  # Cube position
        self.state_dim = 19
        self.nr_waypoints = 1
        self.latch_radius = self.config.task.latch_radius
        self.drop_radius = self.config.task.drop_radius
        self.drop_termination = self.config.task.get("drop_termination", True)
        self.airborne_termination = self.config.task.get("airborne_termination", False)
        self.airborne_height = self.config.task.get("airborne_height", 0.10)

        self.arm_noise_scale = self.config.spawn.arm_noise
        self.cube_noise_scale = self.config.spawn.cube_noise
        self.goal_noise_scale = self.config.goal.noise

    def _get_initial_state(self, rng: jax.Array) -> tuple[jax.Array, jax.Array]:
        rng, subkey1, subkey2 = jax.random.split(rng, 3)
        cube_q_xy = self.sys.init_q[:2] + self.cube_noise_scale * jax.random.uniform(
            subkey1, [2], minval=-1
        )
        cube_q_remaining = self.sys.init_q[2:7]
        target_q = self.sys.init_q[7:14]
        # Start closer to the relevant area
        arm_q_default = jnp.array(self.config.spawn.arm_q)
        arm_q = arm_q_default + self.arm_noise_scale * jax.random.uniform(
            subkey2, [self.sys.q_size() - 14], minval=-1
        )

        q = jnp.concatenate([cube_q_xy] + [cube_q_remaining] + [target_q] + [arm_q])
        qd = jnp.zeros([self.sys.qd_size()])
        return q, qd

    def _get_initial_goal(self, pipeline_state: base.State, rng: jax.Array) -> jax.Array:
        rng, subkey = jax.random.split(rng)
        cube_goal_pos = jnp.array(self.config.goal.pos) + jnp.array(
            [self.goal_noise_scale, self.goal_noise_scale, 0]
        ) * jax.random.uniform(subkey, [3], minval=-1)
        return cube_goal_pos[None]

    def _update_goal_visualization(self, pipeline_state: base.State, goal: jax.Array) -> base.State:
        goal_pos = goal.reshape(-1)[:3]
        # Only set the position, not orientation
        updated_q = pipeline_state.q.at[7:10].set(goal_pos)
        updated_pipeline_state = pipeline_state.replace(qpos=updated_q)
        return updated_pipeline_state

    def _grip_state(
        self, pipeline_state: base.State, was_held: jax.Array
    ) -> tuple[jax.Array, jax.Array]:
        """Latch is_held once the grasp point comes within latch_radius of the cube centre.

        After latching, the cube counts as dropped once the grasp point is farther than
        drop_radius, which ends the episode.
        """
        dist = jnp.linalg.norm(pipeline_state.site_xpos[0] - pipeline_state.q[:3])
        is_held = was_held | (dist < self.latch_radius)
        return is_held, is_held & (dist > self.drop_radius)

    def _airborne(self, pipeline_state: base.State) -> jax.Array:
        """The cube centre is above airborne_height (clear of the bin walls) without a grip.

        A grip is the fingers stopped by the cube (gap 4.5-7.5 cm; closed on nothing is under 2 cm,
        open is 8 cm) with the grasp point within 7 cm of the cube centre. The cube only gets over
        a wall ungripped when it is kicked or thrown, so this ends those episodes; a cube released
        from just above the target still lands within the goal radius.
        """
        cube = pipeline_state.q[:3]
        grasp = jnp.linalg.norm(pipeline_state.site_xpos[0] - cube)
        left_finger, right_finger = pipeline_state.x.pos[9], pipeline_state.x.pos[10]
        finger_gap = jnp.linalg.norm(right_finger - left_finger)
        gripped = (finger_gap > 0.045) & (finger_gap < 0.075) & (grasp < 0.07)
        return self.airborne_termination & (cube[2] > self.airborne_height) & ~gripped

    def _get_obs(
        self,
        pipeline_state: base.State,
        goal: jax.Array,
        is_held: jax.Array,
        prev_obs: jax.Array | None = None,
    ) -> jax.Array:
        """Observation of the arm, cube and fingers with the goal appended.

        Observation space (19-dim)
         - q_subset (10-dim): 3-dim cube position, 7-dim joint angles
         - End-effector (6-dim): position and velocity
         - Fingers (1-dim): finger distance
         - is_held (1-dim): the latch, so the drop termination is Markov in the observation
         - Finger speed (1-dim): finger distance change since prev_obs over dt (m/s, positive
           opening), 0 on the first step. A real gripper's width reading gives the same.
        Note q is 23-dim: 7-dim cube position/angle, 7-dim goal marker position/angle, 7-dim joint
        angles, 2-dim finger offset

        Goal space (3-dim): position of cube
        """
        q_indices = jnp.array([0, 1, 2, 14, 15, 16, 17, 18, 19, 20])
        q_subset = pipeline_state.q[q_indices]

        # Cube is 0, goal marker is 1, then links 1-7 are indices 2-8. The end-effector (eef) base
        # is merged with link 7, so we say link 7 index = eef index
        eef_index = 8
        eef_x_pos = pipeline_state.x.pos[eef_index]
        eef_xd_vel = pipeline_state.xd.vel[eef_index]

        left_finger_index = 9
        left_finger_x_pos = pipeline_state.x.pos[left_finger_index]
        right_finger_index = 10
        right_finger_x_pos = pipeline_state.x.pos[right_finger_index]
        # [None] expands dims from 0 to 1
        finger_distance = jnp.linalg.norm(right_finger_x_pos - left_finger_x_pos)[None]
        prev_distance = finger_distance if prev_obs is None else prev_obs[16:17]
        finger_speed = (finger_distance - prev_distance) / self.dt

        return jnp.concatenate(
            [q_subset]
            + [eef_x_pos]
            + [eef_xd_vel]
            + [finger_distance]
            + [is_held.astype(jnp.float32)[None]]
            + [finger_speed]
            + [goal.reshape(-1)]
        )

    def _get_arm_angles(self, pipeline_state: base.State) -> jax.Array:
        q_indices = jnp.arange(14, 21)
        return pipeline_state.q[q_indices]

    def policy_observation(self, obs: jax.Array) -> jax.Array:
        """The policy sees the full observation."""
        return obs

    def training_metrics(self, state: State) -> dict:
        """Batch means of the success and cube-progress metrics logged during training."""
        obs = state.obs
        cube, eef = obs[:, 0:3], obs[:, 10:13]
        goal = obs[:, self.state_dim :].reshape((-1, self.nr_waypoints, 3))
        cube_goal = jnp.linalg.norm(cube - goal[:, -1], axis=-1)
        return {
            "train/success": jnp.mean(state.metrics["success"]),
            "train/success_hard": jnp.mean(state.metrics["success_hard"]),
            "train/cube_goal_distance": jnp.mean(cube_goal),
            # Is the arm reaching the cube at all? The first thing to improve
            "train/eef_cube_distance": jnp.mean(jnp.linalg.norm(eef - cube, axis=-1)),
            # Binpick must lift the cube out of the blue bin, where it spawns at z ~ 0.07
            "train/cube_height": jnp.mean(cube[:, 2]),
            "train/gripper_closed": jnp.mean(obs[:, 16] < 0.04),
            "train/held": jnp.mean(state.metrics["held"]),
            "train/dropped": jnp.mean(state.metrics["dropped"]),
            "train/airborne": jnp.mean(state.metrics["airborne"]),
            "train/success_held": jnp.mean(state.metrics["success_held"]),
        }
