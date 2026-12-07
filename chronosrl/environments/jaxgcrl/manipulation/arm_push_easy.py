"""Push-Easy: Move a cube from the blue region to a random goal on the adjacent red region.

The cube spawns at a random location on the blue region. The regions are very small.

- Observation space: 17-dim obs + 3-dim goal.
- Action space:      5-dim, each element in [-1, 1], corresponding to target angles for joints
                     1, 2, 4, 6, and finger closedness.

See _get_obs() and ArmEnvs._convert_action() for details.
"""

import jax
from brax import base
from brax.envs.base import State
from jax import numpy as jnp

from chronosrl.environments.jaxgcrl.manipulation.arm_envs import ArmEnvs, asset_path


class ArmPushEasy(ArmEnvs):
    """Push-easy task: a single cube-position goal on the red region."""

    def _get_xml_path(self) -> str:
        return asset_path("panda_push_easy.xml")

    @property
    def action_size(self) -> int:
        """5-dim action: target angles for joints 1, 2, 4, 6 and finger closedness."""
        return 5  # Override default (actuator count)

    # See ArmEnvs._set_environment_attributes for descriptions of attributes
    def _set_environment_attributes(self):
        self.env_name = "arm_push_easy"
        self.episode_length = self.config.episode_length

        self.goal_indices = (0, 3)  # Cube position
        self.goal_radius = self.config.task.goal_radius  # Cube position
        self.state_dim = 17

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
        return cube_goal_pos[None]  # (1, 3): a single waypoint

    def _update_goal_visualization(self, pipeline_state: base.State, goal: jax.Array) -> base.State:
        # Only set the position, not orientation
        updated_q = pipeline_state.q.at[7:10].set(goal[0])
        updated_pipeline_state = pipeline_state.replace(qpos=updated_q)
        return updated_pipeline_state

    def _get_obs(
        self,
        pipeline_state: base.State,
        goal: jax.Array,
        is_held: jax.Array,
        prev_obs: jax.Array | None = None,
    ) -> jax.Array:
        """Observation of the arm, cube and fingers with the goal appended; prev_obs is unused.

        Observation space (17-dim)
         - q_subset (10-dim): 3-dim cube position, 7-dim joint angles
         - End-effector (6-dim): position and velocity
         - Fingers (1-dim): finger distance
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

        return jnp.concatenate(
            [q_subset] + [eef_x_pos] + [eef_xd_vel] + [finger_distance] + [goal.reshape(-1)]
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
        cube, eef, goal = obs[:, 0:3], obs[:, 10:13], obs[:, self.state_dim :]
        cube_goal = jnp.linalg.norm(cube - goal, axis=-1)
        return {
            "train/success": jnp.mean(state.metrics["success"]),
            "train/success_hard": jnp.mean(state.metrics["success_hard"]),
            "train/cube_goal_distance": jnp.mean(cube_goal),
            # Is the arm reaching the cube at all? The first thing to improve
            "train/eef_cube_distance": jnp.mean(jnp.linalg.norm(eef - cube, axis=-1)),
            # Pushing should keep the cube on the table; z far from 0.03 means it was lifted or fell
            "train/cube_height": jnp.mean(cube[:, 2]),
            "train/gripper_closed": jnp.mean(obs[:, 16] < 0.04),
        }
