"""Binpick-Hard: Lift a cube from the blue bin, then move it to a random location in the red bin.

- Observation space: 17-dim obs + two 6D [cube, grasp point] goals: reach the cube, then hold
                     it at the target.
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
    """Binpick-hard task: reach the cube with the grasp point, then hold it at the red bin goal."""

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

        self.goal_indices = (0, 6)  # [cube, grasp point] positions
        self.goal_radius = self.config.task.goal_radius  # over the 6D [cube, grasp point] distance
        self.state_dim = 17
        self.nr_waypoints = 2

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
        # Reach the cube where it lies, then hold it at the target: (2, 6) [cube, grasp point]
        cube = pipeline_state.q[:3]
        reach = jnp.concatenate([cube, cube])
        place = jnp.concatenate([cube_goal_pos, cube_goal_pos])
        return jnp.stack([reach, place])

    def achieved_goal(self, pipeline_state: base.State) -> jax.Array:
        """[cube, grasp point] (6,), the part of the state the waypoints are compared with."""
        return jnp.concatenate([pipeline_state.q[:3], pipeline_state.site_xpos[0]])

    def _update_goal_visualization(self, pipeline_state: base.State, goal: jax.Array) -> base.State:
        goal_pos = goal.reshape(-1)[:3]
        # Only set the position, not orientation
        updated_q = pipeline_state.q.at[7:10].set(goal_pos)
        updated_pipeline_state = pipeline_state.replace(qpos=updated_q)
        return updated_pipeline_state

    def _get_obs(self, pipeline_state: base.State, goal: jax.Array) -> jax.Array:
        """Observation of the arm, cube and fingers with the goal appended.

        Observation space (17-dim), goal dims first so they form one slice
         - Achieved goal (6-dim): cube position 0:3, grasp point (finger pad centre) 3:6
         - Joint angles (7-dim): 6:13
         - End-effector velocity (3-dim): 13:16
         - Fingers (1-dim): finger distance 16
        Note q is 23-dim: 7-dim cube position/angle, 7-dim goal marker position/angle, 7-dim joint
        angles, 2-dim finger offset

        Goal space (6-dim): [cube, grasp point] positions
        """
        joints = pipeline_state.q[14:21]

        # Cube is 0, goal marker is 1, then links 1-7 are indices 2-8. The end-effector (eef) base
        # is merged with link 7, so we say link 7 index = eef index
        eef_index = 8
        eef_xd_vel = pipeline_state.xd.vel[eef_index]

        left_finger_index = 9
        left_finger_x_pos = pipeline_state.x.pos[left_finger_index]
        right_finger_index = 10
        right_finger_x_pos = pipeline_state.x.pos[right_finger_index]
        # [None] expands dims from 0 to 1
        finger_distance = jnp.linalg.norm(right_finger_x_pos - left_finger_x_pos)[None]

        return jnp.concatenate(
            [self.achieved_goal(pipeline_state), joints, eef_xd_vel, finger_distance]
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
        cube, grasp = obs[:, 0:3], obs[:, 3:6]
        goal = obs[:, self.state_dim :].reshape((-1, self.nr_waypoints, 6))
        cube_goal = jnp.linalg.norm(cube - goal[:, -1, :3], axis=-1)
        return {
            "train/success": jnp.mean(state.metrics["success"]),
            "train/success_hard": jnp.mean(state.metrics["success_hard"]),
            "train/cube_goal_distance": jnp.mean(cube_goal),
            "train/reach_waypoint_reached": jnp.mean(state.info["goal_progress"] > 0),
            # Is the arm reaching the cube at all? The first thing to improve
            "train/grasp_cube_distance": jnp.mean(jnp.linalg.norm(grasp - cube, axis=-1)),
            # Binpick must lift the cube out of the blue bin, where it spawns at z ~ 0.07
            "train/cube_height": jnp.mean(cube[:, 2]),
            "train/gripper_closed": jnp.mean(obs[:, 16] < 0.04),
        }
