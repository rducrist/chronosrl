"""Base class for the Franka Panda arm manipulation envs, stepped with MuJoCo Warp physics."""

from __future__ import annotations

import dataclasses
import os
from typing import TYPE_CHECKING, Any

import jax
import numpy as np
from brax import base
from brax.envs.base import PipelineEnv, State
from brax.io import mjcf
from brax.mjx import base as brax_mjx
from jax import numpy as jnp
from mujoco import mjx

if TYPE_CHECKING:
    from ml_collections import ConfigDict

_ASSETS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.realpath(__file__))), "assets")

# MuJoCo Warp buffer sizes per env; overflowing contacts are dropped with a printed warning
_NCONMAX_PER_ENV = 64
_NJMAX_PER_ENV = 256


def asset_path(name: str) -> str:
    """Absolute path to an MJCF file under srl/envs/assets/."""
    return os.path.join(_ASSETS_DIR, name)


class ArmEnvs(PipelineEnv):
    """Goal-conditioned arm env; subclasses set the task, observation and goal layout."""

    # region init
    def __init__(self, config: ConfigDict, backend: str = "mjx", **kwargs: Any):
        """``config`` is the ``environment`` section of the experiment config."""
        self.config = config
        self.nr_waypoints = 1
        # Configure environment information (e.g. env name, noise scale, observation dimension,
        # goal indices) and load XML
        self.drop_termination = True  # subclasses may turn it off; only binpick drops
        self._set_environment_attributes()
        bank = self.config.get("spawn", {}).get("bank", "")
        self.use_bank = bool(bank)
        if self.use_bank:
            data = np.load(asset_path(bank))  # numpy is fine here, outside traced code
            self.bank_q = jnp.asarray(data["q"])
            self.bank_target = jnp.asarray(data["target"])
            self.bank_size = len(data["q"])
            self.bank_family = jnp.asarray(data["family"])
        xml_path = self._get_xml_path()
        mj_model = mjcf.load_mjmodel(xml_path)

        # Configure backend
        mj_model.opt.timestep = config.timestep
        mj_model.opt.iterations = 6
        mj_model.opt.ls_iterations = 12
        # Physics runs on MuJoCo Warp; the brax sys only carries model metadata and the viewer
        sys = mjcf.load_model(mj_model)
        self._mj_model = mj_model
        self._warp_model = mjx.put_model(mj_model, impl="warp")
        # Under vmap all envs share one contact buffer, so size it for the largest batch
        self._naconmax = _NCONMAX_PER_ENV * max(config.nr_envs, config.nr_eval_envs)
        self.n_frames = config.n_frames
        kwargs["n_frames"] = kwargs.get("n_frames", self.n_frames)

        # Initialize brax PipelineEnv
        if backend != "mjx":
            raise Exception("Use the mjx backend for stability/reasonable speed.")
        super().__init__(sys=sys, backend=backend, **kwargs)

    def pipeline_init(self, q: jax.Array, qd: jax.Array) -> base.State:
        """Brax's mjx pipeline.init, on the Warp model."""
        data = mjx.make_data(
            self._mj_model, impl="warp", naconmax=self._naconmax, njmax=_NJMAX_PER_ENV
        )
        data = mjx.forward(self._warp_model, data.replace(qpos=q, qvel=qd))
        return self._brax_state(data)

    def pipeline_step(self, pipeline_state: base.State, action: jax.Array) -> base.State:
        """n_frames Warp physics steps holding ``action`` as the control."""
        data = mjx.Data(
            **{f.name: getattr(pipeline_state, f.name) for f in dataclasses.fields(mjx.Data)}
        )
        data = data.replace(ctrl=action)
        data = jax.lax.fori_loop(
            0, self._n_frames, lambda _, d: mjx.step(self._warp_model, d), data
        )
        return self._brax_state(data)

    def _brax_state(self, data: mjx.Data) -> base.State:
        """Adds brax's q, qd and per-link x, xd views to ``data``, as brax's mjx pipeline does."""
        x = base.Transform(pos=data.xpos[1:], rot=data.xquat[1:])
        cvel = base.Motion(vel=data.cvel[1:, 3:], ang=data.cvel[1:, :3])
        offset = data.xpos[1:] - data.subtree_com[self._mj_model.body_rootid[1:]]
        xd = base.Transform.create(pos=offset).vmap().do(cvel)
        # Warp keeps its contacts in data._impl, and nothing here reads brax's contact view
        return brax_mjx.State(q=data.qpos, qd=data.qvel, x=x, xd=xd, contact=None, **data.__dict__)

    # region Reset
    def _new_episode(
        self, rng: jax.Array, pipeline_state: base.State, goal: jax.Array, config_idx: jax.Array
    ) -> State:
        """First state of an episode with ``goal``; ``config_idx`` is its bank row."""
        pipeline_state = self._update_goal_visualization(pipeline_state, goal)
        zero = jnp.zeros(())
        is_held = jnp.zeros((), bool)
        return State(
            pipeline_state=pipeline_state,
            obs=self._get_obs(pipeline_state, goal, is_held),
            reward=zero,
            done=zero,
            metrics={
                "success": zero,
                "success_easy": zero,
                "success_hard": zero,
                "held": zero,
                "dropped": zero,
                "airborne": zero,
                "success_held": zero,
                "ended": zero,
                "episode_success": zero,  # read by the SGS wrapper
            },
            info={
                "rng": rng,
                "seed": jnp.zeros((), jnp.int32),
                "steps": jnp.zeros((), jnp.int32),
                "truncation": zero,
                "goal": goal,
                "goal_progress": jnp.zeros((), jnp.int32),
                "is_held": is_held,
                "config": config_idx,  # bank row of this episode
                "next_config": config_idx,  # bank row of the next episode, set by the SGS wrapper
                "ended_config": config_idx,  # bank row of the episode that just ended
                "ep_success": jnp.zeros((), bool),  # success at any step so far
            },
        )

    def reset(self, rng: jax.Array) -> State:
        """Start an episode: noisy arm and cube spawn, (K, 3) cube waypoints. K = 1 for push."""
        rng, state_key, goal_key = jax.random.split(rng, 3)
        pipeline_state = self.pipeline_init(*self._get_initial_state(state_key))
        goal = self._get_initial_goal(pipeline_state, goal_key)
        return self._new_episode(rng, pipeline_state, goal, jnp.zeros((), jnp.int32))

    def reset_config(self, rng: jax.Array, idx: jax.Array) -> State:
        """Start an episode from a bank row idx at rest."""
        pipeline_state = self.pipeline_init(self.bank_q[idx], jnp.zeros(self.sys.qd_size()))
        goal = self.bank_target[idx][None]
        return self._new_episode(rng, pipeline_state, goal, idx)

    # region Step
    def step(self, state: State, action: jax.Array) -> State:
        """Advance one policy step and autoreset episodes that ended."""
        rng, reset_key = jax.random.split(state.info["rng"])

        # 1. Apply action and advance dynamics
        arm_angles = self._get_arm_angles(state.pipeline_state)
        ctrl = self._convert_action_to_actuator_input_joint_angle(
            action, arm_angles, delta_control=self.config.action.delta
        )
        pipeline_state = self.pipeline_step(state.pipeline_state, ctrl)
        cube = pipeline_state.q[:3]
        is_held, dropped = self._grip_state(pipeline_state, state.info["is_held"])
        airborne = self._airborne(pipeline_state)

        # 2. Pop the first waypoint once the cube reaches it, padding with the last one.
        goal, progress = state.info["goal"], state.info["goal_progress"]
        passed = (jnp.linalg.norm(cube - goal[0]) < self.goal_radius) & (
            progress < self.nr_waypoints
        )
        goal = jnp.where(passed, jnp.concatenate([goal[1:], goal[-1:]]), goal)
        progress = progress + passed

        # 3. Measured before autoreset, against the goal the cube was chasing.
        metrics = self.success_metrics(cube, goal[-1], progress >= self.nr_waypoints)
        metrics = {
            **metrics,
            "held": is_held.astype(jnp.float32),
            "dropped": dropped.astype(jnp.float32),
            "airborne": airborne.astype(jnp.float32),
            "success_held": metrics["success"] * is_held,
        }

        # 4. Autoreset the episodes that ended: timeout (truncation) or a drop (termination)
        steps = state.info["steps"] + 1
        truncated = steps >= self.episode_length
        terminated = (dropped & self.drop_termination) | airborne
        ended = truncated | terminated

        ep_success = state.info["ep_success"] | (metrics["success"] > 0)
        metrics = {
            **metrics,
            "ended": ended.astype(jnp.float32),
            "episode_success": (ep_success & ended).astype(jnp.float32),
        }
        if self.use_bank:
            fresh = self.reset_config(reset_key, state.info["next_config"])
        else:
            fresh = self.reset(reset_key)

        def where(new: jax.Array, old: jax.Array) -> jax.Array:
            return jnp.where(ended, new, old)

        pipeline_state = self._update_goal_visualization(pipeline_state, goal)
        # Warp's contact buffers in _impl are shared by all envs and recomputed on every physics
        # step, so only the per-env fields are merged
        impl = pipeline_state._impl
        pipeline_state = jax.tree.map(
            where, fresh.pipeline_state.replace(_impl=None), pipeline_state.replace(_impl=None)
        ).replace(_impl=impl)
        goal = where(fresh.info["goal"], goal)
        is_held = jnp.where(ended, False, is_held)
        prev_obs = where(fresh.obs, state.obs)  # a fresh episode has no previous step

        return state.replace(
            pipeline_state=pipeline_state,
            obs=self._get_obs(pipeline_state, goal, is_held, prev_obs),
            reward=jnp.zeros(()),  # the trainer reads this as a cost; none here
            done=ended.astype(jnp.float32),
            metrics=metrics,
            info={
                "rng": rng,
                "seed": state.info["seed"] + ended,
                "steps": jnp.where(ended, 0, steps),
                # A drop on the last step is a termination, not a timeout
                "truncation": (truncated & ~terminated).astype(jnp.float32),
                "goal": goal,
                "goal_progress": jnp.where(ended, 0, progress),
                "is_held": is_held,
                "config": jnp.where(ended, state.info["next_config"], state.info["config"]),
                "next_config": state.info["next_config"],
                "ended_config": state.info["config"],  # valid where metrics["ended"] == 1
                "ep_success": ep_success & ~ended,
            },
        )

    def success_metrics(
        self, cube: jax.Array, final_goal: jax.Array, sequence_done: jax.Array
    ) -> dict:
        """Cube within each radius of the last waypoint, counted once all waypoints are passed."""
        dist = jnp.linalg.norm(cube - final_goal)
        task = self.config.task

        def within(radius: float) -> jax.Array:
            return ((dist < radius) & sequence_done).astype(jnp.float32)

        return {
            "success": within(self.goal_radius),
            "success_easy": within(task.easy_goal_radius),
            "success_hard": within(task.hard_goal_radius),
        }

    def update_goal(self, state: State, goal: jax.Array) -> State:
        """Replace the goal of ``state``, which is useful for exploration during collection.

        We deviate from the existing interface by allowing the goal to be modified directly.

        We store the full goal virtually in state.info["goal"], rather than having it be a physical
        object in simulation (as we allow the goal space to be velocity, timestep, etc. which are
        not representable purely by position and orientation of objects).

        However, since the current goals for all environments each have some notion of goal
        position (end of arm, or cube location) as a subset of the goal, we opt to include these
        subsets physically in the simulation as uninteractable ghost objects for visualization
        purposes, stored in pipeline_state.q. We typically filter these out of the observation,
        however, as they are redundant with the already-included state.info["goal"].
        """
        info = {**state.info, "goal": goal}  # Dictionary unpacking to return updated dict
        pipeline_state = self._update_goal_visualization(state.pipeline_state, goal)
        return state.replace(pipeline_state=pipeline_state, info=info)

    def _convert_action_to_actuator_input_joint_angle(
        self, action: jax.Array, arm_angles: jax.Array, delta_control: bool = False
    ) -> jax.Array:
        """Converts the [-1, 1] actions to the corresponding target angle or gripper strength.

        We use the exact numbers for radians specified in the XML, even if they might be cleaner in
        terms of pi.

        We restrict rotation to approximately the front two octants, and further restrict wrist
        rotation, to reduce the space of unreasonable actions. Hence the action dimension for the
        arm joints is 4 instead of 7, though the action given to the simulator itself needs to be 7
        for the arm, plus 2 for the left and right fingers.

        delta_control: indicates whether or not to interpret the arm actions as targeting an offset
        from the current angle, or as targeting an absolute angle. Using delta control might improve
        convergence by reducing the effective action space at any timestep.
        """
        arm_action = jnp.array(
            [action[0], action[1], 0, action[2], 0, action[3], 0]
        )  # Expand to 4-dim to 7-dim, and fill in fixed values for joints 3, 5, 7
        min_value = jnp.array([0.3491, 0, 0, -3.0718, 0, 2.3562, 1.4487])
        max_value = jnp.array([2.7925, 1.48353, 0, -0.0698, 0, 3.7525, 1.4487])

        # If f(x) = offset + x * multiplier, then this offset and multiplier yield
        # f(-1) = min_value, f(1) = max_value.
        offset = (min_value + max_value) / 2
        multiplier = (max_value - min_value) / 2

        # Retrieve absolute angle target in [-1, 1] space from delta actions in [-1, 1]
        if delta_control:
            normalized_arm_angles = jnp.where(
                multiplier > 0, (arm_angles - offset) / multiplier, 0
            )  # Convert arm angles back to [-1, 1] space
            # If this number is 0.25, an action of +/- 1 targets an angle 25% of the max range
            # away from the current angle.
            delta_range = self.config.action.max_delta
            arm_action = normalized_arm_angles + arm_action * delta_range
            arm_action = jnp.clip(arm_action, -1, 1)

        # Rescale back to absolute angle space in radians
        arm_action = offset + arm_action * multiplier

        # Gripper control
        # Binary open-closedness: if positive, set to actuator value 0 (totally closed); if
        # negative, set to actuator value 255 (totally open)
        if self.env_name not in ("arm_reach"):
            gripper_action = jnp.where(
                action[-1] > 0, jnp.array([0, 0], dtype=float), jnp.array([255, 255], dtype=float)
            )
            converted_action = jnp.concatenate([arm_action] + [gripper_action])
        else:
            converted_action = arm_action

        return converted_action

    def _airborne(self, pipeline_state: base.State) -> jax.Array:
        """Whether the cube is in the air without a grip, which ends the episode. Only binpick."""
        return jnp.zeros((), bool)

    def _grip_state(
        self, pipeline_state: base.State, was_held: jax.Array
    ) -> tuple[jax.Array, jax.Array]:
        """(is_held, dropped) after this step. Only binpick terminates."""
        return was_held, jnp.zeros((), bool)

    # Methods to be overridden by specific environments
    def _get_xml_path(self):
        raise NotImplementedError

    def _set_environment_attributes(self):
        """Set the task attributes read by the base class.

        Attribute descriptions:
        - Episode length is the step count at which ``step`` truncates and autoresets an episode
        - Goal indices are for data collection/goal-conditioning
        - State_dim is for the observation dimension WITHOUT the goal appended; brax's
          env.observation_size gives the dimension WITH goal appended
        - Noise scale is for the range of uniform-distribution noise
            - Arm: perturb all joints (in radians) and gripper position (in meters)
            - Cube: perturb x, y of starting cube location
            - Goal: perturb x, y of cube destination or x, y, z of reach location
        """
        raise NotImplementedError

    def _get_initial_state(self, rng: jax.Array) -> tuple[jax.Array, jax.Array]:
        raise NotImplementedError

    def _get_initial_goal(self, pipeline_state: base.State, rng: jax.Array) -> jax.Array:
        raise NotImplementedError

    def _update_goal_visualization(self, pipeline_state: base.State, goal: jax.Array) -> base.State:
        raise NotImplementedError

    def _get_obs(
        self,
        pipeline_state: base.State,
        goal: jax.Array,
        is_held: jax.Array,
        prev_obs: jax.Array | None = None,
    ) -> jax.Array:
        """``prev_obs`` is the previous step's observation, None on the first step."""
        raise NotImplementedError

    def _get_arm_angles(self, pipeline_state: base.State) -> jax.Array:
        raise NotImplementedError
