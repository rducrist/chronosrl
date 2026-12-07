"""Inverse kinematics and a differential IK controller for arm_binpick_hard."""

from collections.abc import Callable

import jax
import jax.numpy as jnp
from mujoco import mjx

from chronosrl.environments.jaxgcrl.manipulation.arm_binpick_hard import ArmBinpickHard

ACT = 14 + jnp.array([0, 1, 3, 5])  # joints 1, 2, 4, 6 in q
LO = jnp.array([0.3491, 0.0, -3.0718, 2.3562])
HI = jnp.array([2.7925, 1.48353, -0.0698, 3.7525])
DOWN = jnp.array([0.0, 0.0, -1.0])
W_TILT = 0.02  # m of position error worth one unit of tilt error; position comes first


def make_fk(env: ArmBinpickHard) -> Callable:
    """Forward kinematics."""
    kin_model = mjx.put_model(env._mj_model, impl="jax")
    kin_data = mjx.make_data(env._mj_model, impl="jax")

    def fk(j: jax.Array, q0: jax.Array) -> tuple[jax.Array, jax.Array]:
        d = mjx.kinematics(kin_model, kin_data.replace(qpos=q0.at[ACT].set(j)))
        return d.site_xpos[0], d.site_xmat[0][:, 2]

    return fk


def make_ik(env: ArmBinpickHard) -> Callable:
    """IK on a kinematics-only JAX copy of the env's model, which is differentiable."""
    fk = make_fk(env)

    def residual(j: jax.Array, target: jax.Array, q0: jax.Array) -> jax.Array:
        pos, approach = fk(j, q0)
        return jnp.concatenate([pos - target, W_TILT * (approach - DOWN)])

    def ik(
        target: jax.Array, q0: jax.Array, n_iter: int = 50, damping: float = 1e-2
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        """Damped LS from the spawn pose in q0, with joint 1 aimed at the target."""
        j0 = q0[ACT].at[0].set(jnp.arctan2(target[1], target[0]))

        def step(_: int, j: jax.Array) -> jax.Array:
            r = residual(j, target, q0)
            jac = jax.jacfwd(residual)(j, target, q0)
            dj = jnp.linalg.solve(jac.T @ jac + damping * jnp.eye(4), jac.T @ r)
            return jnp.clip(j - dj, LO, HI)

        j = jax.lax.fori_loop(0, n_iter, step, j0)
        pos, approach = fk(j, q0)
        return j, jnp.linalg.norm(pos - target), approach @ DOWN

    return ik


def make_settled_limits(env: ArmBinpickHard) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Gain ratio and reachable joint range of the position actuators for joints 1, 2, 4, 6.

    A position actuator settles at q = ctrl * gain / kp (ignoring gravity), so the joints reach
    only [LO, HI] * ratio when the action covers the ctrl range [LO, HI]. The ratio is 1 when
    gain == kp, and 0.57 and 0.5 for joints 4 and 6 with the old Panda gains.
    """
    m = env._mj_model
    ratio = m.actuator_gainprm[ACT - 14, 0] / -m.actuator_biasprm[ACT - 14, 1]
    ratio = jnp.asarray(ratio, dtype=jnp.float32)
    return ratio, LO * ratio, HI * ratio


# region Controller
# Observation layout of arm_binpick_hard, with the finger gap rate (m/s, positive opening) at 18
CUBE, JOINTS, FINGER_GAP, FINGER_SPEED, GOAL = slice(0, 3), slice(3, 10), 16, 18, slice(19, 22)

# Grasp-site heights; the cube is 6 cm, the bin walls 6.6 cm and the fingertips 4 cm below the site
GRASP_DZ = 0.02  # m above the cube centre when closing, keeps the fingertips off the floor
HOVER_DZ = 0.10  # m above the cube centre before descending
CARRY_Z = 0.20  # m, the held cube clears the bin walls
# Tolerances
XY_TOL = 0.01  # m, hand over the cube before descending
XY_TOL_LOW = 0.025  # m, looser once low, so a cube nudged by the closing fingers is still grasped
Z_TOL = 0.01  # m
REST_Z = 0.03  # m, cube centre at rest on a bin floor
PLACE_TOL = 0.02  # m, cube over the goal before lowering
RELEASE_TOL = 0.03  # m, cube to goal when the gripper opens
LIFT_TOL = 0.03  # m below CARRY_Z, carry only once lifted
# Gripped: fingers stopped by the cube (closed on nothing < 2 cm, held 5.5-6.1 cm), hand at it
GRIP_GAP = (0.045, 0.087)
GRIP_DIST = 0.07
GRIP_SPEED = 0.05  # m/s, |gap rate| below which the fingers count as stopped on the cube
OPENING_SPEED = 0.2  # m/s, gap rate above which the fingers are reopening after a miss
# Differential IK
MAX_STEP = 0.04  # m of grasp-site motion asked per env step
GAIN = 3.0  # the position servos lag, so ask for more than the step
DAMPING = 1e-3
LIMIT_TOL = 0.01  # rad, a joint this close to its settled limit counts as at it
PLACE_TOL_LOW = 0.05  # m, looser once lowering, so drift during the descent doesn't abort it



def dls(jac: jax.Array, r: jax.Array) -> jax.Array:
    """Damped least-squares joint step for task residual r; zero columns get a zero step."""
    return jnp.linalg.solve(jac.T @ jac + DAMPING * jnp.eye(jac.shape[1]), jac.T @ r)


def joints_to_action(q_des: jax.Array, ratio: jax.Array, close: jax.Array) -> jax.Array:
    """Action that settles joints 1, 2, 4, 6 at q_des, with the gripper closed or open.

    Inverts ArmEnvs._convert_action_to_actuator_input_joint_angle for absolute actions
    (action.delta = false), whose ctrl range for these joints is [LO, HI].
    """
    ctrl = q_des / ratio
    arm = (2 * ctrl - (LO + HI)) / (HI - LO)
    gripper = jnp.where(close, 1.0, -1.0)
    return jnp.concatenate([jnp.clip(arm, -1.0, 1.0), gripper[None]])


def phase_target(
    obs: jax.Array, site: jax.Array, goal_radius: float
) -> tuple[jax.Array, jax.Array]:
    """Grasp-site setpoint and gripper command from the observation alone, with no memory.

    1-2. Not at the cube: gripper open, hover over the cube, then descend to grasp height.
    3.   At the cube: close. A miss (closed on nothing) opens fully before the next try.
    4.   Gripped: lift to CARRY_Z, carry over the goal.
    5.   Over the goal: lower, open. Once the cube rests within goal_radius, rise and stay open.
    """
    cube, goal = obs[CUBE], obs[GOAL]
    gap, rate = obs[FINGER_GAP], obs[FINGER_SPEED]

    # Placed: checked first, so a placed cube is never grabbed again
    placed = (jnp.linalg.norm(cube - goal) < goal_radius) & (cube[2] < REST_Z + Z_TOL)
    retreat = site.at[2].set(CARRY_Z)

    # Gripped: fingers stopped by the cube, or the cube already up (contact chatter while held)
    stopped = (jnp.abs(rate) < GRIP_SPEED) | (cube[2] > REST_Z + 0.02)
    gripped = (
        (gap > GRIP_GAP[0])
        & (gap < GRIP_GAP[1])
        & stopped
        & (jnp.linalg.norm(site - cube) < GRIP_DIST)
    )

    # 4-5. Transport and place
    lifted = site[2] > CARRY_Z - LIFT_TOL
    over_goal = jnp.linalg.norm(cube[:2] - goal[:2]) < jnp.where(lifted, PLACE_TOL, PLACE_TOL_LOW)
    release = jnp.linalg.norm(cube - goal) < RELEASE_TOL
    carry = jnp.where(lifted, goal.at[2].set(CARRY_Z), site.at[2].set(CARRY_Z))
    held_target = jnp.where(over_goal, goal.at[2].add(GRASP_DZ), carry)

    # 1-3. Reach with the gripper open, then grab
    low = site[2] < cube[2] + HOVER_DZ / 2
    over_cube = jnp.linalg.norm(site[:2] - cube[:2]) < jnp.where(low, XY_TOL_LOW, XY_TOL)
    reached = over_cube & (site[2] < cube[2] + GRASP_DZ + Z_TOL)
    reach_target = jnp.where(over_cube, cube.at[2].add(GRASP_DZ), cube.at[2].add(HOVER_DZ))
    missed = gap < GRIP_GAP[0]
    reopening = rate > OPENING_SPEED
    grab = reached & ~missed & ~reopening

    target = jnp.where(placed, retreat, jnp.where(gripped, held_target, reach_target))
    close = jnp.where(placed, False, jnp.where(gripped, ~release, grab))
    return target, close


def make_controller(env: ArmBinpickHard) -> Callable:
    """Deterministic pick-and-place controller for arm_binpick_hard: obs -> action.

    Each step: forward kinematics of the observed joints, a phase setpoint (phase_target), one
    damped least-squares step towards it with the hand pointing down, then the action that makes
    the actuators settle at the new joint targets (corrected by the actuator gain ratio).
    """
    assert not env.config.action.delta, "joints_to_action inverts absolute joint actions only"
    fk = make_fk(env)
    ratio, lo, hi = make_settled_limits(env)
    q_ref = env.sys.init_q

    def task(j: jax.Array, q0: jax.Array) -> jax.Array:
        pos, approach = fk(j, q0)
        return jnp.concatenate([pos, W_TILT * approach])

    def controller(obs: jax.Array) -> jax.Array:
        q0 = q_ref.at[14:21].set(obs[JOINTS])  # arm joints 1-7 in q
        j = q0[ACT]
        site, approach = fk(j, q0)
        target, close = phase_target(obs, site, env.goal_radius)

        err = target - site
        err = err * jnp.minimum(1.0, MAX_STEP / (jnp.linalg.norm(err) + 1e-9))
        r = jnp.concatenate([err, W_TILT * (DOWN - approach)])
        jac = jax.jacfwd(task)(j, q0)
        dj = dls(jac, r)
        # Joints at a limit that the step pushes further out are dropped and the rest re-solved,
        # otherwise the clip cancels their share and the hand stalls (joint 6 with the old gains)
        stuck = ((j >= hi - LIMIT_TOL) & (dj > 0)) | ((j <= lo + LIMIT_TOL) & (dj < 0))
        dj = dls(jac * ~stuck, r)
        q_des = jnp.clip(j + GAIN * dj, lo, hi)
        return joints_to_action(q_des, ratio, close)

    return controller


# endregion
