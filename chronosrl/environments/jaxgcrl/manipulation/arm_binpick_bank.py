"""Builds the SGS reset bank of start configurations for arm_binpick_hard.

Families: eval (the standard reset), reaching (hand anywhere above the bins, cube in the blue bin),
stable_grasp (cube between the open fingers on the path between the bins), near_goal (cube between
the open fingers above the red bin, 0.1-0.3 m from its target). Saved as an .npz of q, target and
family rows.
"""

import argparse
import tomllib
from collections.abc import Callable

import jax
import jax.numpy as jnp
import numpy as np
from jax.scipy.spatial.transform import Rotation
from ml_collections import ConfigDict
from mujoco import mjx

from chronosrl.environments.jaxgcrl.manipulation.arm_binpick_hard import ArmBinpickHard

CHUNK = 4096  # candidates per vmapped batch
FAMILIES = ("eval", "reaching", "stable_grasp", "near_goal")

# Grasp-site boxes, (lo, hi). For the held families the cube centre is the grasp site.
REACH_BOX = (jnp.array([-0.45, 0.45, 0.10]), jnp.array([-0.15, 0.75, 0.35]))  # above the blue bin
STABLE_BOX = (jnp.array([-0.45, 0.45, 0.12]), jnp.array([0.45, 0.75, 0.30]))  # above the walls
NEAR_BOX = (jnp.array([0.15, 0.45, 0.06]), jnp.array([0.45, 0.75, 0.25]))  # red bin interior
NEAR_DIST = (0.1, 0.3)  # m, horizontal cube-target distance for near_goal
REACH_CLEAR = 0.12  # m, grasp site to cube for reaching

# region IK
ACT = 14 + jnp.array([0, 1, 3, 5])  # joints 1, 2, 4, 6 in q
LO = jnp.array([0.3491, 0.0, -3.0718, 2.3562])
HI = jnp.array([2.7925, 1.48353, -0.0698, 3.7525])
DOWN = jnp.array([0.0, 0.0, -1.0])
W_TILT = 0.02  # m of position error worth one unit of tilt error; position comes first
MAX_TILT = np.deg2rad(45.0)  # from pointing down; the spawn is at 42 deg
MAX_IK_ERR = 0.005  # m


def make_ik(env: ArmBinpickHard) -> Callable:
    """IK on a kinematics-only JAX copy of the env's model, which is differentiable."""
    kin_model = mjx.put_model(env._mj_model, impl="jax")
    kin_data = mjx.make_data(env._mj_model, impl="jax")

    def fk(j: jax.Array, q0: jax.Array) -> tuple[jax.Array, jax.Array]:
        """Grasp-site position and approach direction (hand z axis) for the 4 actuated joints."""
        d = mjx.kinematics(kin_model, kin_data.replace(qpos=q0.at[ACT].set(j)))
        return d.site_xpos[0], d.site_xmat[0][:, 2]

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


# endregion


# region Families
def sample_target(env: ArmBinpickHard, key: jax.Array) -> jax.Array:
    """Red-bin target, as _get_initial_goal samples it."""
    noise = jnp.array([env.goal_noise_scale, env.goal_noise_scale, 0.0])
    return jnp.array(env.config.goal.pos) + noise * jax.random.uniform(key, [3], minval=-1)


def make_eval(env: ArmBinpickHard, key: jax.Array) -> dict:
    """The standard reset."""
    k_state, k_goal = jax.random.split(key)
    q, _ = env._get_initial_state(k_state)
    return {"q": q, "target": sample_target(env, k_goal)}


def make_reaching(
    env: ArmBinpickHard, ik: Callable, q0: jax.Array, key: jax.Array, box: tuple
) -> dict:
    """Standard cube spawn and target, with the grasp site at a box point."""
    k_state, k_hand, k_goal = jax.random.split(key, 3)
    q, _ = env._get_initial_state(k_state)
    hand = jax.random.uniform(k_hand, (3,), minval=box[0], maxval=box[1])
    j, err, cos_tilt = ik(hand, q0)
    return {
        "q": q.at[ACT].set(j),
        "target": sample_target(env, k_goal),
        "err": err,
        "cos_tilt": cos_tilt,
        "clear": jnp.linalg.norm(hand - q[:3]),
    }


def make_held(env: ArmBinpickHard, ik: Callable, q0: jax.Array, key: jax.Array, box: tuple) -> dict:
    """Grasp site at a box point, cube centred between the open fingers, aligned with the hand."""
    k_hand, k_goal = jax.random.split(key)
    hand = jax.random.uniform(k_hand, (3,), minval=box[0], maxval=box[1])
    j, err, cos_tilt = ik(hand, q0)
    q = q0.at[ACT].set(j)  # fingers stay open from spawn.arm_q
    ps = env.pipeline_init(q, jnp.zeros(env.sys.qd_size()))  # forward kinematics only
    quat = jnp.roll(Rotation.from_matrix(ps.site_xmat[0].reshape(3, 3)).as_quat(), 1)  # wxyz
    q = q.at[0:3].set(ps.site_xpos[0]).at[3:7].set(quat)
    return {"q": q, "target": sample_target(env, k_goal), "err": err, "cos_tilt": cos_tilt}


# endregion


# region Filters (numpy, outside jit)
def ik_ok(o: dict) -> np.ndarray:
    """IK reached the box point and the hand points down within MAX_TILT."""
    return (o["err"] < MAX_IK_ERR) & (o["cos_tilt"] > np.cos(MAX_TILT))


def keep_eval(o: dict) -> np.ndarray:
    """Every standard reset is kept."""
    return np.ones(len(o["q"]), bool)


def keep_reaching(o: dict) -> np.ndarray:
    """IK ok and the hand clear of the cube."""
    return ik_ok(o) & (o["clear"] > REACH_CLEAR)


def keep_held(o: dict, near: bool) -> np.ndarray:
    """IK ok; for near_goal also the cube within NEAR_DIST of its target."""
    ok = ik_ok(o)
    if near:
        d = np.linalg.norm(o["q"][:, :2] - o["target"][:, :2], axis=-1)
        ok &= (d > NEAR_DIST[0]) & (d < NEAR_DIST[1])
    return ok


# endregion


def collect(fn: Callable, keep: Callable, key: jax.Array, n: int) -> tuple[np.ndarray, np.ndarray]:
    """Runs fn on CHUNK keys at a time and keeps the rows that pass, until n rows."""
    batched = jax.jit(jax.vmap(fn))
    qs, targets, tried = [], [], 0
    while sum(len(q) for q in qs) < n:
        key, sub = jax.random.split(key)
        out = jax.tree.map(np.asarray, batched(jax.random.split(sub, CHUNK)))
        mask = keep(out)
        qs.append(out["q"][mask])
        targets.append(out["target"][mask])
        tried += CHUNK
        print(f"  {sum(len(q) for q in qs)}/{n} kept from {tried}", flush=True)
    return np.concatenate(qs)[:n], np.concatenate(targets)[:n]


def main():
    """Builds the SGS reset bank for arm_binpick_hard."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/arm_binpick_hard.toml")
    parser.add_argument("--per_family", type=int, default=750)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default="binpick_bank.npz")
    args = parser.parse_args()

    with open(args.config, "rb") as f:
        cfg = ConfigDict(tomllib.load(f))["environment"]
    cfg.nr_envs = cfg.nr_eval_envs = CHUNK  # Warp's shared contact buffer is sized from this
    env = ArmBinpickHard(cfg)

    # Joints 3, 5, 7 at the values the action fixes; the XML qpos0 has them all at 0
    q0 = env.sys.init_q.at[14:23].set(jnp.array(cfg.spawn.arm_q))
    ik = make_ik(env)

    makers = {
        "eval": (lambda k: make_eval(env, k), keep_eval),
        "reaching": (lambda k: make_reaching(env, ik, q0, k, REACH_BOX), keep_reaching),
        "stable_grasp": (
            lambda k: make_held(env, ik, q0, k, STABLE_BOX),
            lambda o: keep_held(o, near=False),
        ),
        "near_goal": (
            lambda k: make_held(env, ik, q0, k, NEAR_BOX),
            lambda o: keep_held(o, near=True),
        ),
    }
    keys = jax.random.split(jax.random.PRNGKey(args.seed), len(FAMILIES))
    qs, targets, families = [], [], []
    for i, (name, key) in enumerate(zip(FAMILIES, keys)):
        print(name, flush=True)
        q, target = collect(*makers[name], key, args.per_family)
        qs.append(q)
        targets.append(target)
        families.append(np.full(len(q), i))

    np.savez(
        args.out,
        q=np.concatenate(qs).astype(np.float32),
        target=np.concatenate(targets).astype(np.float32),
        family=np.concatenate(families).astype(np.int32),
        family_names=np.array(FAMILIES),
    )
    print(f"saved {sum(len(q) for q in qs)} configs to {args.out}")


if __name__ == "__main__":
    main()
