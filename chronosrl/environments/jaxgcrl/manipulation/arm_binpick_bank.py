"""Builds the SGS reset bank of start configurations for arm_binpick_hard.

Families: eval (the standard reset), reaching, stable_grasp (cube between the fingers on the path
between the bins), near_goal (cube between the fingers above the red bin, 0.1-0.3 m from its
target). Saved as an .npz of q, target and family rows.

--style away: reaching has the hand above the blue bin, clear of the cube, and the fingers of the
held families are open (the first bank). --style paper: reaching is OmniReset's (arXiv 2610.12465,
App. A.2), the cube anywhere in the workspace between the fingers, down to just above the floor,
and every held family has a random finger aperture from touching the cube to open.

--ground appends families with the cube at rest on the blue-bin floor at its standard spawn xy,
turned to face the fingers, and the grasp site straight above its centre: ground_grasp (pads
around the cube), ground_range (pads around the cube up to 9 cm above its top) or both
ground_grasp and above (hand open, 2-9 cm above the top).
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
# Paper reaching: both bins and the gap between them. Low starts only inside the bins, so the cube
# does not start inside a bin wall; z >= 0.05 keeps the fingertips (4 cm below the grasp site) off
# the floor.
PAPER_REACH_BOX = (jnp.array([-0.45, 0.45, 0.05]), jnp.array([0.45, 0.75, 0.25]))
WALL_GAP_X, WALL_CLEAR_Z = 0.15, 0.12  # |x| < 0.15 is between the bins, needs z above the walls
OPEN_GAP = (0.04, 0.04)  # finger offset range of held families: open
PAPER_GAP = (0.0295, 0.04)  # touching the 6 cm cube to open
REST_Z = 0.03  # cube centre at rest on the floor
# Grasp-site height ranges; the cube top is at 0.06, the fingertips 4 cm below the site
GROUND_H = {"ground_grasp": (0.045, 0.06), "ground_range": (0.045, 0.15), "above": (0.08, 0.15)}
GROUND_GAP = {"ground_grasp": PAPER_GAP, "ground_range": PAPER_GAP, "above": OPEN_GAP}
GROUND = {"grasp": ("ground_grasp",), "range": ("ground_range",), "both": ("ground_grasp", "above")}
MAX_START_MOVE = 0.005  # m the cube may move in one held-still step: fingers not inside it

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


def make_held(
    env: ArmBinpickHard,
    ik: Callable,
    q0: jax.Array,
    key: jax.Array,
    box: tuple,
    gap: tuple = OPEN_GAP,
) -> dict:
    """Grasp site at a box point, cube centred between the fingers, aligned with the hand."""
    k_hand, k_goal = jax.random.split(key)
    k_gap = jax.random.fold_in(key, 1)  # leaves the open-finger bank unchanged
    hand = jax.random.uniform(k_hand, (3,), minval=box[0], maxval=box[1])
    j, err, cos_tilt = ik(hand, q0)
    offset = jax.random.uniform(k_gap, (), minval=gap[0], maxval=gap[1])
    q = q0.at[ACT].set(j).at[21:23].set(offset)
    ps = env.pipeline_init(q, jnp.zeros(env.sys.qd_size()))  # forward kinematics only
    quat = jnp.roll(Rotation.from_matrix(ps.site_xmat[0].reshape(3, 3)).as_quat(), 1)  # wxyz
    q = q.at[0:3].set(ps.site_xpos[0]).at[3:7].set(quat)
    return {"q": q, "target": sample_target(env, k_goal), "err": err, "cos_tilt": cos_tilt}


def make_ground(
    env: ArmBinpickHard, ik: Callable, q0: jax.Array, key: jax.Array, h: tuple, gap: tuple
) -> dict:
    """Cube at rest at its standard spawn xy, faces turned to the fingers; site above its centre."""
    k_state, k_h, k_goal = jax.random.split(key, 3)
    k_gap = jax.random.fold_in(key, 1)
    cube = env._get_initial_state(k_state)[0][:3].at[2].set(REST_Z)
    site = cube.at[2].set(jax.random.uniform(k_h, (), minval=h[0], maxval=h[1]))
    j, err, cos_tilt = ik(site, q0)
    offset = jax.random.uniform(k_gap, (), minval=gap[0], maxval=gap[1])
    q = q0.at[ACT].set(j).at[21:23].set(offset)
    ps = env.pipeline_init(q, jnp.zeros(env.sys.qd_size()))
    fingers = ps.x.pos[10] - ps.x.pos[9]
    yaw = jnp.arctan2(fingers[1], fingers[0])
    quat = jnp.array([jnp.cos(yaw / 2), 0.0, 0.0, jnp.sin(yaw / 2)])  # wxyz, about z
    q = q.at[0:3].set(cube).at[3:7].set(quat)
    # One step with the arm held and the fingers open: a cube that moves started inside a finger
    ctrl = jnp.concatenate([q[14:21], jnp.full(2, 255.0)])
    ps = env.pipeline_step(env.pipeline_init(q, jnp.zeros(env.sys.qd_size())), ctrl)
    return {
        "q": q,
        "target": sample_target(env, k_goal),
        "err": err,
        "cos_tilt": cos_tilt,
        "moved": jnp.linalg.norm(ps.q[:3] - cube),
    }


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


def keep_paper_reaching(o: dict) -> np.ndarray:
    """IK ok and the cube not inside a bin wall: low starts only inside the bins."""
    cube = o["q"][:, :3]
    return ik_ok(o) & ((np.abs(cube[:, 0]) >= WALL_GAP_X) | (cube[:, 2] >= WALL_CLEAR_Z))


def keep_held(o: dict, near: bool) -> np.ndarray:
    """IK ok; for near_goal also the cube within NEAR_DIST of its target."""
    ok = ik_ok(o)
    if near:
        d = np.linalg.norm(o["q"][:, :2] - o["target"][:, :2], axis=-1)
        ok &= (d > NEAR_DIST[0]) & (d < NEAR_DIST[1])
    return ok


def keep_ground(o: dict) -> np.ndarray:
    """IK ok and the cube not pushed by the start pose."""
    return ik_ok(o) & (o["moved"] < MAX_START_MOVE)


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
    parser.add_argument("--style", choices=("away", "paper"), default="away")
    parser.add_argument("--ground", choices=("none", *GROUND), default="none")
    args = parser.parse_args()

    with open(args.config, "rb") as f:
        cfg = ConfigDict(tomllib.load(f))["environment"]
    cfg.nr_envs = cfg.nr_eval_envs = CHUNK  # Warp's shared contact buffer is sized from this
    env = ArmBinpickHard(cfg)

    # Joints 3, 5, 7 at the values the action fixes; the XML qpos0 has them all at 0
    q0 = env.sys.init_q.at[14:23].set(jnp.array(cfg.spawn.arm_q))
    ik = make_ik(env)

    paper = args.style == "paper"
    gap = PAPER_GAP if paper else OPEN_GAP
    if paper:
        reaching = (lambda k: make_held(env, ik, q0, k, PAPER_REACH_BOX, gap), keep_paper_reaching)
    else:
        reaching = (lambda k: make_reaching(env, ik, q0, k, REACH_BOX), keep_reaching)
    makers = {
        "eval": (lambda k: make_eval(env, k), keep_eval),
        "reaching": reaching,
        "stable_grasp": (
            lambda k: make_held(env, ik, q0, k, STABLE_BOX, gap),
            lambda o: keep_held(o, near=False),
        ),
        "near_goal": (
            lambda k: make_held(env, ik, q0, k, NEAR_BOX, gap),
            lambda o: keep_held(o, near=True),
        ),
    }
    names = FAMILIES
    keys = list(jax.random.split(jax.random.PRNGKey(args.seed), len(FAMILIES)))
    for name in GROUND.get(args.ground, ()):
        makers[name] = (
            lambda k, h=GROUND_H[name], g=GROUND_GAP[name]: make_ground(env, ik, q0, k, h, g),
            keep_ground,
        )
        # fold_in leaves the keys, so the rows, of the first four families unchanged
        keys.append(jax.random.fold_in(jax.random.PRNGKey(args.seed), 100 + len(names)))
        names = (*names, name)
    qs, targets, families = [], [], []
    for i, (name, key) in enumerate(zip(names, keys)):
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
        family_names=np.array(names),
    )
    print(f"saved {sum(len(q) for q in qs)} configs to {args.out}")


if __name__ == "__main__":
    main()
