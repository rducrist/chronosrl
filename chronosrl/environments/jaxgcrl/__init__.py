"""JaxGCRL-style environments: task registry, SGS reset sampling and env construction."""

import jax
import jax.numpy as jnp
from brax import envs
from brax.envs.base import State, Wrapper
from ml_collections import ConfigDict
from mujoco import mjx

from chronosrl.environments.jaxgcrl.ant_maze import AntMaze
from chronosrl.environments.jaxgcrl.humanoid import Humanoid, HumanoidMaze
from chronosrl.environments.jaxgcrl.manipulation.arm_binpick_hard import ArmBinpickHard
from chronosrl.environments.jaxgcrl.manipulation.arm_envs import ArmEnvs
from chronosrl.environments.jaxgcrl.manipulation.arm_push_easy import ArmPushEasy

# brax 0.10.1 still calls mjx.ncon, which MuJoCo 3.2 removed
if not hasattr(mjx, "ncon"):
    mjx.ncon = lambda sys: mjx.make_data(sys).ncon

TASKS = {
    "ant_u4_maze": lambda config: AntMaze("u4_maze"),
    "ant_big_maze": lambda config: AntMaze("big_maze"),
    "ant_hardest_maze": lambda config: AntMaze("hardest_maze"),
    "ant_u5_maze": lambda config: AntMaze("u5_maze"),
    "humanoid": lambda config: Humanoid(),
    "humanoid_u_maze": lambda config: HumanoidMaze("u_maze"),
    "humanoid_big_maze": lambda config: HumanoidMaze("big_maze"),
    "arm_push_easy": lambda config: ArmPushEasy(config),
    "arm_binpick_hard": lambda config: ArmBinpickHard(config),
}


class SGSWrapper(Wrapper):
    """Success Guided Sampling over the reset bank (Zhang et al., arXiv 2610.12465).

    Wraps the batched train env. Keeps each bank row's last ``history`` episode outcomes in
    info["sgs"] (shared, not batched) and draws every env's next bank row from a softmax over
    a Beta-shaped score of the row's success rate.
    """

    def __init__(self, env: Wrapper, config: ConfigDict):
        """``config`` is the ``environment.sgs`` section of the experiment config."""
        super().__init__(env)
        self.history = config.history
        self.t, self.kappa, self.eps = config.t, config.kappa, config.eps
        self.temperature = max(config.temperature, 1.0)  # the paper's T_eff = max(T, 1)
        self.size = self.unwrapped.bank_size
        self.family = self.unwrapped.bank_family
        self.nr_families = int(self.family.max()) + 1

    def _probs(self, p: jax.Array) -> jax.Array:
        """Sampling probability of each row given its success rate p."""
        w = (p + self.eps) ** (self.kappa * self.t) * (1 - p + self.eps) ** (
            self.kappa * (1 - self.t)
        )
        return jax.nn.softmax(jnp.log(jnp.maximum(w, self.eps)) / self.temperature)

    def _success_rate(self, sgs: dict) -> jax.Array:
        return sgs["outcomes"].sum(1) / jnp.clip(sgs["count"], 1, self.history)

    def _family_sum(self, x: jax.Array) -> jax.Array:
        return jax.ops.segment_sum(x, self.family, num_segments=self.nr_families)

    def reset(self, rng: jax.Array) -> State:
        """Uniform first and next bank rows for all envs, and an empty success table."""
        keys = jax.vmap(jax.random.split)(rng)  # (n, 2, 2)
        env_keys, key = keys[:, 0], keys[0, 1]
        key, sub, sub_next = jax.random.split(key, 3)
        nr_envs = rng.shape[0]
        idx = jax.random.randint(sub, (nr_envs,), 0, self.size)
        state = jax.vmap(self.unwrapped.reset_config)(env_keys, idx)
        # Drawn here too, so an episode that ends on its first step does not repeat its row
        next_config = jax.random.randint(sub_next, (nr_envs,), 0, self.size)
        sgs = {
            "outcomes": jnp.zeros((self.size, self.history)),
            "count": jnp.zeros(self.size, jnp.int32),
            "key": key,
        }
        return state.replace(info={**state.info, "next_config": next_config, "sgs": sgs})

    def step(self, state: State, action: jax.Array) -> State:
        """Step all envs, record the outcomes of ended episodes, draw every env's next row."""
        sgs = state.info["sgs"]
        # The table is not batched, so keep it out of the vmapped env step
        inner = state.replace(info={k: v for k, v in state.info.items() if k != "sgs"})
        state = self.env.step(inner, action)

        # Write each ended episode's outcome into its row's ring buffer.
        # Envs that did not end write to row `size`, which mode="drop" discards.
        ended = state.metrics["ended"] > 0
        row = jnp.where(ended, state.info["ended_config"], self.size)
        slot = sgs["count"][jnp.minimum(row, self.size - 1)] % self.history
        outcomes = sgs["outcomes"].at[row, slot].set(state.metrics["episode_success"], mode="drop")
        count = sgs["count"].at[row].add(1, mode="drop")
        sgs = {**sgs, "outcomes": outcomes, "count": count}

        # Next bank row for every env; the env only uses it when its episode ends
        key, sub = jax.random.split(sgs["key"])
        probs = self._probs(self._success_rate(sgs))
        next_config = jax.random.choice(sub, self.size, shape=ended.shape, p=probs)
        return state.replace(
            info={**state.info, "next_config": next_config, "sgs": {**sgs, "key": key}}
        )

    def training_metrics(self, state: State) -> dict:
        """The env's training metrics plus per-family success rates and sampling shares."""
        sgs = state.info["sgs"]
        p = self._success_rate(sgs)
        rows = self._family_sum(jnp.ones(self.size))
        success = self._family_sum(p) / rows  # mean success rate of each family
        share = self._family_sum(self._probs(p))  # probability of drawing each family
        metrics = {**self.env.training_metrics(state), "sgs/visited": jnp.mean(sgs["count"] > 0)}
        for i in range(self.nr_families):
            metrics[f"sgs/success_{i}"] = success[i]
            metrics[f"sgs/share_{i}"] = share[i]
        return metrics


class EvalWrapper(envs.training.EvalWrapper):
    """brax's EvalWrapper with episode lengths counted for envs that autoreset inside step."""

    def step(self, state: State, action: jax.Array) -> State:
        """Step and accumulate eval metrics."""
        # brax reads the episode length from info["steps"], which the arm envs zero on the step
        # their episode ends (they autoreset inside step), so count the active steps instead
        previous = state.info["eval_metrics"]
        state = super().step(state, action)
        episode_steps = previous.episode_steps + previous.active_episodes
        state.info["eval_metrics"] = state.info["eval_metrics"].replace(episode_steps=episode_steps)
        return state

    def evaluation_metrics(self, state: State) -> dict:
        """Time at goal, goal reached and episode length, averaged over eval envs."""
        metrics = state.info["eval_metrics"]
        success = metrics.episode_metrics["success"]
        return {
            "time_at_goal": jnp.mean(success),
            "goal_reached": jnp.mean(success > 0),
            "episode_length": jnp.mean(metrics.episode_steps),
        }


# Hyperparameters live in configs/<environment_name>.toml
def eval_config(config: ConfigDict) -> ConfigDict:
    """Copy of the env ``config`` for eval.

    Uses ``task.eval_goal_radius`` as ``task.goal_radius`` and the standard reset (no bank).
    """
    config = config.copy_and_resolve_references()
    if "task" in config and "eval_goal_radius" in config.task:
        config.task.goal_radius = config.task.eval_goal_radius
    if "spawn" in config and "bank" in config.spawn:
        config.spawn.bank = ""
    return config


def create_env(config: ConfigDict) -> tuple[envs.Env, EvalWrapper]:
    """Batched train and eval envs; the arm train env samples resets with SGS when it has a bank."""
    env_config = config.environment
    task = TASKS[env_config.name]
    train_env, eval_env = task(env_config), task(eval_config(env_config))
    if isinstance(train_env, ArmEnvs):
        use_bank = train_env.use_bank
        # The arm envs truncate and autoreset inside their own step
        train_env, eval_env = (
            envs.training.VmapWrapper(train_env),
            envs.training.VmapWrapper(eval_env),
        )
        if use_bank:
            train_env = SGSWrapper(train_env, env_config.sgs)
    else:
        train_env = envs.training.wrap(train_env, episode_length=env_config.episode_length)
        eval_env = envs.training.wrap(eval_env, episode_length=env_config.episode_length)
    return train_env, EvalWrapper(eval_env)
