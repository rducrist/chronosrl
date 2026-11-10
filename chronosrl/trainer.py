"""Off-policy training loop: data collection, replay, actor/critic/entropy updates, evaluation."""

from __future__ import annotations

import os

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import math
import pickle
import shutil
import time
from typing import TYPE_CHECKING, Any

import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax.training.train_state import TrainState

import wandb
from chronosrl.networks import Policy
from chronosrl.relabeling import make_relabel_fn
from chronosrl.replay_buffer import ReplayBuffer

if TYPE_CHECKING:
    from ml_collections import config_dict

    # Carry of the training scan: (policy_state, critic_state, alpha_state, env_state,
    # buffer_state, key). The env state type depends on the environment.
    TrainingCarry = tuple[TrainState, TrainState, TrainState, Any, dict[str, jax.Array], jax.Array]


class Trainer:
    """Trains a policy that outputs action chunks against a pluggable critic algorithm."""

    def __init__(
        self,
        config: config_dict.ConfigDict,
        algorithm_class: type,
        train_env: Any,
        eval_env: Any,
        run_path: str,
    ) -> None:
        """Build the networks, optimizers, replay buffer and relabeling function.

        Args:
            config: Full config with `runner`, `algorithm` and `environment` sections.
            algorithm_class: Algorithm (e.g. SRL, CRL), built as
                `algorithm_class(config.algorithm, train_env)`; provides the critic, its loss
                and the actor's value estimate.
            train_env: Batched training environment.
            eval_env: Batched evaluation environment.
            run_path: Directory where the model checkpoint is saved.
        """
        self.train_env = train_env
        self.eval_env = eval_env
        self.run_path = run_path
        self.save_model = config.runner.save_model
        self.checkpoint_every = config.runner.checkpoint_every
        self.track_wandb = config.runner.track_wandb
        self.seed = config.environment.seed
        self.nr_envs = config.environment.nr_envs
        self.nr_eval_envs = config.environment.nr_eval_envs
        self.episode_length = config.environment.episode_length
        self.total_timesteps = config.algorithm.total_timesteps
        self.nr_epochs = config.algorithm.nr_epochs
        self.unroll_length = config.algorithm.unroll_length
        self.min_replay_size = config.algorithm.min_replay_size
        self.nr_windows = (
            self.nr_envs if config.algorithm.nr_windows == -1 else config.algorithm.nr_windows
        )
        self.batch_size = config.algorithm.batch_size
        self.nr_sgd_batches = config.algorithm.nr_sgd_batches
        self.learning_rate = config.algorithm.learning_rate
        self.action_chunk_length = config.algorithm.action_chunk_length
        self.goal_sequence_length = config.algorithm.goal_sequence_length
        self.state_dim = train_env.state_dim
        self.action_size = train_env.action_size
        self.goal_size = train_env.goal_indices[1] - train_env.goal_indices[0]
        self.nr_waypoints = getattr(train_env, "nr_waypoints", 1)
        self.target_entropy = (
            config.algorithm.entropy_per_action_dim * self.action_size * self.action_chunk_length
        )
        self.env_steps_per_training_step = self.unroll_length * self.nr_envs
        self.nr_prefill_steps = self.min_replay_size // self.unroll_length
        self.nr_training_steps_per_epoch = (
            self.total_timesteps - self.min_replay_size * self.nr_envs
        ) // (self.nr_epochs * self.env_steps_per_training_step)

        self.key = jax.random.PRNGKey(self.seed)
        self.key, policy_key, critic_key = jax.random.split(self.key, 3)

        self.algorithm = algorithm_class(config.algorithm, train_env)
        # The policy outputs a whole action chunk, flattened.
        self.policy = Policy(
            self.action_size * self.action_chunk_length,
            config.algorithm.width,
            config.algorithm.depth,
        )

        self.policy_state = TrainState.create(
            apply_fn=self.policy.apply,
            params=self.policy.init(
                policy_key, train_env.policy_observation(jnp.ones((1, train_env.observation_size)))
            ),
            tx=optax.adam(self.learning_rate),
        )
        self.critic_state = TrainState.create(
            apply_fn=self.algorithm.critic.apply,
            params=self.algorithm.critic.init(
                critic_key,
                jnp.ones((1, self.state_dim)),
                jnp.ones((1, self.action_size * self.action_chunk_length)),
                jnp.ones((1, self.goal_size * (self.nr_waypoints - 1 + self.goal_sequence_length))),
            ),
            tx=optax.adam(self.learning_rate),
        )
        self.alpha_state = TrainState.create(
            apply_fn=None, params={"log_alpha": jnp.zeros(())}, tx=optax.adam(self.learning_rate)
        )

        dummy_transition = {
            "observation": jnp.zeros(train_env.observation_size),
            "action": jnp.zeros(self.action_size),
            "discount": 0.0,
            "truncation": 0.0,
            "seed": 0.0,
            "cost": 0.0,
        }
        self.replay_buffer = ReplayBuffer(
            dummy_transition,
            self.nr_envs,
            config.algorithm.max_replay_size,
            config.algorithm.window,
            self.nr_windows,
        )
        # Relabels each sampled window independently (vmapped over windows).
        self.relabel = jax.vmap(
            make_relabel_fn(config.algorithm, train_env, self.algorithm.occupancy_edges)
        )

        if self.save_model:
            os.makedirs(self.run_path, exist_ok=True)

    def act(
        self,
        policy_params: Any,
        env_state: Any,
        chunk: jax.Array,
        chunk_index: jax.Array,
        key: jax.Array | None,
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        """Return each env's next action, drawing a new action chunk when one is needed.

        Args:
            policy_params: Policy network parameters.
            env_state: Batched environment state.
            chunk: Current action chunks, shape (nr_envs, action_chunk_length, action_size).
            chunk_index: Index of the next action within each chunk, shape (nr_envs,).
            key: PRNG key for a stochastic policy, or None to use the mean action.

        Returns:
            The actions (nr_envs, action_size), the updated chunks and the next chunk indices.
        """
        mean, log_std = self.policy.apply(
            policy_params, self.train_env.policy_observation(env_state.obs)
        )
        new_chunk = jnp.tanh(
            mean if key is None else mean + jnp.exp(log_std) * jax.random.normal(key, mean.shape)
        )
        # Start a fresh chunk at episode starts and after a done (autoreset).
        chunk_index = jnp.where(
            (env_state.info["steps"] == 0) | (env_state.done > 0), 0, chunk_index
        )
        chunk = jnp.where((chunk_index == 0)[:, None, None], new_chunk.reshape(chunk.shape), chunk)
        return (
            chunk[jnp.arange(chunk.shape[0]), chunk_index],
            chunk,
            (chunk_index + 1) % self.action_chunk_length,
        )

    def evaluate(self, policy_params: Any, key: jax.Array) -> dict[str, jax.Array]:
        """Run one episode per eval env with the mean policy and return the eval metrics."""

        def step(
            carry: tuple[Any, jax.Array, jax.Array], _
        ) -> tuple[tuple[Any, jax.Array, jax.Array], None]:
            env_state, chunk, chunk_index = carry
            action, chunk, chunk_index = self.act(
                policy_params, env_state, chunk, chunk_index, None
            )
            return (self.eval_env.step(env_state, action), chunk, chunk_index), None

        env_state = self.eval_env.reset(jax.random.split(key, self.nr_eval_envs))
        chunk = jnp.zeros((self.nr_eval_envs, self.action_chunk_length, self.action_size))
        chunk_index = jnp.zeros((self.nr_eval_envs,), dtype=jnp.int32)
        (env_state, _, _), _ = jax.lax.scan(
            step, (env_state, chunk, chunk_index), None, length=self.episode_length
        )
        return self.eval_env.evaluation_metrics(env_state)

    def train(self):
        """Prefill the replay buffer, then alternate evaluation and training epochs."""
        # Structure: each jitted training_epoch scans training_step; each training_step
        # collects unroll_length steps per env, inserts them into the buffer, samples
        # minibatches and scans `update` over them.

        def collect(
            policy_params: Any, env_state: Any, key: jax.Array
        ) -> tuple[Any, dict[str, jax.Array]]:
            """Step the train envs; transitions are shaped (unroll_length, nr_envs, ...)."""

            def step(
                carry: tuple[Any, jax.Array, jax.Array, jax.Array], _
            ) -> tuple[tuple[Any, jax.Array, jax.Array, jax.Array], dict[str, jax.Array]]:
                env_state, chunk, chunk_index, key = carry
                key, subkey = jax.random.split(key)
                action, chunk, chunk_index = self.act(
                    policy_params, env_state, chunk, chunk_index, subkey
                )
                next_env_state = self.train_env.step(env_state, action)
                # Truncation is read from the pre-step state, so an episode's truncation
                # flag lands on the transition after its done one (see relabeling).
                transition = {
                    "observation": env_state.obs,
                    "action": action,
                    "discount": 1.0 - next_env_state.done,
                    "truncation": env_state.info["truncation"],
                    "seed": env_state.info["seed"],
                    "cost": next_env_state.reward,
                }
                return (next_env_state, chunk, chunk_index, key), transition

            chunk = jnp.zeros((self.nr_envs, self.action_chunk_length, self.action_size))
            chunk_index = jnp.zeros((self.nr_envs,), dtype=jnp.int32)
            (env_state, _, _, _), transitions = jax.lax.scan(
                step, (env_state, chunk, chunk_index, key), None, length=self.unroll_length
            )
            return env_state, transitions

        def sample_batches(
            buffer_state: dict[str, jax.Array], key: jax.Array
        ) -> dict[str, jax.Array]:
            """Sample relabeled minibatches shaped (nr_batches, batch_size, ...)."""
            sample_key, relabel_key, permutation_key, selection_key = jax.random.split(key, 4)
            windows = self.replay_buffer.sample(buffer_state, sample_key)
            batches = self.relabel(windows, jax.random.split(relabel_key, self.nr_windows))
            # Merge the window axis into the sample axis: (nr_windows * T, ...).
            batches = jax.tree_util.tree_map(lambda x: x.reshape((-1,) + x.shape[2:]), batches)
            nr_samples = batches["valid"].shape[0]
            nr_batches = nr_samples // self.batch_size
            # Shuffle, dropping the samples that do not fill a full batch.
            permutation = jax.random.permutation(permutation_key, nr_samples)[
                : nr_batches * self.batch_size
            ]
            batches = jax.tree_util.tree_map(
                lambda x: x[permutation].reshape((nr_batches, self.batch_size) + x.shape[1:]),
                batches,
            )
            if self.nr_sgd_batches != -1:
                selection = jax.random.permutation(selection_key, nr_batches)[: self.nr_sgd_batches]
                batches = jax.tree_util.tree_map(lambda x: x[selection], batches)
            return batches

        def update(
            carry: tuple[TrainState, TrainState, TrainState, jax.Array], batch: dict[str, jax.Array]
        ) -> tuple[tuple[TrainState, TrainState, TrainState, jax.Array], dict[str, jax.Array]]:
            """One gradient step on the critic, then the policy, then the entropy coefficient."""
            policy_state, critic_state, alpha_state, key = carry
            key, actor_key = jax.random.split(key)

            # Critic
            (_, critic_metrics), critic_gradients = jax.value_and_grad(
                self.algorithm.critic_loss, has_aux=True
            )(critic_state.params, batch)
            critic_state = critic_state.apply_gradients(grads=critic_gradients)

            # Policy
            observation = batch["observation"]
            state = observation[:, : self.state_dim]
            # The commanded goal, repeated for every step of the critic's goal sequence.
            waypoints = observation[:, self.state_dim :]
            goal = jnp.concatenate(
                [
                    waypoints[:, : -self.goal_size],
                    jnp.tile(waypoints[:, -self.goal_size :], (1, self.goal_sequence_length)),
                ],
                axis=-1,
            )
            alpha = jnp.exp(alpha_state.params["log_alpha"])

            def policy_loss_fn(policy_params: Any) -> tuple[jax.Array, tuple[jax.Array, jax.Array]]:
                mean, log_std = self.policy.apply(
                    policy_params, self.train_env.policy_observation(observation)
                )
                std = jnp.exp(log_std)
                x = mean + std * jax.random.normal(actor_key, mean.shape)
                action = jnp.tanh(x)
                # Gaussian log-prob with the tanh change-of-variables correction.
                log_prob = jnp.sum(
                    jax.scipy.stats.norm.logpdf(x, loc=mean, scale=std)
                    - jnp.log(1.0 - action**2 + 1e-6),
                    axis=-1,
                )
                q = self.algorithm.actor_value(critic_state.params, state, action, goal, batch)
                return jnp.mean(alpha * log_prob - q), (log_prob, q)

            (policy_loss, (log_prob, q)), policy_gradients = jax.value_and_grad(
                policy_loss_fn, has_aux=True
            )(policy_state.params)
            policy_state = policy_state.apply_gradients(grads=policy_gradients)

            # Entropy coefficient
            def alpha_loss_fn(params: dict[str, jax.Array]) -> jax.Array:
                return jnp.mean(
                    jnp.exp(params["log_alpha"])
                    * jax.lax.stop_gradient(-log_prob - self.target_entropy)
                )

            alpha_gradients = jax.grad(alpha_loss_fn)(alpha_state.params)
            alpha_state = alpha_state.apply_gradients(grads=alpha_gradients)

            metrics = {
                **critic_metrics,
                "loss/policy_loss": policy_loss,
                "q_value/q_value": jnp.mean(q),
                "entropy/entropy": -jnp.mean(log_prob),
                "entropy/alpha": alpha,
                "labels/reached": jnp.mean(batch["is_event"]),
                "labels/valid": jnp.mean(batch["valid"]),
            }
            return (policy_state, critic_state, alpha_state, key), metrics

        def training_step(carry: TrainingCarry, _) -> tuple[TrainingCarry, dict[str, jax.Array]]:
            """Collect one unroll, insert it into the buffer and train on sampled batches."""
            policy_state, critic_state, alpha_state, env_state, buffer_state, key = carry
            key, collect_key, sample_key, update_key = jax.random.split(key, 4)
            env_state, transitions = collect(policy_state.params, env_state, collect_key)
            buffer_state = self.replay_buffer.insert(buffer_state, transitions)
            batches = sample_batches(buffer_state, sample_key)
            (policy_state, critic_state, alpha_state, _), metrics = jax.lax.scan(
                update, (policy_state, critic_state, alpha_state, update_key), batches
            )
            return (policy_state, critic_state, alpha_state, env_state, buffer_state, key), metrics

        @jax.jit
        def training_epoch(carry: TrainingCarry) -> tuple[TrainingCarry, dict[str, jax.Array]]:
            """Run nr_training_steps_per_epoch training steps; metrics are averaged."""
            carry, metrics = jax.lax.scan(
                training_step, carry, None, length=self.nr_training_steps_per_epoch
            )
            return carry, jax.tree_util.tree_map(jnp.mean, metrics)

        @jax.jit
        def prefill(
            policy_params: Any, env_state: Any, buffer_state: dict[str, jax.Array], key: jax.Array
        ) -> tuple[Any, dict[str, jax.Array]]:
            """Fill the buffer with nr_prefill_steps unrolls of the initial policy."""

            def step(
                carry: tuple[Any, dict[str, jax.Array], jax.Array], _
            ) -> tuple[tuple[Any, dict[str, jax.Array], jax.Array], None]:
                env_state, buffer_state, key = carry
                key, subkey = jax.random.split(key)
                env_state, transitions = collect(policy_params, env_state, subkey)
                return (env_state, self.replay_buffer.insert(buffer_state, transitions), key), None

            (env_state, buffer_state, _), _ = jax.lax.scan(
                step, (env_state, buffer_state, key), None, length=self.nr_prefill_steps
            )
            return env_state, buffer_state

        # Envs with a `coverage` method get the positions the critic trains on saved per epoch
        coverage = getattr(self.train_env, "coverage", None)

        @jax.jit
        def state_coverage(buffer_state: dict[str, jax.Array]) -> jax.Array:
            """Env coverage of the buffer, each row weighted by how often `sample` draws it."""
            weights = self.replay_buffer.row_weights(buffer_state)
            start = self.replay_buffer.columns["observation"]
            # Row chunks keep the sliced observations small next to the whole buffer
            size = math.gcd(self.replay_buffer.max_size, 1000)
            out = jax.eval_shape(
                coverage,
                jax.ShapeDtypeStruct((size, self.nr_envs, self.state_dim), jnp.float32),
                jax.ShapeDtypeStruct((size,), jnp.float32),
            )

            def chunk(total: jax.Array, row: jax.Array) -> tuple[jax.Array, None]:
                rows = jax.lax.dynamic_slice_in_dim(buffer_state["data"], row, size, axis=0)
                obs = rows[..., start : start + self.state_dim]
                return total + coverage(obs, jax.lax.dynamic_slice_in_dim(weights, row, size)), None

            rows = jnp.arange(0, self.replay_buffer.max_size, size)
            return jax.lax.scan(chunk, jnp.zeros(out.shape, out.dtype), rows)[0]

        evaluate = jax.jit(self.evaluate)
        self.key, env_key, eval_key, prefill_key, train_key = jax.random.split(self.key, 5)
        env_state = jax.jit(self.train_env.reset)(jax.random.split(env_key, self.nr_envs))
        env_state, buffer_state = prefill(
            self.policy_state.params, env_state, self.replay_buffer.init(), prefill_key
        )
        carry = (
            self.policy_state,
            self.critic_state,
            self.alpha_state,
            env_state,
            buffer_state,
            train_key,
        )
        # From here on the env and buffer state only live in `carry`.
        del env_state, buffer_state
        env_steps = self.nr_prefill_steps * self.env_steps_per_training_step

        # Evaluate before every epoch and once more after the last one. `epoch` counts the
        # completed epochs, so an epoch's train line and the eval after it share the number.
        for epoch in range(self.nr_epochs + 1):
            eval_key, subkey = jax.random.split(eval_key)
            self.log(
                {
                    "eval/" + name: value
                    for name, value in evaluate(carry[0].params, subkey).items()
                },
                env_steps,
                epoch,
            )
            if epoch == self.nr_epochs:
                break
            start_time = time.time()
            carry, metrics = training_epoch(carry)
            metrics = jax.tree_util.tree_map(
                lambda x: np.asarray(x).item(),
                {**metrics, **self.train_env.training_metrics(carry[3])},
            )
            env_steps += self.nr_training_steps_per_epoch * self.env_steps_per_training_step
            metrics["time/sps"] = (
                self.nr_training_steps_per_epoch
                * self.env_steps_per_training_step
                / (time.time() - start_time)
            )
            self.log(metrics, env_steps, epoch + 1)
            if self.save_model:
                # model.pkl always holds the latest epoch; every `checkpoint_every` epochs
                # (and after the last one) it is also kept as checkpoints/epoch_<N>.pkl
                model_path = os.path.join(self.run_path, "model.pkl")
                with open(model_path, "wb") as f:
                    pickle.dump(
                        jax.device_get(
                            {
                                "policy": carry[0].params,
                                "critic": carry[1].params,
                                "alpha": carry[2].params,
                            }
                        ),
                        f,
                    )
                completed = epoch + 1
                if self.checkpoint_every > 0 and (
                    completed % self.checkpoint_every == 0 or completed == self.nr_epochs
                ):
                    checkpoint_dir = os.path.join(self.run_path, "checkpoints")
                    os.makedirs(checkpoint_dir, exist_ok=True)
                    shutil.copyfile(
                        model_path, os.path.join(checkpoint_dir, f"epoch_{completed:03d}.pkl")
                    )
                if coverage is not None:
                    coverage_dir = os.path.join(self.run_path, "coverage")
                    os.makedirs(coverage_dir, exist_ok=True)
                    np.savez_compressed(
                        os.path.join(coverage_dir, f"epoch_{completed:03d}.npz"),
                        counts=np.asarray(state_coverage(carry[4])),
                    )

    def log(self, metrics: dict[str, float | jax.Array], step: int, epoch: int):
        """Print metrics to stdout and, if enabled, log them to wandb."""
        print(
            f"epoch {epoch:>4}/{self.nr_epochs} | step {step:>11} | "
            + " | ".join(f"{name} {value:.4g}" for name, value in sorted(metrics.items())),
            flush=True,
        )
        if self.track_wandb:
            wandb.log({"global_step": step, "epoch": epoch, **metrics})
