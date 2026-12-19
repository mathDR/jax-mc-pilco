"""Methods to train Flows and generate data."""

from collections.abc import Callable
from typing import Any, TypeVar, cast

import equinox as eqx
import jax
import jax.numpy as jnp
import jaxtyping as jtp
import optax
import paramax
import tqdm
from beartype import beartype

from jax_mc_pilco.model_learning.flow_model import LatentFlowWorldModel
from jax_mc_pilco.policy_learning.action_flows import ActionFlow, Critic
from jax_mc_pilco.training.loss import (
    batched_act_trajectory_loss,
    batched_actor_critic_imagination_loss,
    batched_wm_trajectory_loss,
)
from jax_mc_pilco.training.training_utils import count_fruitless

NUM_BURN_IN_STEPS = 10

ModelT = TypeVar("ModelT", bound=eqx.Module)
BatchLossFn = Callable[[jtp.PyTree, jtp.Key[jtp.Array, ""], dict[str, jax.Array]], jtp.Float[jtp.Array, ""]]


def _iter_prefetched_chunks(
    sample_cpu_fn: Callable[[jtp.PyTree, jtp.Key[jtp.Array, ""]], dict[str, jax.Array]],
    buffer_state: jtp.PyTree,
    epoch_key: jtp.Key[jtp.Array, ""],
    total_steps: int,
    chunk_size: int = 8,
) -> Any:
    """Yield `(chunk_loss_keys, gpu_exp_chunk)` by sampling `chunk_size` batches on CPU via vmap."""
    cpu_device = jax.devices("cpu")[0]
    gpu_device = jax.devices()[0]

    # Vectorized CPU sampler: samples `N` batches in parallel in host RAM
    @jax.jit(device=cpu_device)
    def sample_chunk_cpu(
        buf_state: jtp.PyTree,
        sample_keys: jtp.Key[jtp.Array, " chunk"],
    ) -> dict[str, jax.Array]:
        return jax.vmap(sample_cpu_fn, in_axes=(None, 0))(buf_state, sample_keys)

    step_keys = jax.random.split(epoch_key, total_steps)
    for start in range(0, total_steps, chunk_size):
        chunk_keys = step_keys[start : start + chunk_size]
        sample_keys, loss_keys = jax.vmap(jax.random.split)(chunk_keys).swapaxes(0, 1)

        sample_keys_cpu = jax.device_put(sample_keys, cpu_device)
        exp_chunk_cpu = sample_chunk_cpu(buffer_state, sample_keys_cpu)
        exp_chunk_gpu = jax.device_put(exp_chunk_cpu, gpu_device)

        yield loss_keys, exp_chunk_gpu


def _compute_epoch_steps(buffer: Any, buffer_state: Any) -> int:
    """Compute default gradient steps per epoch from Flashbax buffer shapes."""
    B, T = buffer_state.experience["obs"].shape[:2]

    # Probe sample_batch_size and sample_sequence_length without executing computation
    sample_shape = jax.eval_shape(buffer.sample, buffer_state, jax.random.key(0))
    batch_size, seq_len = sample_shape.experience["obs"].shape[:2]

    chunks_per_traj = max(1, int(T) // int(seq_len))
    return max(1, (int(B) * chunks_per_traj) // int(batch_size))


def _build_supervised_step_fns(
    train_buffer: Any,
    val_buffer: Any,
    batch_loss_fn: BatchLossFn,
    optimizer: optax.GradientTransformation,
) -> tuple[
    Callable[[jtp.PyTree, jtp.Key[jtp.Array, ""]], dict[str, jax.Array]],
    Callable[[jtp.PyTree, jtp.Key[jtp.Array, ""]], dict[str, jax.Array]],
    Callable[
        [jtp.PyTree, optax.OptState, jtp.Key[jtp.Array, " chunk"], dict[str, jax.Array]],
        tuple[jtp.PyTree, optax.OptState, jtp.Float[jtp.Array, " chunk"]],
    ],
    Callable[
        [jtp.PyTree, jtp.Key[jtp.Array, " chunk"], dict[str, jax.Array]],
        jtp.Float[jtp.Array, " chunk"],
    ],
]:
    """Build CPU-pinned buffer samplers and GPU-jitted chunked model update/eval functions."""
    cpu_device = jax.devices("cpu")[0]

    @jax.jit(device=cpu_device)
    def sample_train_cpu(buf_state: jtp.PyTree, sample_key: jtp.Key[jtp.Array, ""]) -> dict[str, jax.Array]:
        return cast(dict[str, jax.Array], train_buffer.sample(buf_state, sample_key).experience)

    @jax.jit(device=cpu_device)
    def sample_val_cpu(buf_state: jtp.PyTree, sample_key: jtp.Key[jtp.Array, ""]) -> dict[str, jax.Array]:
        return cast(dict[str, jax.Array], val_buffer.sample(buf_state, sample_key).experience)

    @eqx.filter_jit
    def train_chunk(
        params: jtp.PyTree,
        opt_state: optax.OptState,
        loss_keys: jtp.Key[jtp.Array, " chunk"],
        exp_chunk: dict[str, jax.Array],
    ) -> tuple[jtp.PyTree, optax.OptState, jtp.Float[jtp.Array, " chunk"]]:
        def step_fn(
            carry: tuple[jtp.PyTree, optax.OptState],
            step_inputs: tuple[jtp.PRNGKeyArray, dict[str, jax.Array]],
        ) -> tuple[tuple[jtp.PyTree, optax.OptState], jtp.Float[jtp.Array, ""]]:
            cur_params, cur_opt_state = carry
            loss_key, exp = step_inputs
            loss_value, grads = eqx.filter_value_and_grad(batch_loss_fn)(cur_params, loss_key, exp)
            updates, new_opt_state = optimizer.update(grads, cur_opt_state, params=cur_params)
            return (eqx.apply_updates(cur_params, updates), new_opt_state), loss_value

        (new_params, new_opt_state), chunk_losses = jax.lax.scan(step_fn, (params, opt_state), (loss_keys, exp_chunk))
        return new_params, new_opt_state, chunk_losses

    @eqx.filter_jit
    def eval_chunk(
        params: jtp.PyTree,
        loss_keys: jtp.Key[jtp.Array, " chunk"],
        exp_chunk: dict[str, jax.Array],
    ) -> jtp.Float[jtp.Array, " chunk"]:
        def eval_step_fn(
            step_inputs: tuple[jtp.PRNGKeyArray, dict[str, jax.Array]],
        ) -> jtp.Float[jtp.Array, ""]:
            loss_key, exp = step_inputs
            return batch_loss_fn(params, loss_key, exp)

        return cast(jtp.Float[jtp.Array, " chunk"], jax.lax.map(eval_step_fn, (loss_keys, exp_chunk)))

    return sample_train_cpu, sample_val_cpu, train_chunk, eval_chunk


def _run_supervised_training(
    key: jtp.Key[jtp.Array, ""],
    train_data: tuple[Any, Any],
    val_data: tuple[Any, Any],
    model: ModelT,
    make_loss_fn: Callable[[ModelT], BatchLossFn],
    optimizer: optax.GradientTransformation | None = None,
    steps_per_epoch: int | None = None,
    val_steps_per_epoch: int | None = None,
    max_epochs: int = 1000,
    learning_rate: optax.ScalarOrSchedule = 3e-4,
    max_patience: int = 25,
    return_best: bool = True,
    show_progress: bool = True,
) -> tuple[ModelT, dict[str, list[float]]]:
    """Generic training loop with CPU-pinned replay buffers and early stopping."""
    cpu_device = jax.devices("cpu")[0]

    train_buffer, train_buffer_state = train_data
    val_buffer, val_buffer_state = val_data

    # Ensure the entire pixel replay buffers reside in system RAM, not GPU VRAM
    train_buffer_state = jax.device_put(train_buffer_state, cpu_device)
    val_buffer_state = jax.device_put(val_buffer_state, cpu_device)

    steps_per_epoch = steps_per_epoch or _compute_epoch_steps(train_buffer, train_buffer_state)
    val_steps_per_epoch = val_steps_per_epoch or _compute_epoch_steps(val_buffer, val_buffer_state)
    optimizer = optimizer or optax.chain(optax.clip_by_global_norm(1.0), optax.adam(learning_rate))

    params, static = eqx.partition(
        model,
        eqx.is_inexact_array,
        is_leaf=lambda leaf: isinstance(leaf, paramax.NonTrainable),
    )
    best_params = params
    opt_state = optimizer.init(params)

    sample_train_cpu, sample_val_cpu, train_chunk, eval_chunk = _build_supervised_step_fns(
        train_buffer=train_buffer,
        val_buffer=val_buffer,
        batch_loss_fn=make_loss_fn(static),
        optimizer=optimizer,
    )

    losses: dict[str, list[float]] = {"train": [], "val": []}
    loop = tqdm.tqdm(range(max_epochs), disable=not show_progress)

    for _ in loop:
        key, train_key, val_key = jax.random.split(key, 3)

        # Training epoch: prefetch 8 batches at a time on CPU, scan 8 steps on GPU
        epoch_train_losses = []
        for loss_keys, exp_chunk_gpu in _iter_prefetched_chunks(
            sample_train_cpu, train_buffer_state, train_key, steps_per_epoch, chunk_size=8
        ):
            params, opt_state, chunk_losses = train_chunk(params, opt_state, loss_keys, exp_chunk_gpu)
            epoch_train_losses.append(chunk_losses)

        train_loss = jnp.mean(jnp.concatenate(epoch_train_losses))

        # Validation epoch
        epoch_val_losses = []
        for loss_keys, exp_chunk_gpu in _iter_prefetched_chunks(
            sample_val_cpu, val_buffer_state, val_key, val_steps_per_epoch, chunk_size=8
        ):
            chunk_losses = eval_chunk(params, loss_keys, exp_chunk_gpu)
            epoch_val_losses.append(chunk_losses)

        val_loss = jnp.mean(jnp.concatenate(epoch_val_losses))

        losses["train"].append(float(train_loss.item()))
        losses["val"].append(float(val_loss.item()))

        loop.set_postfix({k: f"{v[-1]:.4f}" for k, v in losses.items()})
        if losses["val"][-1] == min(losses["val"]):
            best_params = params
        elif count_fruitless(losses["val"]) > max_patience:
            loop.set_postfix_str(f"{loop.postfix} (Max patience reached)")
            break

    final_params = best_params if return_best else params
    return eqx.combine(final_params, static), losses


@jtp.jaxtyped(typechecker=beartype)
def world_training_loop(
    key: jtp.Key[jtp.Array, ""],
    train_data: tuple[Any, Any],
    val_data: tuple[Any, Any],
    world_model: LatentFlowWorldModel,
    optimizer: optax.GradientTransformation | None = None,
    steps_per_epoch: int | None = None,
    val_steps_per_epoch: int | None = None,
    max_epochs: int = 1000,
    learning_rate: optax.ScalarOrSchedule = 3e-4,
    kl_scale: float = 0.1,
    free_nats: float = 1.0,
    max_patience: int = 25,
    return_best: bool = True,
    show_progress: bool = True,
) -> tuple[LatentFlowWorldModel, dict[str, list[float]]]:
    """Training loop for LatentFlowWorldModel using Flashbax trajectory buffers."""

    def make_wm_loss(static: LatentFlowWorldModel) -> BatchLossFn:
        def loss_fn(
            params: jtp.PyTree,
            loss_key: jtp.Key[jtp.Array, ""],
            exp: dict[str, jax.Array],
        ) -> jtp.Float[jtp.Array, ""]:
            return batched_wm_trajectory_loss(
                params,
                static,
                loss_key,
                exp["obs"],
                exp["action"],
                exp["reward"],
                exp["done"],
                kl_scale=kl_scale,
                free_nats=free_nats,
            )

        return loss_fn

    return _run_supervised_training(
        key=key,
        train_data=train_data,
        val_data=val_data,
        model=world_model,
        make_loss_fn=make_wm_loss,
        optimizer=optimizer,
        steps_per_epoch=steps_per_epoch,
        val_steps_per_epoch=val_steps_per_epoch,
        max_epochs=max_epochs,
        learning_rate=learning_rate,
        max_patience=max_patience,
        return_best=return_best,
        show_progress=show_progress,
    )


@jtp.jaxtyped(typechecker=beartype)
def policy_training_loop(
    key: jtp.Key[jtp.Array, ""],
    train_data: tuple[Any, Any],
    val_data: tuple[Any, Any],
    world_model: LatentFlowWorldModel,
    action_flow: ActionFlow,
    optimizer: optax.GradientTransformation | None = None,
    steps_per_epoch: int | None = None,
    val_steps_per_epoch: int | None = None,
    max_epochs: int = 1000,
    learning_rate: optax.ScalarOrSchedule = 3e-4,
    max_patience: int = 25,
    return_best: bool = True,
    show_progress: bool = True,
) -> tuple[ActionFlow, dict[str, list[float]]]:
    """Behavior-cloning training loop for ActionFlow using Flashbax trajectory buffers."""

    def make_policy_loss(act_static: ActionFlow) -> BatchLossFn:
        def loss_fn(
            params: jtp.PyTree,
            loss_key: jtp.Key[jtp.Array, ""],
            exp: dict[str, jax.Array],
        ) -> jtp.Float[jtp.Array, ""]:
            return batched_act_trajectory_loss(
                params,
                act_static,
                world_model,
                loss_key,
                exp["obs"],
                exp["action"],
                exp["done"],
            )

        return loss_fn

    return _run_supervised_training(
        key=key,
        train_data=train_data,
        val_data=val_data,
        model=action_flow,
        make_loss_fn=make_policy_loss,
        optimizer=optimizer,
        steps_per_epoch=steps_per_epoch,
        val_steps_per_epoch=val_steps_per_epoch,
        max_epochs=max_epochs,
        learning_rate=learning_rate,
        max_patience=max_patience,
        return_best=return_best,
        show_progress=show_progress,
    )


@jtp.jaxtyped(typechecker=beartype)
def latent_imagination_trajectory(
    action_params: ActionFlow,
    action_static: ActionFlow,
    world_model: LatentFlowWorldModel,
    key: jtp.Key[jtp.Array, ""],
    horizon: int,
    burn_in_obs: jtp.Float[jtp.Array, "burn_in_len C H W"],
    burn_in_actions: jtp.Float[jtp.Array, "burn_in_len action_dim"],
    burn_in_dones: jtp.Bool[jtp.Array, " burn_in_len"],
) -> tuple[
    jtp.Float[jtp.Array, "horizon_plus_1 latent_dim"],
    jtp.Float[jtp.Array, "horizon action_dim"],
    jtp.Float[jtp.Array, "horizon_plus_1 hidden_dim"],
    jtp.Float[jtp.Array, " horizon"],
]:
    """Burn in on observed pixel frames to infer (z_0, h_0), then imagine `horizon` steps."""
    action_flow = eqx.combine(action_params, action_static)

    # 1. Encode burn-in frames and infer posterior latent trajectory (frozen world model)
    embeds = jax.lax.stop_gradient(eqx.filter_vmap(world_model.encoder)(burn_in_obs[: NUM_BURN_IN_STEPS + 1]))
    init_hidden = jnp.zeros((world_model.dynamics.memory.hidden_size,), dtype=embeds.dtype)
    init_z = jnp.zeros((world_model.latent_dim,), dtype=embeds.dtype)

    def burn_in_fn(
        carry: tuple[jax.Array, jax.Array, jax.Array, jtp.PRNGKeyArray],
        inputs: tuple[jax.Array, jax.Array, jax.Array],
    ) -> tuple[tuple[jax.Array, jax.Array, jax.Array, jtp.PRNGKeyArray], None]:
        prev_z, prev_hidden, prev_done, step_key = carry
        embed_t, action_t, done_t = inputs

        prev_hidden = jnp.where(prev_done, 0.0, prev_hidden)
        prev_z = jnp.where(prev_done, 0.0, prev_z)

        next_key, post_key = jax.random.split(step_key)
        z_t, _ = jax.lax.stop_gradient(world_model.posterior_sample_and_log_prob(post_key, embed_t, prev_hidden))
        next_hidden = jax.lax.stop_gradient(world_model.step_hidden(z_t, action_t, prev_hidden))
        return (z_t, next_hidden, done_t, next_key), None

    key, burn_key = jax.random.split(key)
    (last_z, burn_in_hidden, last_done, _), _ = jax.lax.scan(
        burn_in_fn,
        (init_z, init_hidden, jnp.asarray(True), burn_key),
        (
            embeds[:NUM_BURN_IN_STEPS],
            burn_in_actions[:NUM_BURN_IN_STEPS],
            burn_in_dones[:NUM_BURN_IN_STEPS],
        ),
    )

    # Infer z_0 at the end of burn-in (t = NUM_BURN_IN_STEPS)
    burn_in_hidden = jnp.where(last_done, 0.0, burn_in_hidden)
    last_z = jnp.where(last_done, 0.0, last_z)

    key, z0_key, first_action_key = jax.random.split(key, 3)
    start_z, _ = jax.lax.stop_gradient(
        world_model.posterior_sample_and_log_prob(z0_key, embeds[NUM_BURN_IN_STEPS], burn_in_hidden)
    )

    # 2. Sample first imagined action a_0 ~ pi(a_0 | z_0, h_0)
    first_action, first_log_prob = action_flow.sample_and_log_prob(first_action_key, start_z, burn_in_hidden)

    # 3. Roll out `horizon` steps in latent space using prior flow
    def scan_fn(
        carry: tuple[jax.Array, jax.Array, jax.Array, jtp.PRNGKeyArray],
        _unused: None,
    ) -> tuple[
        tuple[jax.Array, jax.Array, jax.Array, jtp.PRNGKeyArray],
        tuple[jax.Array, jax.Array, jax.Array, jax.Array],
    ]:
        prev_z, prev_action, prev_hidden, step_key = carry
        next_key, state_key, action_key = jax.random.split(step_key, 3)

        next_z, next_hidden = world_model.predict_next_state_and_hidden(state_key, prev_z, prev_action, prev_hidden)
        next_action, next_log_prob = action_flow.sample_and_log_prob(action_key, next_z, next_hidden)
        return (next_z, next_action, next_hidden, next_key), (
            next_z,
            next_action,
            next_hidden,
            next_log_prob,
        )

    _, (future_zs, future_actions, future_hiddens, future_log_probs) = jax.lax.scan(
        scan_fn,
        (start_z, first_action, burn_in_hidden, key),
        xs=None,
        length=horizon,
    )

    zs = jnp.concatenate([start_z[None], future_zs], axis=0)
    hiddens = jnp.concatenate([burn_in_hidden[None], future_hiddens], axis=0)
    actions = jnp.concatenate([first_action[None], future_actions[:-1]], axis=0)
    log_probs = jnp.concatenate([first_log_prob[None], future_log_probs[:-1]], axis=0)

    return zs, actions, hiddens, log_probs


def _aggregate_imagination_metrics(
    epoch_metrics: dict[str, jax.Array],
    prefix: str,
    history: dict[str, list[float]],
) -> None:
    """Append epoch-averaged metrics into the history dictionary."""
    metric_keys = [
        ("actor_loss", "actor"),
        ("critic_loss", "critic"),
        ("mean_return", "return"),
        ("mean_reward", "reward"),
    ]
    for src_key, dst_suffix in metric_keys:
        history[f"{prefix}_{dst_suffix}"].append(float(epoch_metrics[src_key].item()))


def _build_imagination_step_fns(
    train_buffer: Any,
    val_buffer: Any,
    act_static: ActionFlow,
    crit_static: Critic,
    actor_optimizer: optax.GradientTransformation,
    critic_optimizer: optax.GradientTransformation,
    horizon: int,
    target_tau: float,
    gamma: float,
    lambda_: float,
    entropy_coef: float,
    huber_delta: float,
) -> tuple[
    Callable[[jtp.PyTree, jtp.Key[jtp.Array, ""]], dict[str, jax.Array]],
    Callable[[jtp.PyTree, jtp.Key[jtp.Array, ""]], dict[str, jax.Array]],
    Callable[
        [
            jtp.PyTree,
            jtp.PyTree,
            jtp.PyTree,
            jtp.PyTree,
            optax.OptState,
            LatentFlowWorldModel,
            jtp.Key[jtp.Array, ""],
            jax.Array,
            dict[str, jax.Array],
        ],
        tuple[
            jtp.PyTree,
            jtp.PyTree,
            jtp.PyTree,
            jtp.PyTree,
            optax.OptState,
            dict[str, jax.Array],
        ],
    ],
    Callable[
        [
            jtp.PyTree,
            jtp.PyTree,
            jtp.PyTree,
            LatentFlowWorldModel,
            jtp.Key[jtp.Array, ""],
            dict[str, jax.Array],
        ],
        dict[str, jax.Array],
    ],
]:
    """Build CPU-pinned buffer samplers and GPU-jitted single-step actor-critic imagination functions."""
    cpu_device = jax.devices("cpu")[0]

    @jax.jit(device=cpu_device)
    def sample_train_cpu(buf_state: jtp.PyTree, sample_key: jtp.Key[jtp.Array, ""]) -> dict[str, jax.Array]:
        return cast(dict[str, jax.Array], train_buffer.sample(buf_state, sample_key).experience)

    @jax.jit(device=cpu_device)
    def sample_val_cpu(buf_state: jtp.PyTree, sample_key: jtp.Key[jtp.Array, ""]) -> dict[str, jax.Array]:
        return cast(dict[str, jax.Array], val_buffer.sample(buf_state, sample_key).experience)

    def loss_fn(
        params: tuple[jtp.PyTree, jtp.PyTree],
        target_c_params: jtp.PyTree,
        wm: LatentFlowWorldModel,
        step_key: jtp.Key[jtp.Array, ""],
        _obs: jtp.UInt8[jtp.Array, "num_episodes seq_len C H W"],
        _actions: jtp.Float[jtp.Array, "num_episodes seq_len action_dim"],
        _dones: jtp.Bool[jtp.Array, "num_episodes seq_len"],
    ) -> tuple[jtp.Float[jtp.Array, ""], dict[str, jax.Array]]:
        a_params, c_params = params
        return batched_actor_critic_imagination_loss(
            actor_params=a_params,
            actor_static=act_static,
            critic_params=c_params,
            target_critic_params=target_c_params,
            critic_static=crit_static,
            world_model=wm,
            key=step_key,
            horizon=horizon,
            obs=_obs,
            actions=_actions,
            dones=_dones,
            gamma=gamma,
            lambda_=lambda_,
            entropy_coef=entropy_coef,
            huber_delta=huber_delta,
        )

    @eqx.filter_jit
    @eqx.debug.assert_max_traces(max_traces=1)
    def train_step(
        a_params: jtp.PyTree,
        c_params: jtp.PyTree,
        target_c_params: jtp.PyTree,
        a_opt_state: jtp.PyTree,
        c_opt_state: optax.OptState,
        wm: LatentFlowWorldModel,
        loss_key: jtp.Key[jtp.Array, ""],
        update_actor: jax.Array,
        exp: dict[str, jax.Array],
    ) -> tuple[
        jtp.PyTree,
        jtp.PyTree,
        jtp.PyTree,
        jtp.PyTree,
        optax.OptState,
        dict[str, jax.Array],
    ]:
        (_, metrics), (act_grads, crit_grads) = eqx.filter_value_and_grad(loss_fn, has_aux=True)(
            (a_params, c_params),
            target_c_params,
            wm,
            loss_key,
            exp["obs"],
            exp["action"],
            exp["done"],
        )

        crit_updates, new_c_opt = critic_optimizer.update(crit_grads, c_opt_state, params=c_params)
        new_c_params = eqx.apply_updates(c_params, crit_updates)
        new_target_c_params = optax.incremental_update(new_c_params, target_c_params, step_size=target_tau)

        def apply_actor_step(
            operand: tuple[jtp.PyTree, jtp.PyTree, jtp.PyTree],
        ) -> tuple[jtp.PyTree, jtp.PyTree]:
            p, opt_s, g = operand
            updates, new_opt_s = actor_optimizer.update(g, opt_s, params=p)
            return eqx.apply_updates(p, updates), new_opt_s

        new_a_params, new_a_opt = cast(
            tuple[jtp.PyTree, jtp.PyTree],
            jax.lax.cond(
                update_actor,
                apply_actor_step,
                lambda operand: (operand[0], operand[1]),
                (a_params, a_opt_state, act_grads),
            ),
        )

        return new_a_params, new_c_params, new_target_c_params, new_a_opt, new_c_opt, metrics

    @eqx.filter_jit
    @eqx.debug.assert_max_traces(max_traces=1)
    def eval_step(
        a_params: jtp.PyTree,
        c_params: jtp.PyTree,
        target_c_params: jtp.PyTree,
        wm: LatentFlowWorldModel,
        loss_key: jtp.Key[jtp.Array, ""],
        exp: dict[str, jax.Array],
    ) -> dict[str, jax.Array]:
        _, metrics = loss_fn(
            (a_params, c_params),
            target_c_params,
            wm,
            loss_key,
            exp["obs"],
            exp["action"],
            exp["done"],
        )
        return metrics

    return sample_train_cpu, sample_val_cpu, train_step, eval_step


@jtp.jaxtyped(typechecker=beartype)
def imagination_training_loop(
    key: jtp.Key[jtp.Array, ""],
    train_data: tuple[Any, Any],
    val_data: tuple[Any, Any],
    world_model: LatentFlowWorldModel,
    action_flow: ActionFlow,
    critic: Critic,
    actor_optimizer: optax.GradientTransformation | None = None,
    critic_optimizer: optax.GradientTransformation | None = None,
    steps_per_epoch: int | None = None,
    val_steps_per_epoch: int | None = None,
    horizon: int = 15,
    max_epochs: int = 1000,
    actor_lr: float = 1e-4,
    critic_lr: float = 3e-4,
    critic_warmup_epochs: int = 5,
    target_tau: float = 0.02,
    gamma: float = 0.99,
    lambda_: float = 0.95,
    entropy_coef: float = 1e-3,
    huber_delta: float = 1.0,
    max_patience: int = 25,
    return_best: bool = True,
    show_progress: bool = True,
) -> tuple[ActionFlow, Critic, dict[str, list[float]]]:
    """Actor-critic latent imagination training loop using CPU-pinned Flashbax buffers."""
    cpu_device = jax.devices("cpu")[0]
    gpu_device = jax.devices()[0]

    train_buffer, train_buffer_state = train_data
    val_buffer, val_buffer_state = val_data

    # Keep full pixel replay buffers in host RAM, not GPU VRAM
    train_buffer_state = jax.device_put(train_buffer_state, cpu_device)
    val_buffer_state = jax.device_put(val_buffer_state, cpu_device)

    steps_per_epoch = steps_per_epoch or _compute_epoch_steps(train_buffer, train_buffer_state)
    val_steps_per_epoch = val_steps_per_epoch or _compute_epoch_steps(val_buffer, val_buffer_state)

    actor_optimizer = actor_optimizer or optax.chain(optax.clip_by_global_norm(1.0), optax.adam(actor_lr))
    critic_optimizer = critic_optimizer or optax.chain(optax.clip_by_global_norm(1.0), optax.adam(critic_lr))

    partition_spec = {
        "filter_spec": lambda x: eqx.is_inexact_array(x),
        "is_leaf": lambda leaf: isinstance(leaf, paramax.NonTrainable),
    }
    act_params, act_static = eqx.partition(action_flow, **partition_spec)
    crit_params, crit_static = eqx.partition(critic, **partition_spec)
    target_crit_params = crit_params

    best_act_params, best_crit_params = act_params, crit_params
    act_opt_state = actor_optimizer.init(act_params)
    crit_opt_state = critic_optimizer.init(crit_params)

    sample_train_cpu, sample_val_cpu, train_step, eval_step = _build_imagination_step_fns(
        train_buffer=train_buffer,
        val_buffer=val_buffer,
        act_static=act_static,
        crit_static=crit_static,
        actor_optimizer=actor_optimizer,
        critic_optimizer=critic_optimizer,
        horizon=horizon,
        target_tau=target_tau,
        gamma=gamma,
        lambda_=lambda_,
        entropy_coef=entropy_coef,
        huber_delta=huber_delta,
    )

    history: dict[str, list[float]] = {
        "train_actor": [],
        "train_critic": [],
        "train_return": [],
        "train_reward": [],
        "val_actor": [],
        "val_critic": [],
        "val_return": [],
        "val_reward": [],
    }

    loop = tqdm.tqdm(range(max_epochs), disable=not show_progress)

    for epoch in loop:
        update_actor = jnp.asarray(epoch >= critic_warmup_epochs)
        key, train_key, val_key = jax.random.split(key, 3)

        # Training epoch
        train_step_keys = jax.random.split(train_key, steps_per_epoch)
        epoch_train_metrics: list[dict[str, jax.Array]] = []
        for step_key in train_step_keys:
            sample_key, loss_key = jax.random.split(step_key)
            sample_key_cpu = jax.device_put(sample_key, cpu_device)
            exp_cpu = sample_train_cpu(train_buffer_state, sample_key_cpu)
            exp_gpu = jax.device_put(exp_cpu, gpu_device)

            (
                act_params,
                crit_params,
                target_crit_params,
                act_opt_state,
                crit_opt_state,
                step_metrics,
            ) = train_step(
                act_params,
                crit_params,
                target_crit_params,
                act_opt_state,
                crit_opt_state,
                world_model,
                loss_key,
                update_actor,
                exp_gpu,
            )
            epoch_train_metrics.append(step_metrics)

        train_metrics = {k: jnp.mean(jnp.stack([m[k] for m in epoch_train_metrics])) for k in epoch_train_metrics[0]}

        # Validation epoch
        val_step_keys = jax.random.split(val_key, val_steps_per_epoch)
        epoch_val_metrics: list[dict[str, jax.Array]] = []
        for step_key in val_step_keys:
            sample_key, loss_key = jax.random.split(step_key)
            sample_key_cpu = jax.device_put(sample_key, cpu_device)
            exp_cpu = sample_val_cpu(val_buffer_state, sample_key_cpu)
            exp_gpu = jax.device_put(exp_cpu, gpu_device)

            step_metrics = eval_step(
                act_params,
                crit_params,
                target_crit_params,
                world_model,
                loss_key,
                exp_gpu,
            )
            epoch_val_metrics.append(step_metrics)

        val_metrics = {k: jnp.mean(jnp.stack([m[k] for m in epoch_val_metrics])) for k in epoch_val_metrics[0]}

        _aggregate_imagination_metrics(train_metrics, "train", history)
        _aggregate_imagination_metrics(val_metrics, "val", history)

        loop.set_postfix({
            "tr_crit": f"{history['train_critic'][-1]:.3f}",
            "val_rew": f"{history['val_reward'][-1]:.3f}",
            "val_ret": f"{history['val_return'][-1]:.3f}",
        })

        if epoch >= critic_warmup_epochs:
            post_warmup_val = history["val_return"][critic_warmup_epochs:]
            if history["val_return"][-1] == max(post_warmup_val):
                best_act_params, best_crit_params = act_params, crit_params
            elif count_fruitless([-r for r in post_warmup_val]) > max_patience:
                loop.set_postfix_str(f"{loop.postfix} (Max patience reached)")
                break

    final_act_params = best_act_params if return_best else act_params
    final_crit_params = best_crit_params if return_best else crit_params
    return eqx.combine(final_act_params, act_static), eqx.combine(final_crit_params, crit_static), history
