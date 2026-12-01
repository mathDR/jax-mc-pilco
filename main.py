"""Online MC-PILCO loop: collect data -> persist to Vault -> retrain world model & imagination policy."""

from collections.abc import Callable
from pathlib import Path
from typing import Any

import equinox as eqx
import imageio.v2 as imageio
import jax
import jax.numpy as jnp
import numpy as np
from dm_control import suite
from flashbax.vault import Vault
from numpy.typing import NDArray

from jax_mc_pilco.model_learning.flow_model import LatentFlowWorldModel
from jax_mc_pilco.policy_learning.action_flows import ActionFlow, Critic
from jax_mc_pilco.simulators.collect_data import collect_data, load_buffer_from_vault
from jax_mc_pilco.training.learning import (
    imagination_training_loop,
    policy_training_loop,
    world_training_loop,
)


@eqx.filter_jit
def _policy_step(
    world_model: LatentFlowWorldModel,
    action_flow: ActionFlow,
    obs_uint8_chw: jax.Array,
    prev_hidden: jax.Array,
    key: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    """Encode uint8 CHW observation, sample latent z_t and action a_t, and update GRU hidden state."""
    post_key, act_key = jax.random.split(key)
    obs_norm = obs_uint8_chw.astype(jnp.float32) / 255.0 - 0.5

    embed_t = world_model.encoder(obs_norm)
    z_t, _ = world_model.posterior_sample_and_log_prob(post_key, embed_t, prev_hidden)
    action_t, _ = action_flow.sample_and_log_prob(act_key, z_t, prev_hidden)
    next_hidden = world_model.step_hidden(z_t, action_t, prev_hidden)
    return action_t, next_hidden


def make_recurrent_policy_fn(
    world_model: LatentFlowWorldModel,
    action_flow: ActionFlow,
    traj_length: int,
) -> Callable[[jax.Array, NDArray[Any]], NDArray[Any]]:
    """Build a stateful `(key, obs) -> action` callback compatible with `collect_data`."""
    hidden = jnp.zeros((world_model.memory.hidden_size,), dtype=jnp.float32)
    step_in_traj = 0

    def policy_fn(key: jax.Array, obs: NDArray[Any]) -> NDArray[Any]:
        nonlocal hidden, step_in_traj
        # Reset recurrent belief state at the start of every trajectory in `collect_data`
        if step_in_traj % traj_length == 0:
            hidden = jnp.zeros((world_model.memory.hidden_size,), dtype=jnp.float32)

        action_jax, hidden = _policy_step(
            world_model=world_model,
            action_flow=action_flow,
            obs_uint8_chw=jnp.asarray(obs),
            prev_hidden=hidden,
            key=key,
        )
        step_in_traj += 1
        return np.asarray(action_jax, dtype=np.float32)

    return policy_fn


def evaluate_and_record(
    env: Any,
    world_model: LatentFlowWorldModel,
    action_flow: ActionFlow,
    key: jax.Array,
    num_episodes: int = 3,
    max_steps: int = 500,
    action_repeat: int = 2,
    policy_img_size: int = 64,
    video_img_size: int = 256,
    camera_id: int = 0,
    fps: int = 30,
    output_dir: str | Path = "videos/acrobot_online",
    tag: str = "iter00",
) -> float:
    """Evaluate closed-loop policy in dm_control and save rollout videos to MP4."""
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    action_spec = env.action_spec()
    act_low = np.asarray(action_spec.minimum, dtype=np.float32)
    act_high = np.asarray(action_spec.maximum, dtype=np.float32)
    returns: list[float] = []

    for ep in range(num_episodes):
        ts = env.reset()
        hidden = jnp.zeros((world_model.memory.hidden_size,), dtype=jnp.float32)
        ep_return = 0.0
        frames: list[NDArray[np.uint8]] = []

        for _ in range(max_steps):
            policy_frame = env.physics.render(height=policy_img_size, width=policy_img_size, camera_id=camera_id)
            video_frame = env.physics.render(height=video_img_size, width=video_img_size, camera_id=camera_id)
            frames.append(video_frame)

            obs_chw = jnp.asarray(np.transpose(policy_frame, (2, 0, 1)))
            key, step_key = jax.random.split(key)
            action_jax, hidden = _policy_step(world_model, action_flow, obs_chw, hidden, step_key)
            action = np.clip(np.asarray(action_jax, dtype=np.float32), act_low, act_high)

            done = False
            for _ in range(action_repeat):
                ts = env.step(action)
                ep_return += float(ts.reward or 0.0)
                if ts.last():
                    done = True
                    break

            if done:
                frames.append(env.physics.render(height=video_img_size, width=video_img_size, camera_id=camera_id))
                break

        returns.append(ep_return)
        video_file = out_path / f"{tag}_ep{ep:02d}_ret{ep_return:.1f}.mp4"
        imageio.mimsave(video_file, frames, fps=fps, macro_block_size=1)

    mean_return = float(np.mean(returns))
    print(f"[{tag}] Eval Return over {num_episodes} eps: {mean_return:.2f} +/- {float(np.std(returns)):.2f}")
    return mean_return


def main() -> None:
    env = suite.load(domain_name="acrobot", task_name="swingup")
    key = jax.random.key(seed=4)

    vault_name = "acrobot_pixels"
    vault_uid = "v1"
    rel_dir = "vaults"
    vault_dir = Path(rel_dir) / vault_name / vault_uid

    sample_batch_size = 16
    val_batch_size = 16
    sample_seq_len = 26  # NUM_BURN_IN_STEPS (10) + 1 + horizon (15)
    traj_length = 200
    action_repeat = 2
    img_size = 64

    # Online MC-PILCO settings
    num_online_iterations = 5
    max_buffer_time_axis = 4000

    # 1. Initialize or load existing Vault buffer
    if vault_dir.exists():
        print(f"Loading existing vault at {vault_dir}")
        buffer, buffer_state = load_buffer_from_vault(
            vault_name=vault_name,
            vault_uid=vault_uid,
            batch_size=sample_batch_size,
            sample_seq_len=sample_seq_len,
            rel_dir=rel_dir,
            percentiles=(0, 100),
        )
    else:
        print("Collecting initial random exploration trajectories...")
        key, subkey1, subkey2 = jax.random.split(key, 3)
        buffer, buffer_state = collect_data(
            env,
            num_trajectories=32,
            traj_length=traj_length,
            key=subkey1,
            use_pixels=True,
            img_size=img_size,
            action_repeat=action_repeat,
            sample_batch_size=sample_batch_size,
            sample_seq_len=sample_seq_len,
            max_buffer_time_axis=max_buffer_time_axis,
        )
        buffer, buffer_state = collect_data(
            env,
            num_trajectories=32,
            traj_length=traj_length,
            key=subkey2,
            replay_buffer=(buffer, buffer_state),
            use_pixels=True,
            img_size=img_size,
            action_repeat=action_repeat,
        )
        vault = Vault(
            vault_name=vault_name,
            experience_structure=buffer_state.experience,
            rel_dir=rel_dir,
            vault_uid=vault_uid,
        )
        vault.write(buffer_state)

    # Match Flashbax's fixed add_batch_size (32) from the loaded/initialized buffer
    online_trajectories_per_iter = int(buffer_state.experience["obs"].shape[0])

    # 2. Initialize model templates
    key, wm_key, act_key, critic_key = jax.random.split(key, 4)
    action_dim = env.action_spec().shape[0]
    latent_dim = 32
    hidden_dim = 128

    world_model_template = LatentFlowWorldModel(
        key=wm_key,
        action_dim=action_dim,
        in_channels=3,
        img_size=img_size,
        latent_dim=latent_dim,
        hidden_dim=hidden_dim,
    )
    action_flow_template = ActionFlow(
        key=act_key,
        state_dim=latent_dim,
        action_dim=action_dim,
        hidden_dim=hidden_dim,
    )
    critic_template = Critic(
        state_dim=latent_dim,
        rnn_hidden_dim=hidden_dim,
        mlp_hidden_dim=256,
        key=critic_key,
    )

    # Load or train initial offline checkpoints
    wm_path = Path("world_model.eqx")
    bc_act_path = Path("action_model.eqx")
    img_act_path = Path("imagination_policy.eqx")
    img_crit_path = Path("imagination_critic.eqx")

    if wm_path.exists() and img_act_path.exists() and img_crit_path.exists():
        print("Loading trained offline checkpoints...")
        dynamics = eqx.tree_deserialise_leaves(wm_path, world_model_template)
        policy = eqx.tree_deserialise_leaves(img_act_path, action_flow_template)
        critic = eqx.tree_deserialise_leaves(img_crit_path, critic_template)
    else:
        train_buffer, train_buffer_state = load_buffer_from_vault(
            vault_name=vault_name,
            vault_uid=vault_uid,
            batch_size=sample_batch_size,
            sample_seq_len=sample_seq_len,
            rel_dir=rel_dir,
            percentiles=(0, 90),
        )
        val_buffer, val_buffer_state = load_buffer_from_vault(
            vault_name=vault_name,
            vault_uid=vault_uid,
            batch_size=val_batch_size,
            sample_seq_len=sample_seq_len,
            rel_dir=rel_dir,
            percentiles=(90, 100),
        )

        if wm_path.exists():
            dynamics = eqx.tree_deserialise_leaves(wm_path, world_model_template)
        else:
            key, subkey = jax.random.split(key)
            dynamics, _ = world_training_loop(
                subkey,
                (train_buffer, train_buffer_state),
                (val_buffer, val_buffer_state),
                world_model_template,
            )
            eqx.tree_serialise_leaves(wm_path, dynamics)

        if bc_act_path.exists():
            bc_policy = eqx.tree_deserialise_leaves(bc_act_path, action_flow_template)
        else:
            key, subkey = jax.random.split(key)
            bc_policy, _ = policy_training_loop(
                subkey,
                (train_buffer, train_buffer_state),
                (val_buffer, val_buffer_state),
                dynamics,
                action_flow_template,
            )
            eqx.tree_serialise_leaves(bc_act_path, bc_policy)
        policy, critic, _ = imagination_training_loop(
            subkey,
            (train_buffer, train_buffer_state),
            (val_buffer, val_buffer_state),
            dynamics,
            bc_policy,
            critic_template,
        )
        eqx.tree_serialise_leaves(img_act_path, policy)
        eqx.tree_serialise_leaves(img_crit_path, critic)

    # Evaluate initial policy before online collection
    key, eval_key = jax.random.split(key)
    evaluate_and_record(
        env=env,
        world_model=dynamics,
        action_flow=policy,
        key=eval_key,
        num_episodes=3,
        max_steps=500,
        action_repeat=action_repeat,
        tag="iter00_initial",
    )

    # 3. Online MC-PILCO Loop: Collect On-Policy Data -> Write Vault -> Retrain WM & Imagination Policy
    for iteration in range(1, num_online_iterations + 1):
        print(f"\n{'=' * 60}\nOnline MC-PILCO Iteration {iteration}/{num_online_iterations}\n{'=' * 60}")

        # 3a. Collect new trajectories using current learned policy
        key, collect_key = jax.random.split(key)
        recurrent_policy = make_recurrent_policy_fn(
            world_model=dynamics,
            action_flow=policy,
            traj_length=traj_length,
        )
        buffer, buffer_state = collect_data(
            env,
            num_trajectories=online_trajectories_per_iter,
            traj_length=traj_length,
            key=collect_key,
            replay_buffer=(buffer, buffer_state),
            policy_fn=recurrent_policy,
            use_pixels=True,
            img_size=img_size,
            action_repeat=action_repeat,
        )

        # 3b. Persist expanded buffer to Vault
        vault = Vault(
            vault_name=vault_name,
            experience_structure=buffer_state.experience,
            rel_dir=rel_dir,
            vault_uid=vault_uid,
        )
        vault.write(buffer_state)

        # 3c. Reload updated 90/10 train/val splits from Vault
        train_buffer, train_buffer_state = load_buffer_from_vault(
            vault_name=vault_name,
            vault_uid=vault_uid,
            batch_size=sample_batch_size,
            sample_seq_len=sample_seq_len,
            rel_dir=rel_dir,
            percentiles=(0, 90),
        )
        val_buffer, val_buffer_state = load_buffer_from_vault(
            vault_name=vault_name,
            vault_uid=vault_uid,
            batch_size=val_batch_size,
            sample_seq_len=sample_seq_len,
            rel_dir=rel_dir,
            percentiles=(90, 100),
        )

        # 3d. Fine-tune World Model with capped steps_per_epoch so runtime stays constant
        print(f"[Iter {iteration}] Retraining World Model...")
        key, wm_train_key = jax.random.split(key)
        dynamics, _ = world_training_loop(
            wm_train_key,
            (train_buffer, train_buffer_state),
            (val_buffer, val_buffer_state),
            dynamics,
            steps_per_epoch=40,
            val_steps_per_epoch=10,
            max_epochs=150,
            learning_rate=1e-4,
            max_patience=15,
        )
        eqx.tree_serialise_leaves(wm_path, dynamics)
        eqx.tree_serialise_leaves(f"world_model_iter{iteration:02d}.eqx", dynamics)

        # 3e. Jointly optimize Actor & Critic via latent imagination (skip BC to preserve RL policy)
        print(f"[Iter {iteration}] Training Imagination Actor-Critic...")
        key, img_train_key = jax.random.split(key)
        policy, critic, _ = imagination_training_loop(
            img_train_key,
            (train_buffer, train_buffer_state),
            (val_buffer, val_buffer_state),
            dynamics,
            policy,
            critic,
            steps_per_epoch=40,
            val_steps_per_epoch=10,
            max_epochs=200,
            actor_lr=1e-4,
            critic_lr=3e-4,
            critic_warmup_epochs=5,
            max_patience=15,
        )
        eqx.tree_serialise_leaves(img_act_path, policy)
        eqx.tree_serialise_leaves(img_crit_path, critic)
        eqx.tree_serialise_leaves(f"imagination_policy_iter{iteration:02d}.eqx", policy)
        eqx.tree_serialise_leaves(f"imagination_critic_iter{iteration:02d}.eqx", critic)

        # 3f. Closed-loop evaluation + MP4 recording
        key, eval_key = jax.random.split(key)
        evaluate_and_record(
            env=env,
            world_model=dynamics,
            action_flow=policy,
            key=eval_key,
            num_episodes=3,
            max_steps=500,
            action_repeat=action_repeat,
            tag=f"iter{iteration:02d}",
        )


if __name__ == "__main__":
    main()
